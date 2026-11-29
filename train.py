import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "target"
CV_FOLDS = 5
LINE = "=" * 60


@dataclass
class Config:
    data_path: Path
    out_dir: Path
    test_size: float
    random_state: int


def load_config(env=None):
    env = os.environ if env is None else env
    cfg = Config(
        data_path=Path(env.get("DATA_PATH", "/app/data/iris.csv")),
        out_dir=Path(env.get("OUT_DIR", "/app/out")),
        test_size=float(env.get("TEST_SIZE", "0.2")),
        random_state=int(env.get("RANDOM_STATE", "42")),
    )
    if not 0 < cfg.test_size < 1:
        raise ValueError(f"TEST_SIZE должен быть между 0 и 1, а пришло {cfg.test_size}")
    return cfg


def load_data(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"не нашёл датасет {path} - папка data смонтирована?")

    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"в {path.name} нет колонки '{TARGET}', есть только: {', '.join(df.columns)}")

    features = df.drop(columns=[TARGET]).select_dtypes("number").columns.tolist()
    if not features:
        raise ValueError("не осталось ни одного числового признака")
    # пустые значения логрегрессия не переварит, выкидываем такие строки
    # (смотрим только на признаки и target, текстовые колонки всё равно не берём)
    df = df.dropna(subset=[*features, TARGET])
    return df[features], df[TARGET]


def build_model(random_state=42):
    # скейлер внутри пайплайна, чтобы в model.joblib он сохранился вместе с моделью
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    labels = list(model.classes_)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        # labels везде одинаковые, чтобы macro считалось по тем же классам, что и матрица
        "precision_macro": precision_score(y_test, y_pred, labels=labels, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, labels=labels, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, labels=labels, average="macro", zero_division=0),
        "labels": [str(x) for x in labels],
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
        "classification_report_text": classification_report(
            y_test, y_pred, labels=labels, digits=3, zero_division=0
        ),
    }


def run(cfg):
    X, y = load_data(cfg.data_path)
    # стратифицируем, классы маленькие и на тесте их должно быть поровну
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.random_state, stratify=y
    )

    model = build_model(cfg.random_state)
    # тест маленький, поэтому дополнительно смотрим кросс-валидацию на train
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=cfg.random_state)
    cv_scores = cross_val_score(build_model(cfg.random_state), X_train, y_train, cv=cv)

    model.fit(X_train, y_train)
    scores = evaluate(model, X_test, y_test)

    report = {
        "dataset": {
            "path": str(cfg.data_path),
            "rows": int(len(X)),
            "features": list(X.columns),
            "classes": scores["labels"],
        },
        "params": {
            "model": "StandardScaler + LogisticRegression(max_iter=1000)",
            "test_size": cfg.test_size,
            "random_state": cfg.random_state,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "metrics": {
            "accuracy": round(scores["accuracy"], 4),
            "precision_macro": round(scores["precision_macro"], 4),
            "recall_macro": round(scores["recall_macro"], 4),
            "f1_macro": round(scores["f1_macro"], 4),
            "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
            "cv_accuracy_std": round(float(cv_scores.std()), 4),
        },
        "confusion_matrix": {"labels": scores["labels"], "matrix": scores["confusion_matrix"]},
        "classification_report": scores["classification_report"],
        "sklearn_version": sklearn.__version__,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    return model, report, scores["classification_report_text"]


def save_artifacts(model, report, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.joblib"
    metrics_path = out_dir / "metrics.json"
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return model_path, metrics_path


def format_summary(report, report_text):
    ds, params, m = report["dataset"], report["params"], report["metrics"]
    labels = report["confusion_matrix"]["labels"]
    cm = pd.DataFrame(
        report["confusion_matrix"]["matrix"],
        index=[f"true {x}" for x in labels],
        columns=[f"pred {x}" for x in labels],
    )
    lines = [
        LINE,
        f" Логистическая регрессия на {Path(ds['path']).name}",
        LINE,
        f"данные:      строк {ds['rows']}, признаков {len(ds['features'])}, "
        f"классы: {', '.join(ds['classes'])}",
        f"train/test:  {params['train_rows']} / {params['test_rows']} "
        f"(test_size={params['test_size']}, random_state={params['random_state']})",
        f"cv accuracy: {m['cv_accuracy_mean']:.4f} ± {m['cv_accuracy_std']:.4f} ({CV_FOLDS} фолдов на train)",
        "",
        "метрики на тесте (precision/recall/f1 - macro):",
        f"  accuracy   {m['accuracy']:.4f}",
        f"  precision  {m['precision_macro']:.4f}",
        f"  recall     {m['recall_macro']:.4f}",
        f"  f1         {m['f1_macro']:.4f}",
        "",
        "confusion matrix (строки - истина, столбцы - прогноз):",
        cm.to_string(),
        "",
        "classification report:",
        report_text.rstrip(),
    ]
    return "\n".join(lines)


def main(env=None):
    try:
        cfg = load_config(env)
        model, report, report_text = run(cfg)
    except (FileNotFoundError, ValueError) as e:
        print(f"ошибка: {e}", file=sys.stderr)
        return 1

    print(format_summary(report, report_text))
    try:
        model_path, metrics_path = save_artifacts(model, report, cfg.out_dir)
    except OSError as e:
        print(
            f"ошибка: не получилось записать в {cfg.out_dir} ({e}). "
            "проверь монтирование out или запусти с --user $(id -u):$(id -g)",
            file=sys.stderr,
        )
        return 1
    print()
    print(f"модель сохранена:  {model_path}")
    print(f"метрики сохранены: {metrics_path}")
    print(LINE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
