import json
import runpy
from pathlib import Path

import joblib
import pandas as pd
import pytest

import train

ROOT = Path(__file__).resolve().parent.parent


def test_config_defaults_match_container_paths():
    cfg = train.load_config({})
    assert cfg.data_path == Path("/app/data/iris.csv")
    assert cfg.out_dir == Path("/app/out")
    assert cfg.test_size == 0.2
    assert cfg.random_state == 42


def test_config_reads_env():
    cfg = train.load_config({"DATA_PATH": "a.csv", "OUT_DIR": "o", "TEST_SIZE": "0.3", "RANDOM_STATE": "7"})
    assert (cfg.data_path, cfg.out_dir, cfg.test_size, cfg.random_state) == (Path("a.csv"), Path("o"), 0.3, 7)


def test_config_takes_os_environ_by_default(monkeypatch):
    monkeypatch.setenv("TEST_SIZE", "0.25")
    assert train.load_config().test_size == 0.25


@pytest.mark.parametrize("bad", ["0", "1", "1.5", "-0.1"])
def test_config_rejects_bad_test_size(bad):
    with pytest.raises(ValueError, match="TEST_SIZE"):
        train.load_config({"TEST_SIZE": bad})


def test_load_data_splits_features_and_target(iris_csv):
    X, y = train.load_data(iris_csv)
    assert list(X.columns) == ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    assert len(X) == len(y) == 150
    assert set(y) == {"setosa", "versicolor", "virginica"}


def test_load_data_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="смонтирована"):
        train.load_data(tmp_path / "nope.csv")


def test_load_data_without_target(tmp_path):
    path = tmp_path / "x.csv"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="нет колонки 'target'"):
        train.load_data(path)


def test_load_data_drops_nan_and_text_columns(tmp_path):
    path = tmp_path / "x.csv"
    pd.DataFrame({"a": [1.0, None, 3.0], "name": ["x", "y", "z"], "target": ["p", "q", "p"]}).to_csv(
        path, index=False
    )
    X, y = train.load_data(path)
    assert list(X.columns) == ["a"]
    assert len(X) == 2


def test_load_data_ignores_nan_in_text_columns(tmp_path):
    # пропуск в колонке, которую мы всё равно не берём, строку выкидывать не должен
    path = tmp_path / "x.csv"
    pd.DataFrame({"a": [1.0, 2.0, 3.0], "comment": ["ok", None, "ok"], "target": ["p", "q", "p"]}).to_csv(
        path, index=False
    )
    X, y = train.load_data(path)
    assert len(X) == len(y) == 3


def test_load_data_needs_numeric_features(tmp_path):
    path = tmp_path / "x.csv"
    pd.DataFrame({"name": ["x", "y"], "target": [0, 1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="числового"):
        train.load_data(path)


def test_build_model_is_scaler_plus_logreg():
    model = train.build_model(1)
    assert [name for name, _ in model.steps] == ["scaler", "logreg"]
    assert model.named_steps["logreg"].random_state == 1


def test_run_gives_good_and_consistent_metrics(env):
    model, report, text = train.run(train.load_config(env))
    m = report["metrics"]
    assert m["accuracy"] > 0.9
    assert m["cv_accuracy_mean"] > 0.9
    # именно macro, а не weighted/micro
    macro = report["classification_report"]["macro avg"]
    for key, rk in (("precision_macro", "precision"), ("recall_macro", "recall"), ("f1_macro", "f1-score")):
        assert m[key] == pytest.approx(macro[rk], abs=1e-4)
    cm = report["confusion_matrix"]["matrix"]
    assert sum(map(sum, cm)) == report["params"]["test_rows"] == 30
    assert report["params"]["train_rows"] == 120
    assert report["confusion_matrix"]["labels"] == ["setosa", "versicolor", "virginica"]
    assert "macro avg" in text
    assert report["classification_report"]["accuracy"] == pytest.approx(m["accuracy"], abs=1e-4)


def test_run_matches_numbers_in_readme(env):
    # если поменяется что-то в обучении, README тоже придётся обновить
    model, report, _ = train.run(train.load_config(env))
    m = report["metrics"]
    assert (m["accuracy"], m["cv_accuracy_mean"], m["cv_accuracy_std"]) == (0.9333, 0.9583, 0.0264)
    assert report["confusion_matrix"]["matrix"] == [[10, 0, 0], [0, 9, 1], [0, 1, 9]]
    # скейлер видел только train, тест в обучение не протёк
    assert model.named_steps["scaler"].n_samples_seen_ == 120


def test_run_is_reproducible(env):
    _, r1, _ = train.run(train.load_config(env))
    _, r2, _ = train.run(train.load_config(env))
    assert r1["metrics"] == r2["metrics"]


def test_split_is_stratified(env):
    _, report, _ = train.run(train.load_config(env))
    support = [report["classification_report"][c]["support"] for c in ("setosa", "versicolor", "virginica")]
    assert support == [10, 10, 10]


def test_save_artifacts_writes_model_and_json(env, tmp_path):
    model, report, _ = train.run(train.load_config(env))
    out = tmp_path / "deep" / "out"
    model_path, metrics_path = train.save_artifacts(model, report, out)

    assert model_path == out / "model.joblib"
    loaded = joblib.load(model_path)
    X, _ = train.load_data(env["DATA_PATH"])
    assert list(loaded.predict(X.head(3))) == ["setosa"] * 3

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["metrics"] == report["metrics"]
    assert "sklearn_version" in saved and "created_at" in saved


def test_format_summary_has_everything(env):
    _, report, text = train.run(train.load_config(env))
    out = train.format_summary(report, text)
    for word in ("accuracy", "precision", "recall", "f1", "confusion matrix", "classification report"):
        assert word in out
    assert "pred virginica" in out


def test_main_ok(env, capsys):
    assert train.main(env) == 0
    printed = capsys.readouterr().out
    assert "accuracy" in printed and "metrics.json" in printed
    out = Path(env["OUT_DIR"])
    assert (out / "model.joblib").exists() and (out / "metrics.json").exists()


def test_main_reports_missing_data(tmp_path, capsys):
    code = train.main({"DATA_PATH": str(tmp_path / "missing.csv"), "OUT_DIR": str(tmp_path / "out")})
    assert code == 1
    assert "ошибка" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_main_reports_unwritable_out(env, monkeypatch, capsys):
    def boom(*args):
        raise PermissionError("permission denied")

    monkeypatch.setattr(train, "save_artifacts", boom)
    assert train.main(env) == 1
    err = capsys.readouterr().err
    assert "не получилось записать" in err and "--user" in err


def test_main_reports_bad_config(capsys):
    assert train.main({"TEST_SIZE": "2"}) == 1
    assert "TEST_SIZE" in capsys.readouterr().err


def test_script_entrypoint(env, monkeypatch, capsys):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "train.py"), run_name="__main__")
    assert exc.value.code == 0
    assert "модель сохранена" in capsys.readouterr().out


def test_committed_dataset_is_ready():
    # тот самый файл, который монтируется в контейнер
    X, y = train.load_data(ROOT / "data" / "iris.csv")
    assert X.shape == (150, 4)
    assert y.value_counts().tolist() == [50, 50, 50]
