import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def plot_confusion(report):
    labels = report["confusion_matrix"]["labels"]
    cm = report["confusion_matrix"]["matrix"]
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    # на тёмных клетках цифры белым, иначе не видно
    vmax = max(map(max, cm))
    for i, row in enumerate(cm):
        for j, v in enumerate(row):
            ax.text(j, i, v, ha="center", va="center", color="white" if v > vmax / 2 else "black")
    ax.set_xlabel("прогноз модели")
    ax.set_ylabel("истинный класс")
    ax.set_title("Confusion matrix на тесте")
    fig.colorbar(im, ax=ax, label="число объектов")
    fig.tight_layout()
    return fig


def plot_scores(report):
    m = report["metrics"]
    names = ["accuracy", "precision", "recall", "f1", "cv accuracy"]
    values = [m["accuracy"], m["precision_macro"], m["recall_macro"], m["f1_macro"], m["cv_accuracy_mean"]]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(names, values, color=["#4C72B0"] * 4 + ["#DD8452"])
    ax.errorbar(4, m["cv_accuracy_mean"], yerr=m["cv_accuracy_std"], color="black", capsize=6)
    # подпись над усом, чтобы не налезала
    tops = values[:4] + [m["cv_accuracy_mean"] + m["cv_accuracy_std"]]
    for i, (v, top) in enumerate(zip(values, tops, strict=True)):
        ax.text(i, top + 0.02, f"{v:.3f}", ha="center")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("значение метрики")
    ax.set_title("Метрики логистической регрессии")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_dataset(df):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, part in df.groupby("target"):
        ax.scatter(part["petal_length"], part["petal_width"], label=name, alpha=0.75, s=28)
    ax.set_xlabel("длина лепестка, см")
    ax.set_ylabel("ширина лепестка, см")
    ax.set_title("Iris: виды хорошо разделяются по лепесткам")
    ax.legend(title="вид")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    metrics_path = Path(argv[0]) if len(argv) > 0 else ROOT / "out" / "metrics.json"
    data_path = Path(argv[1]) if len(argv) > 1 else ROOT / "data" / "iris.csv"
    fig_dir = Path(argv[2]) if len(argv) > 2 else ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    figs = {
        "confusion_matrix.png": plot_confusion(report),
        "metrics.png": plot_scores(report),
        "iris_petals.png": plot_dataset(pd.read_csv(data_path)),
    }
    for name, fig in figs.items():
        fig.savefig(fig_dir / name, dpi=150)
        plt.close(fig)
        print(f"сохранил {fig_dir / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
