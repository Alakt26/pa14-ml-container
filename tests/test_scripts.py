import json
import runpy
import sys
from pathlib import Path

import pandas as pd
import pytest
from matplotlib.figure import Figure
from plot_metrics import main as plot_main
from plot_metrics import plot_confusion, plot_dataset, plot_scores
from prepare_data import build_iris_frame
from prepare_data import main as prepare_main

import train

ROOT = Path(__file__).resolve().parent.parent


def test_iris_frame_has_named_columns_and_species():
    df = build_iris_frame()
    assert list(df.columns) == ["sepal_length", "sepal_width", "petal_length", "petal_width", "target"]
    assert sorted(df["target"].unique()) == ["setosa", "versicolor", "virginica"]


def test_prepare_writes_csv(tmp_path, capsys):
    out = tmp_path / "sub" / "iris.csv"
    assert prepare_main([str(out)]) == 0
    assert len(pd.read_csv(out)) == 150
    assert "150" in capsys.readouterr().out


def test_prepare_default_path_matches_repo_file(monkeypatch, tmp_path):
    # по умолчанию пишем в data/iris.csv рядом с проектом
    import prepare_data

    target = tmp_path / "iris.csv"
    monkeypatch.setattr(prepare_data, "DEFAULT_OUT", target)
    assert prepare_main([]) == 0
    assert pd.read_csv(target).equals(pd.read_csv(ROOT / "data" / "iris.csv"))


def test_prepare_as_script(tmp_path, monkeypatch):
    out = tmp_path / "iris.csv"
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", str(out)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "scripts" / "prepare_data.py"), run_name="__main__")
    assert exc.value.code == 0
    assert out.exists()


@pytest.fixture
def metrics_file(env, tmp_path):
    model, report, _ = train.run(train.load_config(env))
    _, metrics_path = train.save_artifacts(model, report, tmp_path / "out")
    return metrics_path


def test_plots_are_figures(metrics_file, iris_csv):
    report = json.loads(metrics_file.read_text(encoding="utf-8"))
    for fig in (plot_confusion(report), plot_scores(report), plot_dataset(pd.read_csv(iris_csv))):
        assert isinstance(fig, Figure)
        assert fig.axes[0].get_title()


def test_plot_main_saves_pngs(metrics_file, iris_csv, tmp_path):
    fig_dir = tmp_path / "figs"
    assert plot_main([str(metrics_file), str(iris_csv), str(fig_dir)]) == 0
    names = sorted(p.name for p in fig_dir.glob("*.png"))
    assert names == ["confusion_matrix.png", "iris_petals.png", "metrics.png"]


def test_plot_main_default_paths(monkeypatch, metrics_file, iris_csv, tmp_path):
    import plot_metrics

    root = tmp_path / "proj"
    (root / "out").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "out" / "metrics.json").write_text(metrics_file.read_text(encoding="utf-8"), encoding="utf-8")
    (root / "data" / "iris.csv").write_text(iris_csv.read_text())
    monkeypatch.setattr(plot_metrics, "ROOT", root)
    assert plot_main([]) == 0
    assert (root / "figures" / "metrics.png").exists()


def test_plot_as_script(metrics_file, iris_csv, tmp_path, monkeypatch):
    fig_dir = tmp_path / "f"
    monkeypatch.setattr(sys, "argv", ["plot_metrics.py", str(metrics_file), str(iris_csv), str(fig_dir)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "scripts" / "plot_metrics.py"), run_name="__main__")
    assert exc.value.code == 0
    assert (fig_dir / "confusion_matrix.png").exists()
