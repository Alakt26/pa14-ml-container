import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_data import build_iris_frame  # noqa: E402


@pytest.fixture
def iris_csv(tmp_path):
    path = tmp_path / "data" / "iris.csv"
    path.parent.mkdir()
    build_iris_frame().to_csv(path, index=False)
    return path


@pytest.fixture
def env(iris_csv, tmp_path):
    return {"DATA_PATH": str(iris_csv), "OUT_DIR": str(tmp_path / "out")}
