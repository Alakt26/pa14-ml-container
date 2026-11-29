import sys
from pathlib import Path

from sklearn.datasets import load_iris

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "iris.csv"


def build_iris_frame():
    iris = load_iris(as_frame=True)
    df = iris.frame.rename(
        columns={
            "sepal length (cm)": "sepal_length",
            "sepal width (cm)": "sepal_width",
            "petal length (cm)": "petal_length",
            "petal width (cm)": "petal_width",
        }
    )
    # вместо 0/1/2 пишем названия видов, так отчёт читается проще
    df["target"] = df["target"].map(dict(enumerate(iris.target_names)))
    return df


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0]) if argv else DEFAULT_OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    df = build_iris_frame()
    df.to_csv(out, index=False)
    print(f"записал {len(df)} строк в {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
