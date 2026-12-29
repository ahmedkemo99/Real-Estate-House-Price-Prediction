import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from train import add_features, build_models, make_dataset


def test_dataset_shape_and_columns():
    df = make_dataset()
    assert list(df.columns) == ["Area", "Bedrooms", "LocationScore", "Price"]
    assert len(df) == 1000 and df["Price"].min() > 0


def test_dataset_is_reproducible():
    assert make_dataset().equals(make_dataset())


def test_feature_engineering():
    out = add_features(make_dataset(10))
    for col in ["AreaPerBedroom", "AreaXLocation", "LogArea"]:
        assert col in out.columns


def test_models_include_linear_and_boosters():
    names = build_models()
    assert "LinearRegression (before)" in names
    assert any(n in names for n in ["XGBoost", "LightGBM", "CatBoost"])


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
