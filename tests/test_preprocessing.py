import pandas as pd

from src.features.preprocessing import standardize


def test_standardize_basic():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    out = standardize(df, ["x"])
    assert abs(out["x"].mean()) < 1e-9
    assert abs(out["x"].std(ddof=0) - 1.0) < 1e-6


