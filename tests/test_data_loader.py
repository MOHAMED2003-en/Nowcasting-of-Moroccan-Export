from pathlib import Path

import pandas as pd

from src.data.data_loader import load_file


def test_load_csv_tmp(tmp_path: Path):
    p = tmp_path / "sample.csv"
    pd.DataFrame({"a": [1, 2]}).to_csv(p, index=False)
    df = load_file(p)
    assert list(df.columns) == ["a"]
    assert df.shape == (2, 1)


