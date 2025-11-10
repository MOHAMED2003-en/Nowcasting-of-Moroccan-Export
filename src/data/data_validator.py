from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd


def assert_required_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def drop_duplicates_sorted(df: pd.DataFrame, subset: Sequence[str] | None = None) -> pd.DataFrame:
    return df.drop_duplicates(subset=subset).sort_values(by=list(subset) if subset else df.columns.tolist())


def coerce_datetime(df: pd.DataFrame, column: str, format: str | None = None) -> pd.DataFrame:
    df = df.copy()
    df[column] = pd.to_datetime(df[column], format=format, errors="coerce")
    if df[column].isna().any():
        raise ValueError(f"Non parseable datetime values in column '{column}'")
    return df


