from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def fill_missing_with_interpolation(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    df = df.copy()
    for c in columns:
        df[c] = df[c].interpolate(limit_direction="both")
    return df


def clip_outliers_iqr(df: pd.DataFrame, columns: Iterable[str], factor: float = 1.5) -> pd.DataFrame:
    df = df.copy()
    for c in columns:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - factor * iqr, q3 + factor * iqr
        df[c] = df[c].clip(lower, upper)
    return df


def standardize(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    df = df.copy()
    for c in columns:
        mean = df[c].mean()
        std = df[c].std(ddof=0)
        df[c] = (df[c] - mean) / (std if std != 0 else 1.0)
    return df


