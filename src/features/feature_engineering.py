from __future__ import annotations

import pandas as pd


def add_time_features(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
    df = df.copy()
    dt = pd.to_datetime(df[date_column])
    df["year"] = dt.dt.year
    df["quarter"] = dt.dt.quarter
    df["month"] = dt.dt.month
    df["month_sin"] = (2 * 3.14159265 * df["month"] / 12).apply(lambda x: __import__("math").sin(x))
    df["month_cos"] = (2 * 3.14159265 * df["month"] / 12).apply(lambda x: __import__("math").cos(x))
    return df


def add_lag_features(df: pd.DataFrame, column: str, lags: list[int]) -> pd.DataFrame:
    df = df.copy()
    for l in lags:
        df[f"{column}_lag_{l}"] = df[column].shift(l)
    return df


def add_moving_averages(df: pd.DataFrame, column: str, windows: list[int]) -> pd.DataFrame:
    df = df.copy()
    for w in windows:
        df[f"{column}_ma_{w}"] = df[column].rolling(window=w, min_periods=1).mean()
    return df


