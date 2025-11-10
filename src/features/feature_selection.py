from __future__ import annotations

import numpy as np
import pandas as pd


def remove_high_correlation(df: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    corr = df.corr(numeric_only=True).abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    return df.drop(columns=to_drop, errors="ignore")


