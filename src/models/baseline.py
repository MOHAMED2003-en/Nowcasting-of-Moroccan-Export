from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class NaiveLastValue:
    column: str

    def fit(self, df: pd.DataFrame) -> "NaiveLastValue":
        self._last_value: Optional[float] = float(df[self.column].iloc[-1])
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self._last_value is None:
            raise RuntimeError("Model is not fitted")
        return np.full(shape=(horizon,), fill_value=self._last_value, dtype=float)


@dataclass
class MovingAverage:
    column: str
    window: int = 3

    def fit(self, df: pd.DataFrame) -> "MovingAverage":
        self._value: Optional[float] = float(df[self.column].tail(self.window).mean())
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self._value is None:
            raise RuntimeError("Model is not fitted")
        return np.full(shape=(horizon,), fill_value=self._value, dtype=float)


