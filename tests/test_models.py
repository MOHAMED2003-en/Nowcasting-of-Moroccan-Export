import numpy as np
import pandas as pd

from src.models.baseline import NaiveLastValue, MovingAverage


def test_naive_last_value():
    df = pd.DataFrame({"y": [1, 2, 5]})
    model = NaiveLastValue(column="y").fit(df)
    pred = model.predict(horizon=3)
    assert np.allclose(pred, [5, 5, 5])


def test_moving_average():
    df = pd.DataFrame({"y": [1, 2, 3, 4]})
    model = MovingAverage(column="y", window=2).fit(df)
    pred = model.predict(horizon=2)
    assert np.allclose(pred, [3.5, 3.5])


