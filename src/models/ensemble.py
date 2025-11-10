from __future__ import annotations

import numpy as np


def simple_average_ensemble(predictions: list[np.ndarray]) -> np.ndarray:
    if not predictions:
        raise ValueError("No predictions provided for ensembling")
    stacked = np.vstack([p.reshape(1, -1) for p in predictions])
    return stacked.mean(axis=0)


