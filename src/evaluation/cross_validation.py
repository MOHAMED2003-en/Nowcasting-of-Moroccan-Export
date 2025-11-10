from __future__ import annotations

from typing import Iterable, Tuple, List

import numpy as np


def time_series_split(n_samples: int, n_splits: int = 5, test_size: int = 12) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Simple expanding window split for time series.

    Returns a list of (train_indices, test_indices) tuples.
    """
    splits = []
    start_train = 0
    for i in range(n_splits):
        end_test = n_samples - (n_splits - 1 - i) * test_size
        end_train = end_test - test_size
        if end_train <= start_train or end_test > n_samples:
            continue
        train_idx = np.arange(start_train, end_train)
        test_idx = np.arange(end_train, end_test)
        splits.append((train_idx, test_idx))
    return splits


