from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd


def plot_time_series(df: pd.DataFrame, date_column: str, value_column: str, title: Optional[str] = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(pd.to_datetime(df[date_column]), df[value_column], label=value_column)
    ax.set_title(title or f"{value_column} over time")
    ax.set_xlabel("Date")
    ax.set_ylabel(value_column)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


