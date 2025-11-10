from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd


def load_file(path: str | Path, *, sheet_name: Optional[str] = None) -> pd.DataFrame:
    """Load a CSV or Excel file into a DataFrame.

    Args:
        path: Path to the file (CSV, XLSX, XLS).
        sheet_name: Optional Excel sheet name or index.

    Returns:
        Loaded pandas DataFrame.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    suffix = path.suffix.lower()
    if suffix in {".csv"}:
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        sheet = 0 if sheet_name is None else sheet_name
        return pd.read_excel(path, sheet_name=sheet)

    raise ValueError(f"Unsupported file format: {suffix}")


def load_directory_csv(directory: str | Path, pattern: str = "*.csv") -> pd.DataFrame:
    """Concatenate all CSV files in a directory into a single DataFrame."""
    directory = Path(directory)
    files = sorted(directory.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} in {directory}")
    frames = [pd.read_csv(f) for f in files]
    return pd.concat(frames, ignore_index=True)


