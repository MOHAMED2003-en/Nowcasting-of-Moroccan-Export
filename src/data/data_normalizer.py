from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple, Dict, cast

import pandas as pd


@dataclass
class FileCatalogEntry:
    path: Path
    rows: int
    cols: int
    date_min: Optional[pd.Timestamp]
    date_max: Optional[pd.Timestamp]
    na_count: int
    freq_guess: str
    country_guess: str
    indicator_guess: str


def list_source_files(root_paths: Iterable[Path]) -> List[Path]:
    files: List[Path] = []
    for rp in root_paths:
        if not rp.exists():
            continue
        for p in rp.rglob("*.csv"):
            files.append(p)
    return files


def _read_csv_any(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Standard two common formats: time/close, date/<value col>
    cols = [c.strip() for c in df.columns]
    df.columns = cols
    if set(["time", "close"]).issubset(cols):
        df = df.rename(columns={"time": "date", "close": "value"})
    elif "date" in cols and len(cols) == 2:
        value_col = [c for c in cols if c != "date"][0]
        df = df.rename(columns={value_col: "value"})
    elif "date" in cols and "value" in cols:
        pass
    else:
        # Heuristic: pick first column as date, last numeric as value
        date_col = cols[0]
        num_cols = [c for c in cols[1:] if pd.api.types.is_numeric_dtype(df[c])]
        value_col = num_cols[0] if num_cols else cols[-1]
        df = df.rename(columns={date_col: "date", value_col: "value"})
    result = df.loc[:, ["date", "value"]].copy()
    return cast(pd.DataFrame, result)


def _coerce_month_start(date_series: pd.Series) -> pd.Series:
    """Coerce a date-like Series to month-start timestamps as a Series.

    Ensures the return type is a pandas Series (not a DatetimeIndex) to satisfy static checkers.
    """
    ds = pd.to_datetime(date_series, errors="coerce")
    monthly = ds.dt.to_period("M").dt.to_timestamp()
    # Wrap explicitly as Series to avoid type inference to DatetimeIndex
    return pd.Series(monthly.values, index=date_series.index, name=date_series.name)


def _freq_from_name(name: str) -> str:
    if ", D" in name or name.endswith(" D"):
        return "D"
    if "1M" in name or name.endswith(" 1M"):
        return "M"
    return "M"  # default


def _infer_country_indicator_from_name(name: str) -> Tuple[str, str, str]:
    base = name.replace(".csv", "")
    country = ""
    indicator = base
    source = "manual"

    # Specific mappings based on provided dataset naming
    if base.startswith("FX_IDC_EURMAD"):
        country, indicator, source = "Morocco", "FX EUR/MAD", "IDC"
    elif base.startswith("FX_IDC_USDMAD"):
        country, indicator, source = "Morocco", "FX USD/MAD", "IDC"
    elif base.startswith("INDEX_BDI"):
        country, indicator, source = "Global", "BDI Index", "BalticExchange"
    elif base.startswith("TVC_UKOIL"):
        country, indicator, source = "Global", "Brent (MAD)", "TVC"
    elif base.startswith("ECONOMICS_USBCOI"):
        country, indicator, source = "United States", "PMI (Manufacturing/Composite)", "Manual"
    elif base.startswith("ECONOMICS_CNBCOI"):
        country, indicator, source = "China", "PMI (Manufacturing/Composite)", "Manual"
    elif base.startswith("ECONOMICS_MAIMP"):
        country, indicator, source = "Morocco", "Imports (MMDH)", "Manual"
    elif base.startswith("ECONOMICS_MAEXP"):
        # Target: Moroccan Exports
        country, indicator, source = "Morocco", "Exports (MMDH)", "Manual"
    elif base.startswith("ECONOMICS_MACPI"):
        country, indicator, source = "Morocco", "CPI (Index)", "Manual"
    elif base.startswith("ECONOMICS_MACPIT"):
        country, indicator, source = "Morocco", "CPI Transport (Index)", "Manual"
    elif base.startswith("ECONOMICS_MAPPI"):
        country, indicator, source = "Morocco", "PPI (Index)", "Manual"
    elif base.startswith("ECONOMICS_MAIRMM"):
        country, indicator, source = "Morocco", "Inflation MoM (%)", "Manual"
    elif base.startswith("ECONOMICS_MAIRYY"):
        country, indicator, source = "Morocco", "Inflation YoY (%)", "Manual"
    elif base.startswith("ECONOMICS_MAIPYY"):
        country, indicator, source = "Morocco", "Industrial Production YoY (%)", "Manual"
    elif base.lower().startswith("euro area-") and "PMI" in base:
        country, indicator, source = "Euro Area", base.split(",")[0].split("-", 1)[1].strip(), "S&P/HCOB"
    elif base.startswith("CSEMA_DLY_ELEC"):
        country, indicator, source = "Morocco", "Electricity (Index/Load)", "CSE"

    return country or "", indicator, source


def _aggregate_to_month(df: pd.DataFrame, file_name: str, indicator: str) -> pd.DataFrame:
    # Determine aggregation rule: mean for FX/Brent/BDI/Electricity, last for PMI, otherwise last
    name = file_name.upper()
    if any(k in name for k in ["FX_IDC_", "TVC_UKOIL", "INDEX_BDI", "CSEMA_DLY_ELEC"]):
        rule = "mean"
    elif "PMI" in indicator.upper():
        rule = "last"
    else:
        rule = "last"

    dfm = df.copy()
    dfm["date"] = pd.to_datetime(dfm["date"], errors="coerce")
    if rule == "mean":
        out = (
            dfm.set_index("date")["value"].resample("M").mean().to_frame("value").reset_index()
        )
    else:
        out = (
            dfm.set_index("date")["value"].resample("M").last().to_frame("value").reset_index()
        )
    out["date"] = pd.to_datetime(out["date"].dt.to_period("M").dt.to_timestamp())
    return out


def normalize_file(path: Path) -> Tuple[pd.DataFrame, Dict[str, str], FileCatalogEntry]:
    raw = _read_csv_any(path)
    date_series = cast(pd.Series, raw.loc[:, "date"])  # ensure Series for type checker
    raw["date"] = _coerce_month_start(date_series)  # coerce to month
    raw = raw.dropna(subset=["date"]).sort_values("date")
    raw = raw.drop_duplicates(subset=["date"])  # one obs per month ideally

    base = path.stem
    freq_guess = _freq_from_name(base)
    country, indicator, source = _infer_country_indicator_from_name(base)

    # If original file appears daily, aggregate to monthly
    if freq_guess == "D":
        raw = _aggregate_to_month(raw, base, indicator)
        freq_guess = "M"

    # Coerce numeric value
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
    # Scale monetary series to MMDH (milliards de MAD)
    base = path.stem
    if base.startswith("ECONOMICS_MAIMP") or base.startswith("ECONOMICS_MAEXP"):
        raw["value"] = raw["value"] / 1_000_000_000.0

    df = cast(pd.DataFrame, raw.loc[:, ["date", "value"]].copy())
    df["country"] = country or ""
    df["indicator"] = indicator or base
    df["source"] = source or "manual"
    df["freq"] = freq_guess

    # Build catalog entry
    entry = FileCatalogEntry(
        path=path,
        rows=len(raw),
        cols=2,
        date_min=pd.to_datetime(raw["date"]).min() if not raw.empty else None,
        date_max=pd.to_datetime(raw["date"]).max() if not raw.empty else None,
        na_count=int(raw["value"].isna().sum()),
        freq_guess=freq_guess,
        country_guess=country,
        indicator_guess=indicator or base,
    )

    return df, {"country": country, "indicator": indicator, "source": source, "freq": freq_guess}, entry


def write_catalog(entries: List[FileCatalogEntry], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for e in entries:
        rows.append({
            "path": str(e.path),
            "rows": e.rows,
            "cols": e.cols,
            "date_min": e.date_min.strftime("%Y-%m-%d") if e.date_min is not None else "",
            "date_max": e.date_max.strftime("%Y-%m-%d") if e.date_max is not None else "",
            "na_count": e.na_count,
            "freq_guess": e.freq_guess,
            "country_guess": e.country_guess,
            "indicator_guess": e.indicator_guess,
        })
    pd.DataFrame(rows).to_csv(out_path, index=False)


def save_normalized(df: pd.DataFrame, src_path: Path, base_out_dir: Path) -> Path:
    base_out_dir.mkdir(parents=True, exist_ok=True)
    out_file = base_out_dir / (src_path.stem + "__normalized.csv")
    out = df.copy()
    out = out[["date", "value", "country", "indicator", "source", "freq"]]
    out.to_csv(out_file, index=False)
    return out_file


def build_long_and_master(normalized_paths: List[Path], long_out: Path, master_out: Path) -> Tuple[Path, Path]:
    frames: List[pd.DataFrame] = []
    for p in normalized_paths:
        df = pd.read_csv(p, parse_dates=["date"])
        frames.append(df)
    if not frames:
        # create empty placeholders with explicit dtypes
        empty = pd.DataFrame({
            "date": pd.Series(dtype="datetime64[ns]"),
            "value": pd.Series(dtype="float64"),
            "country": pd.Series(dtype="object"),
            "indicator": pd.Series(dtype="object"),
            "source": pd.Series(dtype="object"),
            "freq": pd.Series(dtype="object"),
        })
        empty.to_csv(long_out, index=False)
        pd.DataFrame().to_csv(master_out, index=False)
        return long_out, master_out

    long_df = pd.concat(frames, ignore_index=True)
    long_df = long_df.sort_values(["date", "country", "indicator"]).drop_duplicates()
    long_out.parent.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(long_out, index=False)

    # Pivot to wide
    pivot_key = (long_df["country"].fillna("") + "__" + long_df["indicator"].fillna("")).str.replace(r"\s+", "_", regex=True)
    wide_df = long_df.copy()
    wide_df["series"] = pivot_key
    master = wide_df.pivot_table(index="date", columns="series", values="value", aggfunc="last").sort_index()
    # Si la cible est présente, tronquer à partir de son premier point non-NA
    target_col = "Morocco__Exports_(MMDH)"
    if target_col in master.columns:
        first_idx = master[target_col].first_valid_index()
        if first_idx is not None:
            master = master.loc[first_idx:]
        # Mettre la cible comme première colonne après 'date'
        ordered_cols = [target_col] + [c for c in master.columns if c != target_col]
        master = master[ordered_cols]

    master_out.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(master_out)
    return long_out, master_out


def write_metadata_map(meta_rows: List[Dict[str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(meta_rows).to_csv(out_path, index=False)


def write_normalization_report(entries: List[FileCatalogEntry], out_path: Path) -> None:
    # For now, reuse catalog info as report base
    write_catalog(entries, out_path)


