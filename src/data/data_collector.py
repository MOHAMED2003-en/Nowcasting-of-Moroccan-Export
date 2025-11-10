from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, Any, Iterable, List
from urllib.parse import quote as url_quote

import pandas as pd
import requests
import tradingeconomics as te


@dataclass
class SourceSpec:
    name: str
    url: str
    params: Dict[str, Any] | None = None


def collect_from_api(source: SourceSpec) -> pd.DataFrame:
    """Placeholder for API collection.

    Replace with real requests logic and schema normalization when API details are known.
    """
    raise NotImplementedError("API collection to be implemented once sources are defined")


def fetch_trading_economics_pmi(
    *,
    countries: Iterable[str],
    start_year: int,
    end_year: int,
    api_key: str | None,
    base_url: str = "https://api.tradingeconomics.com",
) -> pd.DataFrame:
    """Fetch monthly PMI-like indicators from Trading Economics for given countries.

    Tries common PMI indicator names and concatenates available series.
    """
    indicators_to_try: List[str] = [
        "Manufacturing PMI",
        "Manufacturing PMI Final",
        "Manufacturing PMI Flash",
        "Services PMI",
        "Composite PMI",
        "Purchasing Managers Index",
        "PMI",
    ]

    def _build_params() -> Dict[str, Any]:
        d1 = f"{start_year}-01-01"
        d2 = f"{end_year}-12-31"
        params: Dict[str, Any] = {"format": "json", "d1": d1, "d2": d2}
        if api_key and api_key.strip():
            params["c"] = api_key
        else:
            params["c"] = "guest:guest"
        return params

    records: List[pd.DataFrame] = []
    session = requests.Session()

    # Initialize TE SDK with API key
    if api_key and api_key.strip():
        te.login(api_key)
    else:
        te.login("guest:guest")

    def _discover_pmi_categories(country: str) -> List[str]:
        url = f"{base_url}/country/{url_quote(country)}"
        r = session.get(url, params=_build_params(), timeout=30)
        if r.status_code != 200:
            return indicators_to_try
        data = r.json() or []
        cats: List[str] = []
        for item in data:
            cat = item.get("Category")
            if isinstance(cat, str):
                low = cat.lower()
                if "pmi" in low or "purchasing managers" in low:
                    cats.append(cat)
        return cats or indicators_to_try

    def _try_fetch(country: str, indicator: str) -> pd.DataFrame:
        # Variant A: /historical/country/{country}/indicator/{indicator}
        url_a = f"{base_url}/historical/country/{url_quote(country)}/indicator/{url_quote(indicator)}"
        r = session.get(url_a, params=_build_params(), timeout=30)
        data = [] if r.status_code != 200 else (r.json() or [])
        if not data:
            # Variant B: /historical/indicator/{indicator}/{country}
            url_b = f"{base_url}/historical/indicator/{url_quote(indicator)}/{url_quote(country)}"
            r = session.get(url_b, params=_build_params(), timeout=30)
            data = [] if r.status_code != 200 else (r.json() or [])
        # Variant C: TE SDK markets/historical function
        if not data:
            try:
                df_te = te.getHistoricalData(country=country, indicator=indicator, initDate=f"{start_year}-01-01", endDate=f"{end_year}-12-31")
                if isinstance(df_te, pd.DataFrame) and not df_te.empty:
                    df_te = df_te.copy()
                    df_te.rename(columns={"country": "Country", "category": "Category", "date": "Date", "value": "Value"}, inplace=True)
                    data = df_te.to_dict(orient="records")
            except Exception:
                data = []
        if not data:
            return pd.DataFrame()

        df = pd.DataFrame(data)
        if df.empty:
            return df
        if "DateTime" in df.columns:
            df["date"] = pd.to_datetime(df["DateTime"]).dt.date
        elif "Date" in df.columns:
            df["date"] = pd.to_datetime(df["Date"]).dt.date
        else:
            return pd.DataFrame()
        if "Value" not in df.columns:
            return pd.DataFrame()
        needed = {"Country", "Category", "date", "Value"}
        if not needed.issubset(set(df.columns)):
            return pd.DataFrame()
        out_df = df.loc[:, ["Country", "Category", "date", "Value"]].copy()
        out_df.rename(columns={"Country": "country", "Category": "indicator", "Value": "value"}, inplace=True)
        out_df = out_df.dropna(subset=["value"]).sort_values("date")
        out_df = out_df[out_df["date"].apply(lambda d: isinstance(d, date))]
        return out_df

    def _sdk_discover_and_fetch(country: str) -> List[pd.DataFrame]:
        results: List[pd.DataFrame] = []
        try:
            df_inds = te.getIndicatorData(country=country, output_type='df')
            if isinstance(df_inds, pd.DataFrame) and not df_inds.empty:
                mask = df_inds['Category'].astype(str).str.contains('pmi|purchasing managers', case=False, na=False)
                cats = df_inds.loc[mask, 'Category'].dropna().unique().tolist()
            else:
                cats = []
        except Exception:
            cats = []
        if not cats:
            cats = indicators_to_try
        for cat in cats:
            try:
                df_hist = te.getHistoricalData(
                    country=country,
                    indicator=cat,
                    initDate=f"{start_year}-01-01",
                    endDate=f"{end_year}-12-31",
                    output_type='df',
                )
                if isinstance(df_hist, pd.DataFrame) and not df_hist.empty:
                    cols_map = {c.lower(): c for c in df_hist.columns}
                    req = {'country','category','date','value'}
                    if not req.issubset(cols_map.keys()):
                        continue
                    df_norm = df_hist.rename(columns={
                        cols_map['country']: 'country',
                        cols_map['category']: 'indicator',
                        cols_map['date']: 'date',
                        cols_map['value']: 'value',
                    }).copy()
                    # Ensure date is date type, monthly filter implicit
                    df_norm['date'] = pd.to_datetime(df_norm['date']).dt.date
                    df_norm = df_norm.dropna(subset=['value']).sort_values('date')
                    df_selected: pd.DataFrame = df_norm.loc[:, ['country','indicator','date','value']].copy()
                    results.append(df_selected)
            except Exception:
                continue
        return results

    for country in countries:
        candidate_indicators = _discover_pmi_categories(country)
        fetched_any = False
        for indicator in candidate_indicators:
            out = _try_fetch(country, indicator)
            if not out.empty:
                records.append(out)
                fetched_any = True
        if not fetched_any:
            # fallback to SDK discovery pipeline
            records.extend(_sdk_discover_and_fetch(country))

    if not records:
        return pd.DataFrame({
            "country": pd.Series(dtype="object"),
            "indicator": pd.Series(dtype="object"),
            "date": pd.Series(dtype="object"),
            "value": pd.Series(dtype="float64"),
        })

    result = pd.concat(records, ignore_index=True).drop_duplicates()
    return result


