import argparse
from pathlib import Path

import pandas as pd
import yaml
import tradingeconomics as te


def main(config_path: str, out_dir: str | None) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    te_cfg = cfg.get("external_sources", {}).get("trading_economics", {})

    api_key = te_cfg.get("api_key") or "guest:guest"
    countries = te_cfg.get("pmi_countries", [])

    te.login(api_key)

    rows: list[pd.DataFrame] = []
    for c in countries:
        try:
            df = te.getIndicatorData(country=c, output_type='df')
            if isinstance(df, pd.DataFrame) and not df.empty:
                df = df.copy()
                df['country_request'] = c
                rows.append(df)
        except Exception:
            continue

    if not rows:
        print("No indicator metadata fetched from TE.")
        return

    cat = pd.concat(rows, ignore_index=True)
    # Keep PMI-like categories
    if 'Category' in cat.columns:
        pmi_mask = cat['Category'].astype(str).str.contains('pmi|purchasing managers', case=False, na=False)
        pmi_cats = cat.loc[pmi_mask, ['country_request','Category']].drop_duplicates().sort_values(['country_request','Category'])
    else:
        pmi_cats = pd.DataFrame(columns=['country_request','Category'])

    out_dir_path = Path(out_dir or 'data/external/')
    out_dir_path.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir_path / 'te_indicator_catalog.csv'
    pmi_path = out_dir_path / 'te_pmi_categories.csv'

    cat.to_csv(meta_path, index=False)
    pmi_cats.to_csv(pmi_path, index=False)
    print(f"Saved catalog: {meta_path} ({len(cat)} rows)")
    print(f"Saved PMI categories: {pmi_path} ({len(pmi_cats)} rows)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--out_dir', default='data/external/')
    args = parser.parse_args()
    main(args.config, args.out_dir)


