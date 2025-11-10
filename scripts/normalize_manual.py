import argparse
from pathlib import Path

from src.data.data_normalizer import (
    list_source_files,
    normalize_file,
    save_normalized,
    build_long_and_master,
    write_catalog,
    write_metadata_map,
    write_normalization_report,
)


def main(external_dir: str, raw_dir: str) -> None:
    ext = Path(external_dir)
    raw = Path(raw_dir)

    files = list_source_files([ext, raw])
    catalog_entries = []
    normalized_paths = []
    meta_rows = []

    for f in files:
        df_norm, meta, entry = normalize_file(f)
        out_path = save_normalized(df_norm, f, Path("data/processed/normalized"))
        normalized_paths.append(out_path)
        catalog_entries.append(entry)
        meta_rows.append({"path": str(f), **meta})

    # Write catalogs and reports
    write_catalog(catalog_entries, Path("reports/tables/data_catalog.csv"))
    write_metadata_map(meta_rows, Path("reports/tables/metadata_mapping.csv"))
    write_normalization_report(catalog_entries, Path("reports/tables/normalization_report.csv"))

    # Build combined outputs
    build_long_and_master(
        normalized_paths,
        Path("data/processed/long_series.csv"),
        Path("data/processed/master_monthly.csv"),
    )

    print("Normalization complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--external_dir", default="data/external/")
    parser.add_argument("--raw_dir", default="data/raw/")
    args = parser.parse_args()
    main(args.external_dir, args.raw_dir)


