import argparse
from pathlib import Path

import yaml


def main(config_path: str):
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    print(f"Predict using models in: {cfg['paths']['models']}")
    # Placeholder: implement prediction pipeline once models are trained


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(args.config)


