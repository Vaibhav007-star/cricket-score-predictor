from __future__ import annotations

import shutil
from pathlib import Path
import kagglehub

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

CANDIDATE_DATASETS = [
    "patrickb1912/ipl-complete-dataset-20082020",
]


def fetch_cricket_dataset() -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    matches_target = RAW_DIR / "matches.csv"
    deliveries_target = RAW_DIR / "deliveries.csv"
    if matches_target.exists() and deliveries_target.exists():
        print("Cricket dataset already present.")
        return RAW_DIR

    last_err: Exception | None = None
    for slug in CANDIDATE_DATASETS:
        try:
            print(f"Downloading Kaggle dataset: {slug} ...")
            dl_path = Path(kagglehub.dataset_download(slug))
            csvs = list(dl_path.rglob("*.csv"))
            for csv_file in csvs:
                name_lower = csv_file.name.lower()
                if "match" in name_lower:
                    shutil.copy2(csv_file, matches_target)
                    print(f"Copied {csv_file.name} -> {matches_target}")
                elif "deliver" in name_lower or "ball" in name_lower:
                    shutil.copy2(csv_file, deliveries_target)
                    print(f"Copied {csv_file.name} -> {deliveries_target}")
            if matches_target.exists() and deliveries_target.exists():
                return RAW_DIR
            raise FileNotFoundError(f"Expected matches & deliveries CSVs in {dl_path}, found {[c.name for c in csvs]}")
        except Exception as exc:
            print(f"Failed {slug}: {exc}")
            last_err = exc

    raise RuntimeError(f"Unable to fetch Cricket dataset: {last_err}")


if __name__ == "__main__":
    fetch_cricket_dataset()
