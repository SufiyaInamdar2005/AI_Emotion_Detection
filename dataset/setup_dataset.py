"""Dataset inspection, integrity validation, and setup helper for FER2013."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config

CANONICAL_FOLDER_ALIASES: Dict[str, str] = {
    "angry": "Angry",
    "anger": "Angry",
    "disgust": "Disgust",
    "fear": "Fear",
    "fearful": "Fear",
    "happy": "Happy",
    "happiness": "Happy",
    "sad": "Sad",
    "sadness": "Sad",
    "surprise": "Surprised",
    "surprised": "Surprised",
    "neutral": "Neutral",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def inspect_dataset(dataset_dir: Path = config.DATASET_DIR) -> Dict[str, object]:
    """Detect whether FER2013 CSV or folder-based dataset exists and validate structure."""
    csv_candidates = list(dataset_dir.glob("*.csv"))
    fer_csv: Optional[Path] = None
    for cand in csv_candidates:
        if "fer" in cand.name.lower():
            fer_csv = cand
            break
    if fer_csv is None and csv_candidates:
        fer_csv = csv_candidates[0]

    if fer_csv is not None and fer_csv.exists():
        try:
            df = pd.read_csv(fer_csv)
            required_cols = {"emotion", "pixels"}
            if not required_cols.issubset(set(df.columns)):
                return {
                    "found": False,
                    "format": "csv_invalid",
                    "path": str(fer_csv),
                    "message": f"CSV {fer_csv.name} is missing required columns {required_cols}.",
                }
            counts = {
                config.FER2013_LABEL_MAP.get(int(k), str(k)): int(v)
                for k, v in df["emotion"].value_counts().to_dict().items()
            }
            usages = df["Usage"].value_counts().to_dict() if "Usage" in df.columns else {}
            return {
                "found": True,
                "format": "csv",
                "path": str(fer_csv),
                "total_samples": int(len(df)),
                "class_counts": counts,
                "usages": usages,
                "message": f"Valid FER2013 CSV found ({len(df):,} rows).",
            }
        except Exception as exc:
            return {
                "found": False,
                "format": "csv_error",
                "path": str(fer_csv),
                "message": f"Failed to parse CSV {fer_csv.name}: {exc}",
            }

    # Check folder-based structure (train/ and optional test/ or val/)
    train_dir = dataset_dir / "train"
    test_dir = dataset_dir / "test"
    val_dir = dataset_dir / "validation"
    if not val_dir.exists():
        val_dir = dataset_dir / "val"

    if train_dir.exists() and train_dir.is_dir():
        split_counts: Dict[str, Dict[str, int]] = {}
        total = 0
        for split_name, split_path in [("train", train_dir), ("val", val_dir), ("test", test_dir)]:
            if not split_path.exists():
                continue
            counts_counter: Counter[str] = Counter()
            for sub in split_path.iterdir():
                if not sub.is_dir():
                    continue
                canonical = CANONICAL_FOLDER_ALIASES.get(sub.name.lower())
                if canonical is None:
                    continue
                img_count = sum(
                    1 for p in sub.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                )
                counts_counter[canonical] += img_count
                total += img_count
            if counts_counter:
                split_counts[split_name] = dict(counts_counter)

        if total > 0:
            return {
                "found": True,
                "format": "directory",
                "path": str(dataset_dir),
                "total_samples": total,
                "splits": split_counts,
                "message": f"Valid directory dataset found ({total:,} total images).",
            }

    return {
        "found": False,
        "format": "missing",
        "path": str(dataset_dir),
        "message": (
            "No FER2013 dataset found in `dataset/`. Place `fer2013.csv` or `train/` & `test/` "
            "folders inside `dataset/` (see `dataset/README.md`)."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate FER2013 dataset setup.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=config.DATASET_DIR,
        help="Path to dataset directory.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Inspect and print dataset status.",
    )
    args = parser.parse_args()

    info = inspect_dataset(args.dataset_dir)
    print(f"Dataset Status: {'READY' if info.get('found') else 'NOT FOUND'}")
    print(f"Format: {info.get('format')}")
    print(f"Path: {info.get('path')}")
    print(f"Details: {info.get('message')}")
    if info.get("found"):
        if "class_counts" in info:
            print("Class Distribution:", info["class_counts"])
        if "splits" in info:
            print("Split Distribution:", info["splits"])
    else:
        print("\nSetup Instructions:")
        print("1. Download FER2013 from Kaggle (e.g. `msambare/fer2013` or `deadskull7/fer2013`).")
        print("2. Extract `train/` and `test/` folders OR `fer2013.csv` into:", args.dataset_dir)
        print("3. Re-run: python dataset/setup_dataset.py --validate")
        sys.exit(1)


if __name__ == "__main__":
    main()
