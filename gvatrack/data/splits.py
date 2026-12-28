"""Source-video-group disjoint dataset split helpers (Section 4.1)."""

import csv
import hashlib
from pathlib import Path
from typing import Dict


DEFAULT_SPLITS_DIR = Path(__file__).resolve().parents[2] / "splits"


def group_partition(source_group: str) -> str:
    """Deterministically assign each source video group to `fit` (154 seqs) or `calibration` (46 seqs)."""
    return "calibration" if hashlib.sha256(source_group.encode("utf-8")).digest()[0] % 5 == 0 else "fit"


def _read_id_group_csv(path: Path) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            mapping[row["id"].strip()] = row["source_group"].strip()
    return mapping


def load_split_manifests(splits_dir: Path = DEFAULT_SPLITS_DIR) -> Dict[str, Dict[str, str]]:
    """Load disjoint training (154 seqs), calibration (46 seqs), and test cluster (120 seqs) manifests."""
    splits_dir = Path(splits_dir)
    fit = _read_id_group_csv(splits_dir / "train_fit_154.csv")
    cal = _read_id_group_csv(splits_dir / "train_cal_46.csv")
    test120 = _read_id_group_csv(splits_dir / "test120_source_groups.csv")
    return {
        "train_fit": fit,
        "train_cal": cal,
        "test120": test120,
    }
