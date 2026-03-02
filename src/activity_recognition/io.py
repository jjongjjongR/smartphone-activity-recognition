from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class RawPaths:
    train: Path
    test: Path
    features: Path


def default_raw_paths(raw_dir: Path) -> RawPaths:
    return RawPaths(
        train=raw_dir / "data01_train.csv",
        test=raw_dir / "data01_test.csv",
        features=raw_dir / "features.csv",
    )


def read_csv(path: Path, encoding: str | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing file: {path}. Put the dataset under data/raw/ (see README.md)."
        )
    return pd.read_csv(path, encoding=encoding) if encoding else pd.read_csv(path)

