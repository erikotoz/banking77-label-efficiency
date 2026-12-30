"""Banking77 loading, deterministic splits and label-budget subsampling."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"
DATA_DIR = Path("data")


@dataclass(frozen=True)
class Splits:
    """Train / validation / test frames with integer labels and the label vocabulary."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    labels: list[str]


def download(data_dir: Path = DATA_DIR) -> None:
    """Fetch the official Banking77 CSVs (Casanueva et al., 2020) if they are missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "test"):
        path = data_dir / f"{name}.csv"
        if not path.exists():
            urllib.request.urlretrieve(f"{BASE_URL}/{name}.csv", path)


def load_splits(data_dir: Path = DATA_DIR, val_size: float = 0.1, seed: int = 0) -> Splits:
    """Load Banking77 and carve a stratified validation split out of the official train set.

    The official test set is never touched for model selection or calibration.
    """
    download(data_dir)
    train_full = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    labels = sorted(train_full["category"].unique())
    index = {name: i for i, name in enumerate(labels)}
    for frame in (train_full, test):
        frame["label"] = frame["category"].map(index).astype(int)
    train, val = train_test_split(train_full, test_size=val_size, stratify=train_full["label"], random_state=seed)
    return Splits(
        train=train.reset_index(drop=True),
        val=val.reset_index(drop=True),
        test=test.reset_index(drop=True),
        labels=labels,
    )


def subsample(frame: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Stratified subsample of ``fraction`` of the rows, keeping at least one example per class.

    Simulates a fixed labeling budget: every intent keeps its share of examples, so the class
    distribution of the subset matches the full training set.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if fraction == 1.0:
        return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    parts = []
    for _, group in frame.groupby("label", sort=True):
        n = max(1, int(round(len(group) * fraction)))
        parts.append(group.iloc[rng.choice(len(group), size=n, replace=False)])
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
