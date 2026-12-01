"""Loading, de-duplication, time-ordered splits and features."""
from __future__ import annotations

import numpy as np
import pandas as pd

PCA_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = PCA_COLS + ["log_amount"]

# Seconds since the first transaction (the data covers ~48 hours).
DEFAULT_BOUNDS = (90_000, 110_000, 130_000)


def load(path: str) -> pd.DataFrame:
    """Read the CSV and drop exact duplicate rows (keep the first).

    Duplicates matter for a time split: an identical row on both sides of a
    split is a small leak.
    """
    df = pd.read_csv(path)
    df = df.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)
    return add_features(df)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_amount"] = np.log1p(out["Amount"])
    return out


def split_time(df: pd.DataFrame, bounds=DEFAULT_BOUNDS) -> dict[str, pd.DataFrame]:
    """train < b0 <= calib < b1 <= thresh < b2 <= test. No shuffling.

    calib fits the probability calibrator, thresh picks nothing that touches
    test, and test is used once at the end.
    """
    b0, b1, b2 = bounds
    t = df["Time"]
    return {
        "train": df[t < b0],
        "calib": df[(t >= b0) & (t < b1)],
        "thresh": df[(t >= b1) & (t < b2)],
        "test": df[t >= b2],
    }
