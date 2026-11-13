"""Train/val/test splits and leakage guards."""

from __future__ import annotations

import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SPLIT_NAMES = ("train", "val", "test")


def make_main_split(
    df: pd.DataFrame, seed: int = 42, fractions=(0.70, 0.15, 0.15)
) -> dict[str, np.ndarray]:
    """Stratified (on y_multi) train/val/test split returning sorted row_id arrays."""
    f_train, f_val, f_test = fractions
    counts = df["y_multi"].value_counts()
    tiny = sorted(counts[counts < 3].index)
    if tiny:
        warnings.warn(
            f"classes with fewer than 3 rows placed wholly in train: {tiny}", stacklevel=2
        )
    is_tiny = df["y_multi"].isin(tiny)
    tiny_ids = df.loc[is_tiny, "row_id"].to_numpy()
    rest = df.loc[~is_tiny]
    ids, y = rest["row_id"].to_numpy(), rest["y_multi"].to_numpy()

    ids_rem, ids_test, y_rem, _ = train_test_split(
        ids, y, test_size=f_test, stratify=y, random_state=seed
    )
    ids_train, ids_val = train_test_split(
        ids_rem, test_size=f_val / (f_train + f_val), stratify=y_rem, random_state=seed
    )
    out = {
        "train": np.concatenate([ids_train, tiny_ids]),
        "val": ids_val,
        "test": ids_test,
    }
    return {k: np.sort(v).astype(np.int64) for k, v in out.items()}


def make_holdout_split(
    df: pd.DataFrame, main: dict[str, np.ndarray], family: str = "dos"
) -> dict[str, np.ndarray]:
    """Hold out a whole attack family: absent from train/val, present only in test."""
    fam = df.set_index("row_id")["family"]
    if not (fam == family).any():
        raise ValueError(f"no rows with family {family!r}")
    train = main["train"][(fam.loc[main["train"]] != family).to_numpy()]
    val = main["val"][(fam.loc[main["val"]] != family).to_numpy()]
    test_benign = main["test"][(fam.loc[main["test"]] == "benign").to_numpy()]
    held_out = fam.index[(fam == family).to_numpy()].to_numpy()
    test = np.concatenate([test_benign, held_out])
    return {
        k: np.sort(v).astype(np.int64)
        for k, v in {"train": train, "val": val, "test": test}.items()
    }


def assert_disjoint(split: dict[str, np.ndarray]) -> None:
    for a, b in itertools.combinations([k for k in SPLIT_NAMES if k in split], 2):
        n = len(np.intersect1d(split[a], split[b]))
        if n:
            raise AssertionError(f"{a}/{b} overlap: {n} rows")


def save_split(split: dict[str, np.ndarray], dir: Path) -> None:
    dir = Path(dir)
    dir.mkdir(parents=True, exist_ok=True)
    for name, ids in split.items():
        with open(dir / f"{name}.ids", "wb") as fh:
            np.save(fh, np.asarray(ids, dtype=np.int64))


def load_split(dir: Path) -> dict[str, np.ndarray]:
    out = {}
    for p in sorted(Path(dir).glob("*.ids")):
        with open(p, "rb") as fh:
            out[p.stem] = np.load(fh).astype(np.int64)
    return out
