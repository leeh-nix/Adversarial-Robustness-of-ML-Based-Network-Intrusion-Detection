import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def original_raw_dir(tmp_path: Path) -> Path:
    """Original layout: CSVs live in a MachineLearningCVE/ subfolder."""
    sub = tmp_path / "original" / "MachineLearningCVE"
    sub.mkdir(parents=True)
    shutil.copy(FIXTURES / "original_mini.csv", sub / "Monday-mini.pcap_ISCX.csv")
    return tmp_path / "original"


@pytest.fixture
def corrected_raw_dir(tmp_path: Path) -> Path:
    d = tmp_path / "corrected"
    d.mkdir()
    shutil.copy(FIXTURES / "corrected_mini.csv", d / "monday.csv")
    return d


@pytest.fixture
def original_df(original_raw_dir: Path):
    from idsbase.data.schema import load_raw, normalise_columns

    return normalise_columns(load_raw(original_raw_dir, "original"), "original")


@pytest.fixture
def corrected_df(corrected_raw_dir: Path):
    from idsbase.data.schema import load_raw, normalise_columns

    return normalise_columns(load_raw(corrected_raw_dir, "corrected"), "corrected")


@pytest.fixture
def tmp_paths(tmp_path: Path):
    from idsbase.config import Paths

    return Paths(tmp_path)


def _place_raw(tmp_paths, version: str, fixture: str) -> Path:
    from idsbase.data.manifest import write_manifest

    raw = tmp_paths.raw(version)
    sub = raw / "MachineLearningCVE" if version == "original" else raw
    sub.mkdir(parents=True)
    shutil.copy(FIXTURES / fixture, sub / "mini.csv")
    write_manifest(raw)
    return raw


@pytest.fixture
def original_raw_dir_with_manifest(tmp_paths) -> Path:
    return _place_raw(tmp_paths, "original", "original_mini.csv")


@pytest.fixture
def corrected_raw_dir_with_manifest(tmp_paths) -> Path:
    return _place_raw(tmp_paths, "corrected", "corrected_mini.csv")


def synthetic_processed(n: int = 3000, seed: int = 0):
    """Frame shaped like the processed parquet: all CLASSES, heartbleed has 2 rows."""
    import numpy as np
    import pandas as pd

    from idsbase.data.labels import CLASSES, FAMILIES

    rng = np.random.default_rng(seed)
    others = [c for c in CLASSES if c not in ("benign", "heartbleed")]
    counts = {c: 20 + int(rng.integers(0, 20)) for c in others}
    counts["heartbleed"] = 2
    counts["benign"] = n - sum(counts.values())
    labels = [c for c in CLASSES for _ in range(counts[c])]
    rng.shuffle(labels)
    df = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"f{i}" for i in range(5)])
    df["row_id"] = np.arange(n, dtype=np.int64)
    df["y_multi"] = labels
    df["y_binary"] = (df["y_multi"] != "benign").astype("int64")
    df["family"] = df["y_multi"].map(FAMILIES)
    return df


@pytest.fixture
def synth():
    return synthetic_processed(3000)


@dataclass
class SplitData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray

    @property
    def train_val(self) -> tuple:
        return (self.X_train, self.y_train, self.X_val, self.y_val)


def _split(X, y, drop_train_class: int | None = None) -> SplitData:
    n = len(y)
    a, b = int(n * 0.6), int(n * 0.8)
    d = SplitData(X[:a], y[:a], X[a:b], y[a:b], X[b:], y[b:])
    if drop_train_class is not None:
        keep = d.y_train != drop_train_class
        d.X_train, d.y_train = d.X_train[keep], d.y_train[keep]
    return d


@pytest.fixture
def binary_data() -> SplitData:
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=4000, n_informative=5, weights=[0.8, 0.2], random_state=0)
    return _split(X, y)


@pytest.fixture
def multi_data() -> SplitData:
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=3000,
        n_features=12,
        n_informative=6,
        n_classes=5,
        n_clusters_per_class=1,
        random_state=0,
    )
    return _split(X, y, drop_train_class=3)


def _write_prepared(paths) -> None:
    """Both versions' processed parquet + real splits + a fake raw dir with a manifest."""
    from idsbase.data.manifest import write_manifest
    from idsbase.data.splits import make_holdout_split, make_main_split, save_split

    df = synthetic_processed(3000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # heartbleed has 2 rows by design
        main = make_main_split(df)
    holdout = make_holdout_split(df, main)
    for version in ("original", "corrected"):
        pq = paths.processed(version)
        pq.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(pq, index=False)
        save_split(main, paths.splits(version, "main"))
        save_split(holdout, paths.splits(version, "holdout_dos"))
        raw = paths.raw(version)
        raw.mkdir(parents=True, exist_ok=True)
        (raw / "x.csv").write_text(f"a,b\n1,{version}\n", encoding="utf-8")
        write_manifest(raw)


@pytest.fixture
def prepared_tmp(tmp_path):
    from idsbase.config import Paths

    paths = Paths(tmp_path)
    _write_prepared(paths)
    return paths


@pytest.fixture
def prepared_tmp_with_dos_leak(tmp_path):
    from idsbase.config import Paths
    from idsbase.data.splits import load_split, save_split

    paths = Paths(tmp_path)
    _write_prepared(paths)
    df = synthetic_processed(3000)
    dos_id = int(df.loc[df["family"] == "dos", "row_id"].iloc[0])
    d = paths.splits("original", "holdout_dos")
    split = load_split(d)
    split["train"] = np.unique(np.append(split["train"], dos_id))
    split["val"] = split["val"][split["val"] != dos_id]
    split["test"] = split["test"][split["test"] != dos_id]
    save_split(split, d)
    return paths


_TINY_GRIDS = {
    "xgb": [
        {"n_estimators": 20, "max_depth": d, "learning_rate": 0.3, "early_stopping_rounds": 5}
        for d in (2, 3)
    ],
    "rf": [{"n_estimators": 10, "min_samples_leaf": m, "max_features": "sqrt"} for m in (1, 5)],
    "mlp": [
        {
            "hidden": [16],
            "dropout": dr,
            "lr": 1e-2,
            "batch_size": 256,
            "max_epochs": 3,
            "patience": 2,
        }
        for dr in (0.0, 0.1)
    ],
}


def cfg(dataset: str, task: str, split: str, model: str):
    """ExperimentConfig with a tiny two-entry grid (import with ``from conftest import cfg``)."""
    from idsbase.config import ExperimentConfig

    return ExperimentConfig(
        name=f"{dataset}_{task}_{split}_{model}",
        dataset=dataset,
        task=task,
        split=split,
        model=model,
        grid=[dict(g) for g in _TINY_GRIDS[model]],
    )
