import shutil
from pathlib import Path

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
