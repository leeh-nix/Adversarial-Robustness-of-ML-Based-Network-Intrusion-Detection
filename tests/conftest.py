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
