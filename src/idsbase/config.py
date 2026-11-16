"""Experiment configuration and filesystem layout."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

# Keep in sync with idsbase.data.prepare.DATASET_VARIANTS (not imported: it imports this module).
DATASETS = ("original", "corrected", "corrected_attempted_benign")
TASKS = ("binary", "multiclass")
SPLITS = ("main", "holdout_dos")
MODELS = ("xgb", "rf", "mlp")


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    dataset: Literal["original", "corrected", "corrected_attempted_benign"]
    task: Literal["binary", "multiclass"]
    split: Literal["main", "holdout_dos"]
    model: Literal["xgb", "rf", "mlp"]
    grid: list[dict]
    split_seed: int = 42


@dataclass(frozen=True)
class Paths:
    root: Path

    @classmethod
    def default(cls) -> Paths:
        env = os.environ.get("IDS_ROOT")
        if env:
            return cls(Path(env))
        # src/idsbase/config.py -> repo root is three levels up
        return cls(Path(__file__).resolve().parents[2])

    def raw(self, version: str) -> Path:
        return self.root / "data" / "raw" / version

    def processed(self, version: str) -> Path:
        return self.root / "data" / "processed" / f"{version}.parquet"

    def splits(self, version: str, split: str) -> Path:
        return self.root / "data" / "splits" / version / split

    @property
    def runs(self) -> Path:
        return self.root / "results" / "runs"

    @property
    def tables(self) -> Path:
        return self.root / "results" / "tables"

    @property
    def evasion(self) -> Path:
        return self.root / "results" / "evasion"

    @property
    def figures(self) -> Path:
        return self.root / "results" / "figures"


def _check(field: str, value: object, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"unknown {field} {value!r}; expected one of {allowed}")


def load_config(path: Path, root: Path | None = None) -> ExperimentConfig:
    """Load an experiment YAML and attach the model grid from configs/models/<model>.yaml."""
    root = root if root is not None else Paths.default().root
    raw = yaml.safe_load(Path(path).read_text())
    _check("dataset", raw.get("dataset"), DATASETS)
    _check("task", raw.get("task"), TASKS)
    _check("split", raw.get("split"), SPLITS)
    _check("model", raw.get("model"), MODELS)
    if raw["split"] == "holdout_dos" and raw["task"] != "binary":
        raise ValueError("split holdout_dos requires task binary")
    grid_file = root / "configs" / "models" / f"{raw['model']}.yaml"
    grid = yaml.safe_load(grid_file.read_text())["grid"]
    return ExperimentConfig(
        name=raw["name"],
        dataset=raw["dataset"],
        task=raw["task"],
        split=raw["split"],
        model=raw["model"],
        grid=grid,
        split_seed=raw.get("split_seed", 42),
    )
