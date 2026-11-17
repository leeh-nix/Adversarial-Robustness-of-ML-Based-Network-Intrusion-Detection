from pathlib import Path

import pytest
import yaml

from idsbase.config import Paths, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def write_exp(tmp_path, **overrides):
    exp = {
        "name": "exp",
        "dataset": "corrected",
        "task": "binary",
        "split": "main",
        "model": "xgb",
    }
    exp.update(overrides)
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(exp))
    return path


def test_load_config_reads_grid(tmp_path):
    cfg = load_config(write_exp(tmp_path), root=REPO_ROOT)
    assert cfg.dataset == "corrected" and cfg.task == "binary" and cfg.split_seed == 42
    assert len(cfg.grid) == 6 and {"max_depth", "learning_rate"} <= cfg.grid[0].keys()
    assert all(g["n_estimators"] == 1000 and g["early_stopping_rounds"] == 20 for g in cfg.grid)


@pytest.mark.parametrize("model", ["xgb", "rf", "mlp"])
def test_all_grids_have_six_configs(tmp_path, model):
    cfg = load_config(write_exp(tmp_path, model=model), root=REPO_ROOT)
    assert len(cfg.grid) == 6


def test_holdout_requires_binary(tmp_path):
    with pytest.raises(ValueError, match="holdout_dos.*binary"):
        load_config(write_exp(tmp_path, split="holdout_dos", task="multiclass"))


def test_unknown_dataset_rejected(tmp_path):
    with pytest.raises(ValueError, match="dataset"):
        load_config(write_exp(tmp_path, dataset="cicids2018"))


def test_paths_layout(tmp_path):
    p = Paths(tmp_path)
    assert p.raw("corrected") == tmp_path / "data" / "raw" / "corrected"
    assert p.processed("original") == tmp_path / "data" / "processed" / "original.parquet"
    assert p.splits("original", "main") == tmp_path / "data" / "splits" / "original" / "main"
    assert p.runs == tmp_path / "results" / "runs"
    assert p.tables == tmp_path / "results" / "tables"
    assert p.figures == tmp_path / "results" / "figures"


def test_paths_default_uses_env_then_repo_root(tmp_path, monkeypatch):
    monkeypatch.setenv("IDS_ROOT", str(tmp_path))
    assert Paths.default().root == tmp_path
    monkeypatch.delenv("IDS_ROOT")
    assert Paths.default().root == REPO_ROOT


def test_paths_evasion(tmp_path):
    assert Paths(tmp_path).evasion == tmp_path / "results" / "evasion"
