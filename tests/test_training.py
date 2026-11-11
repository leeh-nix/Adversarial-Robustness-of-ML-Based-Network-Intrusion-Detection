import json

import pandas as pd
import pytest
from conftest import cfg

from idsbase.data.labels import CLASSES
from idsbase.data.splits import load_split
from idsbase.training import (
    assert_no_forbidden,
    chosen_params_for,
    experiment_features,
    predict_with_run,
    run_experiment,
)


def test_run_writes_all_outputs(prepared_tmp):
    c = cfg("corrected", "binary", "main", "xgb")
    d = run_experiment(c, 0, prepared_tmp)
    names = {p.name for p in d.iterdir()}
    assert {
        "config.yaml",
        "meta.json",
        "val_predictions.parquet",
        "test_predictions.parquet",
    } <= names
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 0 and meta["split_seed"] == 42
    assert len(meta["grid_scores"]) == len(c.grid)
    assert len(meta["manifest_hash"]) == 64 and "git_commit" in meta
    assert "dst_port" not in meta["features"] and meta["features"] == experiment_features(
        prepared_tmp
    )


def test_test_predictions_cover_exactly_test_split(prepared_tmp):
    d = run_experiment(cfg("original", "multiclass", "main", "rf"), 0, prepared_tmp)
    tp = pd.read_parquet(d / "test_predictions.parquet")
    assert set(tp.row_id) == set(load_split(prepared_tmp.splits("original", "main"))["test"])
    assert [c for c in tp.columns if c.startswith("p_")] == [f"p_{c}" for c in CLASSES]


def test_forbidden_feature_aborts():
    with pytest.raises(AssertionError, match="dst_port"):
        assert_no_forbidden(["flow_duration", "dst_port"])
    with pytest.raises(AssertionError, match="attempted_category"):
        assert_no_forbidden(["attempted_category"])


def test_existing_run_not_overwritten(prepared_tmp):
    c = cfg("corrected", "binary", "main", "mlp")
    d = run_experiment(c, 0, prepared_tmp)
    with pytest.raises(FileExistsError):
        run_experiment(c, 0, prepared_tmp)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    assert {"transform_fit_rows", "log_cols", "clipped_val", "clipped_test"} <= set(meta)
    run_experiment(c, 0, prepared_tmp, overwrite=True)


def test_seed1_reuses_seed0_params(prepared_tmp):
    c = cfg("corrected", "binary", "main", "rf")
    assert chosen_params_for(c, prepared_tmp) is None
    d0 = run_experiment(c, 0, prepared_tmp)
    d1 = run_experiment(c, 1, prepared_tmp, best_params=chosen_params_for(c, prepared_tmp))
    m0, m1 = (json.loads((d / "meta.json").read_text(encoding="utf-8")) for d in (d0, d1))
    assert m1["grid_scores"] == {} and m1["chosen_params"] == m0["chosen_params"]


def test_holdout_run_guard(prepared_tmp_with_dos_leak):
    with pytest.raises(AssertionError, match="dos"):
        run_experiment(
            cfg("original", "binary", "holdout_dos", "xgb"), 0, prepared_tmp_with_dos_leak
        )


def test_cross_eval_scores_corrected_test(prepared_tmp):
    d = run_experiment(cfg("original", "binary", "main", "xgb"), 0, prepared_tmp)
    out = predict_with_run(d, "corrected", "test", prepared_tmp)
    assert set(out.row_id) == set(load_split(prepared_tmp.splits("corrected", "main"))["test"])
    assert list(out.columns) == ["row_id", "y_true", "score"]


def test_attempted_benign_variant_runs(prepared_tmp):
    import shutil

    shutil.copy(
        prepared_tmp.processed("corrected"), prepared_tmp.processed("corrected_attempted_benign")
    )
    shutil.copytree(
        prepared_tmp.splits("corrected", "main"),
        prepared_tmp.splits("corrected_attempted_benign", "main"),
    )
    c = cfg("corrected_attempted_benign", "binary", "main", "xgb")
    assert (run_experiment(c, 0, prepared_tmp) / "meta.json").is_file()


def test_experiment_yamls_load_with_names_matching_stems():
    from pathlib import Path

    from idsbase.config import load_config

    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "configs" / "experiments").glob("*.yaml"))
    assert len(files) == 21
    for f in files:
        assert load_config(f, root=root).name == f.stem
