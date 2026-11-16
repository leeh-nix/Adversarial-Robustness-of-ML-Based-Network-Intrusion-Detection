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
    assert "transform_fit_rows" in meta
    assert meta["transform"] == "signed_log1p_standardise"
    assert not {"log_cols", "clipped_val", "clipped_test"} & set(meta)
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


def test_unknown_label_raises():
    import numpy as np

    from idsbase.training import _encode

    df = pd.DataFrame({"y_multi": ["benign", "mystery"], "y_binary": [0, 1]})
    with pytest.raises(ValueError, match="mystery"):
        _encode(df, "multiclass")
    assert list(_encode(df, "binary")) == [0, 1]
    assert _encode(df.iloc[:1], "multiclass").dtype == np.int64


def test_features_reach_model_as_float64(prepared_tmp, monkeypatch):
    import numpy as np

    from idsbase import training

    p = prepared_tmp.processed("corrected")
    df = pd.read_parquet(p)
    f = [c for c in df.columns if c.startswith("f") and c[1:].isdigit()]
    df[f] = df[f].astype("float32")
    df.to_parquet(p, index=False)
    seen = []
    real = training.build_model

    def spy(name):
        m = real(name)
        orig = m.fit

        def fit(X_train, y_train, X_val, y_val, *a, **k):
            seen.append((X_train.dtype, X_val.dtype))
            return orig(X_train, y_train, X_val, y_val, *a, **k)

        m.fit = fit
        return m

    monkeypatch.setattr(training, "build_model", spy)
    run_experiment(cfg("corrected", "binary", "main", "xgb"), 0, prepared_tmp)
    assert seen and all(d == (np.float64, np.float64) for d in seen)


def test_failed_write_leaves_no_run_dir(prepared_tmp, monkeypatch):
    c = cfg("corrected", "binary", "main", "xgb")

    def boom(self, *a, **k):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(pd.DataFrame, "to_parquet", boom)
        with pytest.raises(OSError):
            run_experiment(c, 0, prepared_tmp)
    assert not (prepared_tmp.runs / "corrected_binary_main_xgb__seed0").exists()
    d = run_experiment(c, 0, prepared_tmp)  # no --overwrite needed
    assert (d / "meta.json").is_file()
    assert not list(prepared_tmp.runs.glob("*.tmp"))


@pytest.mark.parametrize("task", ["binary", "multiclass"])
def test_saved_y_true_matches_processed_labels(prepared_tmp, task):
    from idsbase.data.labels import CLASSES

    d = run_experiment(cfg("original", task, "main", "rf"), 0, prepared_tmp)
    labels = pd.read_parquet(prepared_tmp.processed("original")).set_index("row_id")
    for name in ("val", "test"):
        tp = pd.read_parquet(d / f"{name}_predictions.parquet")
        if task == "binary":
            expected = labels.loc[tp.row_id, "y_binary"].to_numpy()
        else:
            expected = labels.loc[tp.row_id, "y_multi"].map(CLASSES.index).to_numpy()
        assert (tp.y_true.to_numpy() == expected).all()


@pytest.mark.parametrize("missing", ["original", "corrected"])
def test_experiment_features_requires_both_releases(prepared_tmp, missing):
    prepared_tmp.processed(missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing):
        experiment_features(prepared_tmp)
    with pytest.raises(FileNotFoundError, match=missing):
        run_experiment(cfg("corrected", "binary", "main", "xgb"), 0, prepared_tmp)


def test_split_seed_other_than_42_is_rejected(prepared_tmp):
    import dataclasses

    c = dataclasses.replace(cfg("corrected", "binary", "main", "xgb"), split_seed=7)
    with pytest.raises(ValueError, match="split_seed"):
        run_experiment(c, 0, prepared_tmp)


def test_no_bare_asserts_in_package():
    import ast
    from pathlib import Path

    import idsbase

    bad = []
    for f in Path(idsbase.__file__).parent.rglob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        bad += [f"{f.name}:{n.lineno}" for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert not bad  # bare asserts vanish under python -O


def test_holdout_leak_raises_assertion_error_explicitly(prepared_tmp_with_dos_leak):
    with pytest.raises(AssertionError, match="holdout_dos leak"):
        run_experiment(
            cfg("original", "binary", "holdout_dos", "xgb"), 0, prepared_tmp_with_dos_leak
        )


def _rename_failing(monkeypatch, n_failures):
    from pathlib import Path

    from idsbase import training

    calls = []
    real = Path.rename

    def flaky(self, target):
        calls.append(1)
        if len(calls) <= n_failures:
            raise PermissionError("handle open")
        return real(self, target)

    sleeps = []
    monkeypatch.setattr(Path, "rename", flaky)
    monkeypatch.setattr(training.time, "sleep", sleeps.append)
    return calls, sleeps


def test_final_rename_retries_on_permission_error(prepared_tmp, monkeypatch):
    calls, sleeps = _rename_failing(monkeypatch, 5)
    d = run_experiment(cfg("corrected", "binary", "main", "xgb"), 0, prepared_tmp)
    assert (d / "meta.json").is_file() and len(calls) == 6 and sleeps == [1] * 5


def test_final_rename_gives_up_after_retries(prepared_tmp, monkeypatch):
    calls, _ = _rename_failing(monkeypatch, 99)
    with pytest.raises(PermissionError):
        run_experiment(cfg("corrected", "binary", "main", "xgb"), 0, prepared_tmp)
    assert len(calls) == 6


def test_meta_records_provenance(prepared_tmp):
    import hashlib

    import torch

    d = run_experiment(cfg("corrected", "binary", "main", "xgb"), 0, prepared_tmp)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    pq = prepared_tmp.processed("corrected")
    assert meta["processed_sha256"] == hashlib.sha256(pq.read_bytes()).hexdigest()
    sdir = prepared_tmp.splits("corrected", "main")
    assert set(meta["split_sha256"]) == {"train", "val", "test"}
    for name, h in meta["split_sha256"].items():
        assert h == hashlib.sha256((sdir / f"{name}.ids").read_bytes()).hexdigest()
    assert meta["torch_threads"] == torch.get_num_threads()
    assert set(meta["versions"]) == {"numpy", "pandas", "scikit-learn", "xgboost", "torch"}
    assert all(isinstance(v, str) and v for v in meta["versions"].values())
