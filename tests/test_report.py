import json
import re
import shutil
import warnings
from pathlib import Path

import pandas as pd
import pytest
import yaml
from conftest import _write_prepared, cfg

from idsbase.config import Paths
from idsbase.data.labels import CLASSES
from idsbase.data.report import PrepareSummary, StepLog
from idsbase.eval.aggregate import compare, evaluate_run, mean_std, per_class_frame
from idsbase.eval.report import build_report
from idsbase.training import chosen_params_for, predict_with_run, run_experiment

EXPERIMENTS = Path(__file__).resolve().parents[1] / "configs" / "experiments"


def test_mean_std():
    m, s = mean_std([1.0, 2.0, 3.0])
    assert m == pytest.approx(2.0) and s == pytest.approx(1.0)
    assert mean_std([0.5]) == (0.5, 0.0)


def test_compare_within_noise():
    assert compare([0.90, 0.92, 0.91], [0.905, 0.915, 0.92])["verdict"] == "within noise"


def test_compare_lower():
    r = compare([0.99, 0.99, 0.99], [0.95, 0.95, 0.95])
    assert r["verdict"] == "lower on corrected" and r["delta"] == pytest.approx(-0.04)


def test_compare_higher():
    assert compare([0.5, 0.5], [0.9, 0.9])["verdict"] == "higher on corrected"


def test_compare_tiny_delta_with_zero_std_is_noise():
    # Seeds that agree exactly (std 0) must not turn a 0.00003 gap into a finding.
    r = compare([0.99996] * 3, [0.99999] * 3)
    assert r["verdict"] == "within noise"


def test_compare_delta_just_above_min_delta_counts():
    assert compare([0.990] * 3, [0.9915] * 3)["verdict"] == "higher on corrected"


@pytest.fixture(scope="module")
def prepared_tmp_with_runs(tmp_path_factory):
    paths = Paths(tmp_path_factory.mktemp("report"))
    _write_prepared(paths)
    shutil.copy(paths.processed("corrected"), paths.processed("corrected_attempted_benign"))
    shutil.copytree(
        paths.splits("corrected", "main"), paths.splits("corrected_attempted_benign", "main")
    )
    for v, mode in (
        ("original", "drop"),
        ("corrected", "drop"),
        ("corrected_attempted_benign", "benign"),
    ):
        df = pd.read_parquet(paths.processed(v))
        PrepareSummary(
            version=v,
            rows_raw=len(df) + 10,
            steps=[StepLog("clean", len(df) + 10, len(df), "synthetic")],
            attempted_dropped=5,
            conflicting_vectors=1,
            class_counts={str(k): int(n) for k, n in df["y_multi"].value_counts().items()},
            features=[c for c in df.columns if c.startswith("f")],
            manifest_hash="x",
            attempted_mode=mode,
        ).to_json(paths.processed(v).parent / f"{v}_summary.json")
    for yml in sorted(EXPERIMENTS.glob("*.yaml")):
        raw = yaml.safe_load(yml.read_text(encoding="utf-8"))
        c = cfg(raw["dataset"], raw["task"], raw["split"], raw["model"])
        run_experiment(c, 0, paths)
        run_experiment(c, 1, paths, best_params=chosen_params_for(c, paths))
    for d in sorted(paths.runs.glob("original_*_main_*__seed*")):
        predict_with_run(d, "corrected", "test", paths).to_parquet(
            d / "cross_corrected_test_predictions.parquet", index=False
        )
    return paths


def any_holdout_run(paths: Paths) -> Path:
    return min(paths.runs.glob("corrected_binary_holdout_dos_*__seed0"))


def test_holdout_metrics_use_dos_rows_only(prepared_tmp_with_runs):
    r = evaluate_run(any_holdout_run(prepared_tmp_with_runs))
    assert {
        "dos_recall_maxf1",
        "dos_recall_fpr001",
        "benign_fpr_maxf1",
        "benign_fpr_fpr001",
    } <= r.keys()
    assert 0.0 <= r["dos_recall_maxf1"] <= 1.0


def test_evaluate_run_binary_and_cross(prepared_tmp_with_runs):
    r = evaluate_run(prepared_tmp_with_runs.runs / "original_binary_main_xgb__seed0")
    assert {"pr_auc", "roc_auc", "f1_maxf1", "fpr_fpr001", "cross_pr_auc"} <= r.keys()
    assert r["dataset"] == "original" and r["seed"] == 0


def test_evaluate_run_multiclass(prepared_tmp_with_runs):
    r = evaluate_run(prepared_tmp_with_runs.runs / "original_multiclass_main_rf__seed0")
    assert {"macro_f1", "weighted_f1", "cross_macro_f1"} <= r.keys()


def test_report_end_to_end(prepared_tmp_with_runs):
    paths = prepared_tmp_with_runs
    with pytest.warns(UserWarning, match="missing") as rec:
        build_report(paths)
    msgs = [str(w.message) for w in rec if "missing" in str(w.message)]
    assert len(msgs) == 1
    found = re.findall(r"(\S+) seed(\d+)", msgs[0])
    names = sorted(p.stem for p in EXPERIMENTS.glob("*.yaml"))
    assert "(21)" in msgs[0] and len(names) == 21
    assert sorted(found) == [(n, "2") for n in names]
    t = paths.tables
    for name in [
        "prepare_summary",
        "binary_main",
        "multiclass_main",
        "comparison",
        "cross_eval",
        "holdout_dos",
        "per_class_original_xgb",
    ]:
        assert (t / f"{name}.md").exists() and (t / f"{name}.csv").exists()
    assert "±" in (t / "binary_main.md").read_text(encoding="utf-8")
    bm = pd.read_csv(t / "binary_main.csv")
    assert len(bm) == 9  # 3 datasets x 3 models
    assert {"pr_auc", "roc_auc", "f1_maxf1", "fpr_fpr001"} <= set(bm.columns)
    comp = pd.read_csv(t / "comparison.csv")
    assert set(comp["corrected_variant"]) == {"corrected", "corrected_attempted_benign"}
    assert len(comp) == 3 * 2 + 3  # multiclass x3 + binary x3 x 2 variants -> 9
    assert comp["verdict"].isin(["within noise", "higher on corrected", "lower on corrected"]).all()
    pc = pd.read_csv(t / "per_class_original_xgb.csv")
    assert list(pc["class"]) == list(CLASSES)
    assert pc.loc[pc["class"] == "heartbleed", "unreliable"].item()
    f = paths.figures
    assert (f / "pr_xgb.png").exists()
    assert (f / "confusion_original_rf.png").exists()
    assert (f / "holdout_dos.png").exists()
    rep = (paths.root / "results" / "REPORT.md").read_text(encoding="utf-8")
    assert "tables/binary_main.csv" in rep and "figures/holdout_dos.png" in rep
    assert "0.001" in rep and "42" in rep
    assert re.search(r"^## Caveats$", rep, re.MULTILINE)
    assert rep.index("## How these results") < rep.index("## Caveats") < rep.index("## Tables")
    for phrase in ("re-extraction", "portscan", "unreliable", "prevalence", "subsampling"):
        assert phrase in rep.split("## Caveats")[1].split("## Tables")[0]


def test_complete_runs_build_without_warning(prepared_tmp_with_runs, tmp_path):
    # Only seeds 0 and 1 exist, so a report restricted to them must not warn.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        build_report(prepared_tmp_with_runs, seeds=(0, 1))


def _make_run(root: Path, task: str, split: str, val: pd.DataFrame, test: pd.DataFrame) -> Path:
    d = root / "hand__seed0"
    d.mkdir()
    cfg_ = {"name": "hand", "dataset": "original", "task": task, "split": split, "model": "xgb"}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg_), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"seed": 0}), encoding="utf-8")
    val.to_parquet(d / "val_predictions.parquet", index=False)
    test.to_parquet(d / "test_predictions.parquet", index=False)
    return d


VAL = pd.DataFrame(
    {"y_true": [0, 0, 0, 0, 1, 1, 1, 1], "score": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]}
)
# dos (y=1) scores .55 .65 .75 .95; benign (y=0) scores .1 .5 .62 .3
TEST = pd.DataFrame(
    {"y_true": [1, 1, 1, 1, 0, 0, 0, 0], "score": [0.55, 0.65, 0.75, 0.95, 0.1, 0.5, 0.62, 0.3]}
)


def test_holdout_exact_values_use_validation_threshold(tmp_path):
    from idsbase.eval.metrics import threshold_max_f1

    assert threshold_max_f1(TEST.y_true, TEST.score) != pytest.approx(0.6)  # test-derived differs
    r = evaluate_run(_make_run(tmp_path, "binary", "holdout_dos", VAL, TEST))
    # validation threshold is 0.6 for both operating points
    assert r["dos_recall_maxf1"] == pytest.approx(0.75)
    assert r["benign_fpr_maxf1"] == pytest.approx(0.25)
    assert r["dos_recall_fpr001"] == pytest.approx(0.75)
    assert r["benign_fpr_fpr001"] == pytest.approx(0.25)
    assert r["recall_maxf1"] == pytest.approx(0.75) and r["fpr_maxf1"] == pytest.approx(0.25)


def test_holdout_swapping_classes_changes_result(tmp_path):
    swapped = TEST.assign(y_true=1 - TEST.y_true)
    r = evaluate_run(_make_run(tmp_path, "binary", "holdout_dos", VAL, swapped))
    assert r["dos_recall_maxf1"] == pytest.approx(0.25)
    assert r["benign_fpr_maxf1"] == pytest.approx(0.75)


def _multi_frame(rows):
    out = []
    for true, pred in rows:
        p = [0.0] * len(CLASSES)
        p[CLASSES.index(pred)] = 1.0
        out.append({"y_true": CLASSES.index(true), **dict(zip([f"p_{c}" for c in CLASSES], p))})
    return pd.DataFrame(out)


def test_multiclass_argmax_and_class_order(tmp_path):
    rows = [
        ("portscan", "portscan"),
        ("portscan", "ddos"),
        ("ddos", "ddos"),
        ("ddos", "ddos"),
        ("benign", "benign"),
    ]
    f = _multi_frame(rows)
    d = _make_run(tmp_path, "multiclass", "main", f, f)
    pc = per_class_frame(d)
    assert list(pc.index) == list(CLASSES)
    assert pc.loc["portscan", "recall"] == pytest.approx(0.5)
    assert pc.loc["portscan", "precision"] == pytest.approx(1.0)
    assert pc.loc["ddos", "recall"] == pytest.approx(1.0)
    assert pc.loc["ddos", "precision"] == pytest.approx(2 / 3)
    assert pc.loc["ddos", "support"] == 2 and pc.loc["ddos", "unreliable"]
    assert pc.loc["dos_hulk", "recall"] == 0.0 and pc.loc["dos_hulk", "support"] == 0


def test_undefined_threshold_gives_nan_and_one_warning(tmp_path):
    import math

    val = VAL.assign(y_true=0)  # no positives: max-F1 threshold undefined
    with pytest.warns(UserWarning, match="hand__seed0") as rec:
        r = evaluate_run(_make_run(tmp_path, "binary", "main", val, TEST))
    assert len(rec) == 1
    for k in ("precision_maxf1", "recall_maxf1", "f1_maxf1", "fpr_maxf1"):
        assert math.isnan(r[k])
    assert not math.isnan(r["f1_fpr001"])


def _subset_paths(src: Paths, tmp_path: Path, pattern: str) -> Paths:
    dst = Paths(tmp_path)
    dst.runs.mkdir(parents=True)
    for d in src.runs.glob(pattern):
        shutil.copytree(d, dst.runs / d.name)
    dst.processed("original").parent.mkdir(parents=True)
    for f in src.processed("original").parent.glob("*_summary.json"):
        shutil.copy(f, dst.processed("original").parent / f.name)
    return dst


@pytest.mark.parametrize(
    "pattern,absent",
    [
        ("*_binary_main_*__seed*", ["multiclass_main", "holdout_dos"]),
        ("*_multiclass_main_*__seed*", ["binary_main", "holdout_dos"]),
        ("*_holdout_dos_*__seed*", ["binary_main", "multiclass_main", "comparison"]),
        ("original_*__seed*", ["comparison"]),
    ],
)
def test_report_on_partial_run_sets(prepared_tmp_with_runs, tmp_path, pattern, absent):
    paths = _subset_paths(prepared_tmp_with_runs, tmp_path, pattern)
    assert list(paths.runs.glob("*__seed*"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # missing-run warning is expected
        build_report(paths)
    rep = (paths.root / "results" / "REPORT.md").read_text(encoding="utf-8")
    for name in absent:
        assert f"no runs for {name}" in rep


def test_missing_expected_run_warns(tmp_path):
    paths = Paths(tmp_path)
    paths.runs.mkdir(parents=True)
    with pytest.warns(UserWarning, match="missing") as rec:
        build_report(paths, expected_names=["original_binary_main_rf"])
    msgs = [str(w.message) for w in rec if "missing" in str(w.message)]
    assert len(msgs) == 1
    assert "(3)" in msgs[0] and msgs[0].count("original_binary_main_rf seed") == 3
