import json
import re

import numpy as np
import pandas as pd

from idsbase.config import Paths
from idsbase.evasion.report import (
    build_evasion_report,
    evasion_bridge,
    evasion_headline,
    evasion_rates,
    evasion_variants,
    headline_reading,
)

N = 10  # flows per class in the hand-built frames


def _rows(model, seed, rung, method, kind, budget, variant, cls, n_evaded, n_detected=N, **kw):
    """`n_detected` flows detected by the model, `n_evaded` of them evaded, plus undetected extras."""
    rows = []
    for i in range(n_detected):
        evaded = i < n_evaded
        rows.append(
            {
                "row_id": i,
                "cls": cls,
                "model": model,
                "seed": seed,
                "rung": rung,
                "method": method,
                "budget_kind": kind,
                "budget": budget,
                "variant": variant,
                "sample": "search" if method == "search" else "full",
                "p": 10.0 if evaded else 0.0,
                "d": 0.0,
                "k": 1.0 if evaded else 0.0,
                "q": 1.0,
                "score_before": 1.0,
                "score_after": 0.0 if evaded else 1.0,
                "thr_fpr001": 0.5,
                "thr_maxf1": 0.5,
                "detected_fpr001": True,
                "detected_maxf1": True,
                "evaded_fpr001": evaded,
                "evaded_maxf1": evaded,
                "add_bytes": 100.0 if evaded else 0.0,
                "add_time_us": 1000.0,
                "add_packets": 1.0 if evaded else 0.0,
                "linf": 1.0,
                "l2": 2.0,
                "rho_used": 1.5 if kind == "rho_bridge" else np.nan,
                **kw,
            }
        )
    return rows


def _frame(rows):
    return pd.DataFrame(rows)


def _full_records(stretch_seeds=(0, 1), stretch_k=3, seeds=(0, 1)):
    """Both models, every rung and budget, two classes; hold evades 3/10, stretch `stretch_k`/10."""
    rows = []
    for model in ("mlp", "xgb"):
        for seed in seeds:
            for cls in ("dos_hulk", "bot"):
                for eps in (0.1, 0.5, 2.0):
                    for rung, method, kind in (
                        ("r0", "pgd" if model == "mlp" else "transfer", "rho"),
                        ("r1", "pgd" if model == "mlp" else "transfer", "rho"),
                        ("r0", "pgd" if model == "mlp" else "transfer", "rho_bridge"),
                        ("r1", "pgd" if model == "mlp" else "transfer", "rho_bridge"),
                    ):
                        rows += _rows(model, seed, rung, method, kind, eps, "na", cls, 6)
                    for method in ("pgd" if model == "mlp" else "transfer", "search"):
                        rows += _rows(model, seed, "r2", method, "eps", eps, "hold", cls, 3)
                        if seed in stretch_seeds:
                            rows += _rows(
                                model, seed, "r2", method, "eps", eps, "stretch", cls, stretch_k
                            )
    return _frame(rows)


def _write_run(paths: Paths, name: str, records: pd.DataFrame) -> None:
    d = paths.evasion / name
    d.mkdir(parents=True)
    records.to_parquet(d / "records.parquet", index=False)
    meta = {
        "git_commit": "abc1234",
        "git_dirty": False,
        "config": {
            "name": name,
            "seeds": sorted(records["seed"].unique().tolist()),
            "queries": 50,
            "eps": [0.1, 0.5, 2.0],
            "rho": [0.1, 0.5, 2.0],
            "pgd": {"steps": 10, "restarts": 2, "step_frac": 0.1},
            "stretch_seeds": [0],
        },
        "sample_sizes": {"full": {"bot": 10, "dos_hulk": 10}, "search": {"bot": 10}},
        "undetected": {"0": {"mlp": 0, "xgb": 0}},
        "model_hashes": {"0": {"mlp": "a" * 64}},
    }
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    tuning = {"n_tuning_flows": 5, "r2_gradient": {"0.1": 0.1, "2.0": 0.7}, "strength_ok": True}
    (d / "tuning.json").write_text(json.dumps(tuning), encoding="utf-8")


def test_rate_is_evaded_over_detected_per_seed():
    rows = _rows("mlp", 0, "r2", "pgd", "eps", 2.0, "hold", "bot", 3)
    rows += _rows("mlp", 1, "r2", "pgd", "eps", 2.0, "hold", "bot", 5)
    rates = evasion_rates(_frame(rows))
    r = rates[(rates["cls"] == "bot")].iloc[0]
    assert abs(r["mean"] - 0.4) < 1e-12
    assert abs(r["std"] - np.std([0.3, 0.5], ddof=1)) < 1e-12  # 0.1414
    assert r["n_seeds"] == 2 and r["n_detected"] == 10


def test_undetected_rows_leave_the_denominator():
    rows = _rows("mlp", 0, "r2", "pgd", "eps", 2.0, "hold", "bot", 2, n_detected=10)
    df = _frame(rows)
    # Three flows this seed's model did not detect in the first place: not an evasion either way.
    df.loc[5:7, "detected_fpr001"] = False
    r = evasion_rates(df).query("cls == 'bot'").iloc[0]
    assert r["n_detected"] == 7
    assert abs(r["mean"] - 2 / 7) < 1e-12


def test_pooled_row_uses_pooled_counts():
    rows = _rows("mlp", 0, "r2", "pgd", "eps", 2.0, "hold", "bot", 1, n_detected=2)
    rows += _rows("mlp", 0, "r2", "pgd", "eps", 2.0, "hold", "ddos", 8, n_detected=8)
    rates = evasion_rates(_frame(rows))
    pooled = rates[rates["cls"] == "all"].iloc[0]
    assert abs(pooled["mean"] - 9 / 10) < 1e-12  # not the mean of 0.5 and 1.0 (0.75)
    assert np.isnan(pooled["std"]) and pooled["n_seeds"] == 1


def _variant_records(stretch_by_model):
    rows = []
    for model, stretch_k in stretch_by_model.items():
        for seed in (0, 1):
            rows += _rows(model, seed, "r2", "pgd", "eps", 2.0, "hold", "bot", 3 + seed)
            rows += _rows(model, seed, "r2", "pgd", "eps", 2.0, "stretch", "bot", stretch_k(seed))
    return _frame(rows)


def test_variant_differs_flag():
    out = evasion_variants(_variant_records({"mlp": lambda s: 3 + s, "xgb": lambda s: 8 + s}))
    flags = dict(zip(out["model"], out["differs"], strict=True))
    assert flags == {"mlp": False, "xgb": True}
    xgb = out[out["model"] == "xgb"].iloc[0]
    assert abs(xgb["mean_diff"] - 0.5) < 1e-12 and xgb["n_seeds"] == 2


def test_variant_differs_is_paired_and_respects_noise():
    # Hold is 3/10 and 4/10. Per-seed differences +0.2 and -0.2: mean 0, so no flag.
    out = evasion_variants(_variant_records({"mlp": lambda s: 5 if s == 0 else 2}))
    assert not out["differs"].iloc[0] and abs(out["mean_diff"].iloc[0]) < 1e-12
    # Differences +0.2 and 0.0: mean 0.1 is above 0.01 but below their std (0.141): noise.
    out = evasion_variants(_variant_records({"mlp": lambda s: 5 if s == 0 else 4}))
    assert not out["differs"].iloc[0] and abs(out["mean_diff"].iloc[0] - 0.1) < 1e-12


def test_variant_single_seed_uses_minimum_gap_only():
    rows = _rows("mlp", 0, "r2", "pgd", "eps", 2.0, "hold", "bot", 3)
    rows += _rows("mlp", 0, "r2", "pgd", "eps", 2.0, "stretch", "bot", 4)
    out = evasion_variants(_frame(rows))
    assert out["differs"].iloc[0] and np.isnan(out["hold_std"].iloc[0])


def _pooled(model, rung, method, kind, budget, mean):
    return {
        "model": model,
        "cls": "all",
        "rung": rung,
        "method": method,
        "budget_kind": kind,
        "budget": budget,
        "variant": "hold" if rung == "r2" else "na",
        "sample": "search" if method == "search" else "full",
        "mean": mean,
        "std": np.nan,
        "n_detected": 10.0,
        "n_seeds": 1,
    }


def test_best_flag_lands_on_the_right_row_with_a_nan_mean():
    rates = pd.DataFrame(
        [
            _pooled("xgb", "r2", "search", "eps", 2.0, 0.1),
            _pooled("mlp", "r2", "pgd", "eps", 2.0, np.nan),
            _pooled("mlp", "r2", "search", "eps", 2.0, 0.4),
            _pooled("mlp", "r2", "transfer", "eps", 2.0, 0.2),
        ]
    )
    head = evasion_headline(rates)
    flagged = head[head["best"]][["model", "method"]].values.tolist()
    assert sorted(flagged) == [["mlp", "search"], ["xgb", "search"]]


def _matched_records(r2_evaded, r0_evaded=6):
    rows = []
    for rung in ("r0", "r1"):
        rows += _rows("mlp", 0, rung, "pgd", "rho", 2.0, "na", "bot", r0_evaded)
        rows += _rows("mlp", 0, rung, "pgd", "rho_bridge", 2.0, "na", "bot", r0_evaded)
    rows += _rows("mlp", 0, "r2", "pgd", "eps", 2.0, "hold", "bot", r2_evaded, linf=2.0, l2=4.0)
    return _frame(rows)


def _reading(records):
    rates = evasion_rates(records)
    return headline_reading(evasion_headline(rates), evasion_bridge(records, rates))


def test_reading_compares_only_at_matched_size_r2_lower():
    text = _reading(_matched_records(3))
    assert "different units" in text and "radius ρ = 2" in text
    assert "R0/R1 given that radius" in text
    assert "against R0, R2 evaded fewer flows for 1 of 1 models, about the same" in text
    assert "for 0 and more for 0" in text


def test_reading_r2_higher():
    text = _reading(_matched_records(8))
    assert "against R0, R2 evaded fewer flows for 0 of 1 models" in text
    assert "for 0 and more for 1" in text


def test_reading_without_bridge_rows_does_not_count_across_units():
    records = _matched_records(3)
    records = records[records["budget_kind"] != "rho_bridge"]
    text = _reading(records)
    assert "not available" in text and "fewer flows" not in text


def test_reading_when_rho_and_eps_grids_differ():
    rows = []
    for rho in (0.5, 2.0):
        rows += _rows("mlp", 0, "r0", "pgd", "rho", rho, "na", "bot", 6)
    for eps in (0.5, 1.0):
        rows += _rows("mlp", 0, "r2", "pgd", "eps", eps, "hold", "bot", 3)
    text = headline_reading(evasion_headline(evasion_rates(_frame(rows))))
    assert "R2 30.0%" in text and "R0 60.0%" in text
    assert "R2: no data" not in text and "R2 30.0%" in text.split("(R1: no data)")[0]


def test_reading_notes_small_sample_for_search():
    rows = _rows("mlp", 0, "r2", "search", "eps", 2.0, "hold", "bot", 9)
    text = headline_reading(evasion_headline(evasion_rates(_frame(rows))))
    assert "smaller search sample" in text


def test_bridge_values():
    out = evasion_bridge(_matched_records(3), evasion_rates(_matched_records(3)))
    r0 = out[out["rung"] == "r0"].iloc[0]
    assert r0["eps"] == 2.0 and abs(r0["mean"] - 0.6) < 1e-12 and r0["rho_used"] == 1.5
    assert r0["linf_attempted"] == 1.0 and r0["l2_evaded"] == 2.0
    r2 = out[out["rung"] == "r2"].iloc[0]
    assert abs(r2["mean"] - 0.3) < 1e-12 and np.isnan(r2["rho_used"])
    assert r2["linf_attempted"] == 2.0 and r2["l2_attempted"] == 4.0 and r2["linf_evaded"] == 2.0
    assert r2["n_detected"] == 10


def test_provenance_unknown_commit(tmp_path):
    paths = Paths(tmp_path)
    _write_run(paths, "t", _full_records())
    meta_file = paths.evasion / "t" / "meta.json"
    meta = json.loads(meta_file.read_text())
    meta["git_commit"] = None
    meta_file.write_text(json.dumps(meta))
    build_evasion_report(paths, "t")
    text = (tmp_path / "results" / "EVASION.md").read_text(encoding="utf-8")
    assert "None" not in text and "`unknown`" in text


def test_build_report_writes_all_outputs(tmp_path):
    paths = Paths(tmp_path)
    _write_run(paths, "t", _full_records())
    build_evasion_report(paths, "t")
    for t in (
        "headline",
        "by_class",
        "bridge",
        "variants",
        "overhead",
        "maxf1",
        "strength",
    ):
        assert (paths.tables / f"evasion_{t}.csv").exists()
        assert (paths.tables / f"evasion_{t}.md").exists()
    figs = sorted(p.name for p in (paths.figures / "evasion").glob("*.png"))
    assert len(figs) == 4
    text = (tmp_path / "results" / "EVASION.md").read_text(encoding="utf-8")
    assert "## Limits" in text
    assert "NaN" not in text and "nan" not in re.findall("[a-z]+", text.lower())
    assert not text.startswith("WARNING")  # stretch equals hold here


def test_report_warns_when_variants_differ(tmp_path):
    paths = Paths(tmp_path)
    _write_run(paths, "t", _full_records(stretch_k=9))
    build_evasion_report(paths, "t")
    text = (tmp_path / "results" / "EVASION.md").read_text(encoding="utf-8")
    assert text.startswith("WARNING")
    variants = pd.read_csv(paths.tables / "evasion_variants.csv")
    assert variants["differs"].astype(bool).any()


def test_report_handles_missing_stretch_seeds(tmp_path):
    paths = Paths(tmp_path)
    _write_run(paths, "t", _full_records(stretch_seeds=(0,)))
    build_evasion_report(paths, "t")
    md = (paths.tables / "evasion_variants.md").read_text(encoding="utf-8")
    assert "n/a" in md and "NaN" not in md and "± 0.0000" not in md


def test_report_works_with_one_seed(tmp_path):
    paths = Paths(tmp_path)
    _write_run(paths, "t", _full_records(seeds=(0,), stretch_seeds=(0,)))
    build_evasion_report(paths, "t")
    md = (paths.tables / "evasion_headline.md").read_text(encoding="utf-8")
    assert "± n/a" in md and "± 0.0000" not in md and "NaN" not in md


def test_reading_survives_missing_data():
    empty = pd.DataFrame(
        columns=["model", "rung", "method", "budget_kind", "budget", "mean", "std", "n_detected"]
    )
    text = headline_reading(empty)
    assert text.count(".") >= 1 and "nan" not in text.lower()
