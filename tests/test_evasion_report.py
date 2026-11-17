import json
import re

import numpy as np
import pandas as pd

from idsbase.config import Paths
from idsbase.evasion.report import (
    build_evasion_report,
    evasion_bridge,
    evasion_headline,
    evasion_matched,
    evasion_rates,
    evasion_variants,
    headline_reading,
    on_search_sample,
    out_of_box_shares,
    with_nested_radius,
)


def test_bridge_rows_inherit_evasions_from_smaller_radii_only():
    rows = (
        _rows("rf", 0, "r0", "search", "rho", 0.5, "na", "bot", 4)
        + _rows("rf", 0, "r0", "search", "rho", 2.0, "na", "bot", 7)  # above rho_used = 1.5
        + _rows("rf", 0, "r0", "search", "rho_bridge", 0.1, "na", "bot", 1)
        + _rows("rf", 1, "r0", "search", "rho_bridge", 0.1, "na", "bot", 1)  # other seed
        + _rows("rf", 0, "r1", "search", "rho_bridge", 0.1, "na", "bot", 1)  # other rung
    )
    rec = _frame(rows)
    out = with_nested_radius(rec)
    br = out[out.budget_kind == "rho_bridge"]
    got = br.groupby(["seed", "rung"]).evaded_fpr001.sum().to_dict()
    assert got == {(0, "r0"): 4, (1, "r0"): 1, (0, "r1"): 1}
    assert br[(br.seed == 0) & (br.rung == "r0")].evaded_maxf1.sum() == 4
    plain = out.budget_kind == "rho"
    assert out[plain].equals(rec[plain])
    assert rec[rec.budget_kind == "rho_bridge"].evaded_fpr001.sum() == 3  # input untouched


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


def _two_samples():
    """PGD on 20 flows (the first 10 also form the search sample), search on those 10.

    PGD evades flows 10-19 only (the ones outside the search sample): 50% on the full sample,
    0% on the search sample. Search evades 3 of its 10.
    """
    rows = []
    for i in range(20):
        r = _rows("mlp", 0, "r2", "pgd", "eps", 2.0, "hold", "bot", int(i >= 10), n_detected=1)
        r[0]["row_id"] = i
        rows += r
    rows += _rows("mlp", 0, "r2", "search", "eps", 2.0, "hold", "bot", 3)
    return _frame(rows)


def test_on_search_sample_keeps_only_search_flows_per_seed():
    rec = _two_samples()
    other = rec.assign(seed=1)
    other = other[other["sample"] == "full"]  # seed 1 has no search rows: kept as it is
    out = on_search_sample(pd.concat([rec, other], ignore_index=True))
    s0 = out[out["seed"] == 0]
    assert set(s0.row_id) == set(range(10)) and (s0["sample"] == "search").all()
    assert len(out[out["seed"] == 1]) == 20


def test_best_flag_compares_methods_on_the_same_flows():
    rec = _two_samples()
    head = evasion_headline(evasion_rates(on_search_sample(rec)), evasion_rates(rec))
    pgd = head[head["method"] == "pgd"].iloc[0]
    search = head[head["method"] == "search"].iloc[0]
    # On the full sample pgd (50%) would beat search (30%); on the common flows it is 0%.
    assert pgd["mean"] == 0.0 and abs(pgd["full_mean"] - 0.5) < 1e-12
    assert pgd["full_n_detected"] == 20 and np.isnan(search["full_mean"])
    assert search["best"] and not pgd["best"]
    assert (head["sample"] == "search").all()


def _bridge_records(with_search: bool):
    """R2 (pgd 3/10, search 8/10) and R0/R1 bridge (pgd 6/10, search 9/10) on one model."""
    rows = []
    for rung in ("r0", "r1"):
        rows += _rows("mlp", 0, rung, "pgd", "rho", 2.0, "na", "bot", 6)
        rows += _rows("mlp", 0, rung, "pgd", "rho_bridge", 2.0, "na", "bot", 6)
        if with_search:
            rows += _rows("mlp", 0, rung, "search", "rho", 2.0, "na", "bot", 9)
            rows += _rows("mlp", 0, rung, "search", "rho_bridge", 2.0, "na", "bot", 9)
    rows += _rows("mlp", 0, "r2", "pgd", "eps", 2.0, "hold", "bot", 3)
    rows += _rows("mlp", 0, "r2", "search", "eps", 2.0, "hold", "bot", 8)
    return _frame(rows)


def test_matched_size_is_best_versus_best_over_the_same_methods():
    # R2 best is search (80%); R0/R1 best is search (90%): R2 lower.
    text = _reading(_bridge_records(with_search=True))
    assert "against R0, R2 evaded fewer flows for 1 of 1 models" in text
    assert "best method per rung" in text and "1 seed" in text and "10 detected flows" in text
    assert "only the methods" not in text


def test_matched_size_falls_back_to_shared_methods():
    # Without bridge search rows only pgd is shared: R2 pgd 30% against R0 pgd 60%. Search
    # (80%) must not be compared with R0's pgd.
    text = _reading(_bridge_records(with_search=False))
    assert "against R0, R2 evaded fewer flows for 1 of 1 models" in text
    assert "only the methods all three rungs share" in text and "pgd" in text


def test_matched_table_shows_methods_side_by_side():
    rec = _bridge_records(with_search=True)
    m = evasion_matched(evasion_bridge(rec, evasion_rates(rec)))
    r0 = m[m["rung"] == "r0"].iloc[0]
    assert abs(r0["pgd_mean"] - 0.6) < 1e-12 and abs(r0["search_mean"] - 0.9) < 1e-12
    assert r0["best_method"] == "search"
    r2 = m[m["rung"] == "r2"].iloc[0]
    assert abs(r2["pgd_mean"] - 0.3) < 1e-12 and r2["best_method"] == "search"


def test_out_of_box_share_per_budget():
    rec = _two_samples().assign(out_of_box=False)
    rec.loc[rec.index[:4], "out_of_box"] = True
    assert out_of_box_shares(rec) == {2.0: 4 / len(rec)}
    assert out_of_box_shares(rec.drop(columns="out_of_box")) == {}


def test_report_text_states_samples_strength_and_limits(tmp_path):
    paths = Paths(tmp_path)
    rec = _full_records().assign(out_of_box=False)
    _write_run(paths, "t", rec)
    tfile = paths.evasion / "t" / "tuning.json"
    tuning = json.loads(tfile.read_text())
    tuning.update(
        strength_ok=False,
        strength_ref_eps=2.0,
        r2_gradient_inf=0.5,
        r2_score={"0.1": 0.2, "2.0": 0.75},
        r2_score_unseeded={"0.1": 0.05, "2.0": 0.4},
    )
    tfile.write_text(json.dumps(tuning))
    build_evasion_report(paths, "t")
    text = (tmp_path / "results" / "EVASION.md").read_text(encoding="utf-8")
    assert "four real-world knobs" in text
    assert "strength check FAILED" in text and "50.0%" in text and "70.0%" in text
    assert "r2_score_unseeded" in text and "started from nothing" in text
    assert "started from the gradient or transfer result" in text
    assert "not a strict superset" in text and "outside the training range" in text
    assert "never attacked" in text  # max-F1 note on seeds 1 and 2
    assert "did not detect" in text and "transfer failures" in text
    assert "search sample" in (paths.tables / "evasion_headline.md").read_text(encoding="utf-8")
    assert (paths.tables / "evasion_matched.csv").exists()


def test_report_says_when_strength_check_passed(tmp_path):
    paths = Paths(tmp_path)
    _write_run(paths, "t", _full_records())
    build_evasion_report(paths, "t")
    text = (tmp_path / "results" / "EVASION.md").read_text(encoding="utf-8")
    assert "strength check passed" in text.lower()
    # records without the out_of_box column: the share is skipped, nothing breaks
    assert "share of R2 rows outside the training range was not recorded" in text


def test_reading_survives_missing_data():
    empty = pd.DataFrame(
        columns=["model", "rung", "method", "budget_kind", "budget", "mean", "std", "n_detected"]
    )
    text = headline_reading(empty)
    assert text.count(".") >= 1 and "nan" not in text.lower()
