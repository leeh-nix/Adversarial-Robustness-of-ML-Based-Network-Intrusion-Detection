import json
import math
import re
import shutil

import numpy as np
import pandas as pd
import pytest

from idsbase.config import Paths
from idsbase.evasion import run as evrun
from idsbase.evasion.actions import FlowMapper, flow_violations
from idsbase.evasion.data import eligible_sample, load_target, subsample, train_box
from idsbase.evasion.run import EvasionConfig, load_evasion_config, run_final, run_tune

COLUMNS = [
    "row_id", "cls", "model", "seed", "rung", "method", "budget_kind", "budget", "variant",
    "sample", "p", "d", "k", "q", "score_before", "score_after", "thr_fpr001", "thr_maxf1",
    "detected_fpr001", "detected_maxf1", "evaded_fpr001", "evaded_maxf1", "add_bytes",
    "add_time_us", "add_packets", "linf", "l2", "rho_used", "out_of_box",
]  # fmt: skip


def tiny_cfg(**kw) -> EvasionConfig:
    base = dict(  # noqa: C408
        name="t",
        seeds=[0],
        per_class=10,
        search_per_class=5,
        tune_per_class=6,
        sample_seed=0,
        eps=[0.1, 2.0],
        rho=[0.1, 0.5],
        variants=["hold", "stretch"],
        stretch_seeds=[0],
        queries=20,
        pgd={"steps": 4, "restarts": 2, "step_frac": 0.1},
        budget={},
    )
    base.update(kw)
    return EvasionConfig(**base)


def copy_env(src: Paths, dst_root) -> Paths:
    # The session fixture is read-only: work on a copy so the runner can write its outputs.
    for sub in ("data", "results"):
        shutil.copytree(src.root / sub, dst_root / sub)
    return Paths(dst_root)


@pytest.fixture
def env(evasion_tmp, tmp_path):
    return copy_env(evasion_tmp, tmp_path)


@pytest.fixture(scope="module")
def done(evasion_tmp, tmp_path_factory):
    """One full tune + final run shared by the read-only tests."""
    paths = copy_env(evasion_tmp, tmp_path_factory.mktemp("evrun"))
    cfg = tiny_cfg()
    run_tune(cfg, paths)
    out = run_final(cfg, paths)
    return paths, cfg, pd.read_parquet(out)


def test_final_refuses_without_tuning(env):
    with pytest.raises(FileNotFoundError, match="tuning"):
        run_final(tiny_cfg(), env)


def test_tune_writes_chosen_settings(env):
    cfg = tiny_cfg()
    res = run_tune(cfg, env)
    on_disk = json.loads((env.evasion / "t" / "tuning.json").read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(res))
    for key in ("chosen_pgd_actions", "chosen_pgd_features"):
        assert set(on_disk[key]) == {"steps", "restarts", "step_frac"}
        assert on_disk[key]["steps"] in (4, 8)
    assert isinstance(on_disk["strength_ok"], bool)
    assert on_disk["mlp_r2_headline"] in ("gradient", "score")
    assert set(on_disk["r2_gradient"]) == set(on_disk["r2_score"]) == {"0.1", "2.0"}
    tol, ref = on_disk["strength_tolerance"], on_disk["r2_gradient"]["2.0"]
    assert on_disk["strength_ok"] == (on_disk["r2_gradient_inf"] >= ref - tol)
    assert "r2_gradient_inf_chained" in on_disk
    # A score-only search started from nothing, so check 2 can show whether search alone is weaker
    assert set(on_disk["r2_score_unseeded"]) == {"0.1", "2.0"}
    assert all(0 <= v <= 1 for v in on_disk["r2_score_unseeded"].values())
    # Tuning budgets come from the config, not hard-coded values
    assert on_disk["tune_eps"] == 2.0 and on_disk["tune_rho"] == 0.5


def test_tuning_budgets_follow_the_config(env, monkeypatch):
    seen = {"eps": [], "rho": []}
    real_a, real_f = evrun.pgd_actions, evrun.pgd_features

    def spy_a(mlp, mapper, X, budget, cfg, seed, init=None):
        seen["eps"].append(budget.eps)
        return real_a(mlp, mapper, X, budget, cfg, seed, init)

    def spy_f(mlp, X, rho, *a, **kw):
        seen["rho"].append(rho)
        return real_f(mlp, X, rho, *a, **kw)

    monkeypatch.setattr(evrun, "pgd_actions", spy_a)
    monkeypatch.setattr(evrun, "pgd_features", spy_f)
    res = run_tune(tiny_cfg(eps=[0.2, 3.0], rho=[0.3, 0.7, 1.1]), env)
    assert seen["eps"][:2] == [3.0, 3.0]  # base and doubled strength runs at max(eps)
    assert seen["rho"] == [0.7, 0.7]  # the middle radius
    assert res["tune_eps"] == 3.0 and res["tune_rho"] == 0.7


def test_load_shipped_configs():
    root = Paths.default().root
    d = load_evasion_config(root / "configs" / "evasion" / "default.yaml")
    assert (d.per_class, d.search_per_class, d.queries, d.seeds) == (1000, 300, 2000, [0, 1, 2])
    s = load_evasion_config(root / "configs" / "evasion" / "smoke.yaml")
    assert (s.per_class, s.search_per_class, s.tune_per_class, s.queries) == (20, 10, 10, 50)
    assert s.seeds == [0] and s.pgd["steps"] == 10 and s.pgd["restarts"] == 2


def test_records_have_expected_columns_and_cells(done):
    _, _, df = done
    assert list(df.columns) == COLUMNS
    cells = set(zip(df.rung, df.method, df.model, df.budget_kind, df.variant, strict=True))
    for rung in ("r0", "r1"):
        for kind in ("rho", "rho_bridge"):
            assert (rung, "pgd", "mlp", kind, "na") in cells
            for m in ("xgb", "rf"):
                assert (rung, "transfer", m, kind, "na") in cells
        # Same method set as R2 on every target: search on all three, at rho and at the bridge
        for m in ("mlp", "xgb", "rf"):
            for kind in ("rho", "rho_bridge"):
                assert (rung, "search", m, kind, "na") in cells
    for variant in ("hold", "stretch"):
        assert ("r2", "pgd", "mlp", "eps", variant) in cells
        for m in ("xgb", "rf"):
            assert ("r2", "transfer", m, "eps", variant) in cells
        for m in ("mlp", "xgb", "rf"):
            assert ("r2", "search", m, "eps", variant) in cells
    # classes absent from the fixture yield no rows, they do not fail
    assert set(df.cls) <= {"dos_hulk", "ddos", "portscan"}
    # R0/R1 carry no knob or overhead columns; R2 rows do; rho_used only on bridge rows
    f = df[df.rung != "r2"]
    assert f[["p", "d", "k", "q", "add_bytes", "add_time_us", "add_packets"]].isna().all().all()
    r2 = df[df.rung == "r2"]
    assert r2[["p", "d", "k", "q", "add_bytes", "add_time_us", "add_packets"]].notna().all().all()
    bridge = df.budget_kind == "rho_bridge"
    assert df.rho_used[bridge].notna().all() and df.rho_used[~bridge].isna().all()
    assert df[["linf", "l2"]].notna().all().all()
    assert (df["sample"].isin(["full", "search"])).all()
    assert df["out_of_box"].dtype == bool
    # Bridge search rows: labelled like the other bridge rows, run on the search sample
    bs = df[(df.budget_kind == "rho_bridge") & (df.method == "search")]
    assert (bs["sample"] == "search").all() and bs.rho_used.notna().all()
    assert set(bs.budget) <= set(df[df.rung == "r2"].budget)


def test_out_of_box_flags_rows_outside_the_training_range(done, evasion_tmp):
    _, _, df = done
    target = load_target(evasion_tmp, "mlp", 0)
    sample = eligible_sample(evasion_tmp, "test", 10, 0, [target])
    lo, hi = train_box(evasion_tmp, target.features)
    pos = {r: i for i, r in enumerate(sample.row_id)}
    for variant in ("hold", "stretch"):
        r2 = df[(df.rung == "r2") & (df.variant == variant)]
        rows = np.array([pos[r] for r in r2.row_id])
        adv = FlowMapper(target.features, variant).apply_np(
            sample.X[rows], r2[["p", "d", "k", "q"]].to_numpy()
        )
        want = ((adv < lo) | (adv > hi)).any(axis=1)
        assert np.array_equal(r2.out_of_box.to_numpy(), want)
    # R0/R1 results are clipped to the box (frozen features are copied, and the toy test rows
    # sit inside the training range), so none of them is outside it.
    assert not df[df.rung != "r2"].out_of_box.any()


def test_search_rows_never_worse_than_their_gradient_or_transfer_start(done):
    _, _, df = done
    # Every search (R0, R1 and R2, plain and bridge) starts from that target's pgd or transfer
    # row, so on the flows it attacks it can only score lower.
    key = ["row_id", "model", "rung", "budget_kind", "budget", "variant"]
    s = df[(df.method == "search") & df.detected_fpr001].set_index(key).sort_index()
    g = df[df.method != "search"].set_index(key).sort_index()
    joined = s[["score_after"]].merge(
        g[["score_after"]], left_index=True, right_index=True, suffixes=("", "_start")
    )
    assert len(joined) == len(s)
    # The MLP scores in float32 and its last bits depend on the batch it is scored in.
    assert (joined.score_after <= joined.score_after_start + 1e-6).all()


def test_evaded_implies_detected_and_below_threshold(done):
    _, _, df = done
    for op in ("fpr001", "maxf1"):
        e = df[f"evaded_{op}"]
        assert (e == (df[f"detected_{op}"] & (df.score_after < df[f"thr_{op}"]))).all()
        assert (~e | df[f"detected_{op}"]).all()
    assert df.evaded_fpr001.any()  # the attacks do something on this toy problem


def test_r2_records_are_valid_flows(done, evasion_tmp):
    _, _, df = done
    target = load_target(evasion_tmp, "mlp", 0)
    X = eligible_sample(evasion_tmp, "test", 10, 0, [target]).X
    ids = eligible_sample(evasion_tmp, "test", 10, 0, [target]).row_id
    pos = {r: i for i, r in enumerate(ids)}
    for variant in ("hold", "stretch"):
        r2 = df[(df.rung == "r2") & (df.variant == variant)]
        rows = np.array([pos[r] for r in r2.row_id])
        A = r2[["p", "d", "k", "q"]].to_numpy()
        adv = FlowMapper(target.features, variant).apply_np(X[rows], A)
        bad = flow_violations(adv, target.features)
        assert not any(v.any() for v in bad.values()), [k for k, v in bad.items() if v.any()]
        assert np.array_equal(A, np.round(A))


def test_transfer_rows_reuse_mlp_actions(done):
    _, _, df = done
    key = ["row_id", "budget", "variant"]
    r2 = df[(df.rung == "r2") & (df.sample == "full")]
    mlp = r2[(r2.model == "mlp") & (r2.method == "pgd")].set_index(key)
    for m in ("xgb", "rf"):
        tr = r2[(r2.model == m) & (r2.method == "transfer")].set_index(key)
        assert len(tr) == len(mlp)
        aligned = mlp.loc[tr.index]  # same (row, budget, variant) order as the transfer rows
        for c in ("p", "d", "k", "q", "linf", "l2", "add_bytes"):
            assert np.allclose(tr[c], aligned[c])


def test_search_rows_only_on_search_sample(done):
    _, cfg, df = done
    s = df[df.method == "search"]
    assert (s["sample"] == "search").all()
    assert (df[df.method != "search"]["sample"] == "full").all()
    full_ids = set(df[df.method == "pgd"].row_id)
    assert set(s.row_id) <= full_ids
    per_cls = s.drop_duplicates("row_id").groupby("cls").size()
    assert (per_cls <= cfg.search_per_class).all()


def test_search_and_pgd_never_worse_as_budget_grows(done):
    _, _, df = done
    # Monotone by construction: scores can only fall as the budget rises (same rows, same model).
    for (rung, method, model, variant), g in df[df.budget_kind != "rho_bridge"].groupby(
        ["rung", "method", "model", "variant"]
    ):
        if method == "transfer":
            continue  # transfer inherits the MLP's monotonicity only on the MLP's own score
        piv = g.pivot_table(index="row_id", columns="budget", values="score_after")
        d = np.diff(piv.to_numpy(), axis=1)
        assert (d <= 1e-9).all(), (rung, method, model, variant)


def test_undetected_flow_is_counted_not_attacked(env, monkeypatch):
    cfg = tiny_cfg(variants=["hold"])
    run_tune(cfg, env)
    real_load, real_elig = evrun.load_target, evrun.eligible_sample
    seen = {}

    def patched_load(paths, model, seed):
        t = real_load(paths, model, seed)
        t.orig_thresholds = dict(t.thresholds)
        if model == "xgb":
            # Put the fpr001 threshold just above one search-sample flow's score.
            sample = real_elig(paths, "test", 10, 0, [real_load(paths, "xgb", 0)])
            row = subsample(sample, 5, 0)
            seen["row"] = int(row.row_id[0])
            pos = int(np.flatnonzero(sample.row_id == seen["row"])[0])
            t.thresholds = {
                **t.thresholds,
                "fpr001": float(t.score(sample.X[pos : pos + 1])[0]) + 1e-3,
            }
        return t

    def sample_with_true_thresholds(paths, split, n, seed, targets):
        # The sample itself must not change: draw it with the unpatched thresholds.
        patched = [(t, t.thresholds) for t in targets]
        for t in targets:
            t.thresholds = t.orig_thresholds
        try:
            return real_elig(paths, split, n, seed, targets)
        finally:
            for t, thr in patched:
                t.thresholds = thr

    monkeypatch.setattr(evrun, "load_target", patched_load)
    monkeypatch.setattr(evrun, "eligible_sample", sample_with_true_thresholds)
    df = pd.read_parquet(run_final(cfg, env))
    g = df[(df.model == "xgb") & (df.row_id == seen["row"])]
    assert len(g) > 0
    assert not g.detected_fpr001.any() and not g.evaded_fpr001.any()
    attacked = g[g.method == "search"]
    # Never attacked for that target: the row keeps its score and its knobs stay at zero.
    assert np.allclose(attacked.score_after, attacked.score_before)
    r2s = attacked[attacked.rung == "r2"]
    assert (r2s[["p", "d", "k"]] == 0).all().all()
    meta = json.loads((env.evasion / "t" / "meta.json").read_text(encoding="utf-8"))
    assert meta["undetected"]["0"]["xgb"] >= 1


def test_resume_skips_finished_seed_and_overwrite_redoes(env):
    cfg = tiny_cfg(variants=["hold"], rho=[0.1], eps=[0.1])
    run_tune(cfg, env)
    out = run_final(cfg, env)
    part = out.parent / "parts" / "seed0.parquet"
    assert part.exists()
    m1 = part.stat().st_mtime_ns
    run_final(cfg, env)  # finished seed: skipped
    assert part.stat().st_mtime_ns == m1
    run_final(cfg, env, overwrite=True)
    assert part.stat().st_mtime_ns > m1
    assert pd.read_parquet(out).equals(pd.read_parquet(part))


def test_meta_has_provenance(done):
    paths, cfg, _df = done
    meta = json.loads((paths.evasion / "t" / "meta.json").read_text(encoding="utf-8"))
    for key in ("git_commit", "git_dirty", "config", "tuning", "model_hashes", "sample_sizes"):
        assert key in meta
    assert meta["config"]["queries"] == cfg.queries
    assert set(meta["model_hashes"]["0"]) == {"mlp", "xgb", "rf"}
    assert meta["sample_sizes"]["full"]["dos_hulk"] <= cfg.per_class
    assert math.isfinite(meta["tuning"]["mlp_r2_headline_rate"])


def small_cfg(**kw) -> EvasionConfig:
    return tiny_cfg(variants=["hold"], rho=[0.1], eps=[0.1], **kw)


def test_strength_check_is_unchained(env, monkeypatch):
    real = evrun.pgd_actions
    chained_inf_calls = []
    last = {"zero": False}

    def spy(mlp, mapper, X, budget, cfg, seed, init=None):
        if math.isinf(budget.eps) and init is None:
            last["zero"] = True
            return np.tile([0.0, 0.0, 0.0, 1.0], (len(X), 1))  # a useless attack
        last["zero"] = False
        if math.isinf(budget.eps):
            chained_inf_calls.append(init)
        return real(mlp, mapper, X, budget, cfg, seed, init)

    monkeypatch.setattr(evrun, "pgd_actions", spy)
    # The toy MLP evades nothing, so fake the rate: strong (0.9) unless the attack did nothing.
    monkeypatch.setattr(evrun, "_rate", lambda t, X: 0.0 if last["zero"] else 0.9)
    res = run_tune(tiny_cfg(), env)
    # The unchained eps=inf run decides: a useless attack there must fail the check.
    assert res["r2_gradient_inf"] == 0.0
    assert res["strength_ok"] is False
    assert len(chained_inf_calls) == 1  # the chained rate is still recorded, under its own key
    assert res["r2_gradient_inf_chained"] == 0.9


def test_resume_refuses_after_config_change(env):
    run_tune(small_cfg(), env)
    run_final(small_cfg(), env)
    with pytest.raises(RuntimeError, match="--overwrite"):
        run_final(small_cfg(queries=21), env)
    with pytest.raises(RuntimeError, match="--overwrite"):
        run_tune(small_cfg(queries=21), env)


def test_stage_all_twice_skips_work_and_overwrite_redoes_both(env):
    cfg = small_cfg()
    tuning = env.evasion / "t" / "tuning.json"
    part = env.evasion / "t" / "parts" / "seed0.parquet"

    def stage_all(**kw):
        run_tune(cfg, env, **kw)
        run_final(cfg, env, **kw)

    stage_all()
    t1, p1, text = tuning.stat().st_mtime_ns, part.stat().st_mtime_ns, tuning.read_text()
    stage_all()
    assert tuning.stat().st_mtime_ns == t1 and tuning.read_text() == text
    assert part.stat().st_mtime_ns == p1
    stage_all(overwrite=True)
    assert tuning.stat().st_mtime_ns > t1 and part.stat().st_mtime_ns > p1


def _parts(env):
    d = env.evasion / "t" / "parts"
    return d / "seed0.parquet", d / "seed0.fp.json"


def test_fingerprint_is_written_before_the_part(env, monkeypatch):
    cfg = small_cfg()
    run_tune(cfg, env)
    part, fp_file = _parts(env)
    real = evrun._write_parquet

    def crash(dest, df):
        if dest.name.startswith("seed"):
            raise KeyboardInterrupt  # killed while saving the part
        return real(dest, df)

    monkeypatch.setattr(evrun, "_write_parquet", crash)
    with pytest.raises(KeyboardInterrupt):
        run_final(cfg, env)
    assert fp_file.exists() and not part.exists()


@pytest.mark.parametrize("missing", ["fingerprint", "part"])
def test_half_finished_seed_is_redone_not_refused(env, capsys, missing):
    cfg = small_cfg()
    run_tune(cfg, env)
    out = run_final(cfg, env)
    part, fp_file = _parts(env)
    first = pd.read_parquet(part)
    (fp_file if missing == "fingerprint" else part).unlink()
    capsys.readouterr()
    run_final(cfg, env)  # no --overwrite needed
    assert "redoing this seed" in capsys.readouterr().out
    assert part.exists() and fp_file.exists()
    pd.testing.assert_frame_equal(pd.read_parquet(part), first)
    assert pd.read_parquet(out).equals(first)


def test_fingerprint_mismatch_refuses_with_the_command_to_run(env):
    cfg = small_cfg()
    run_tune(cfg, env)
    run_final(cfg, env)
    _, fp_file = _parts(env)
    fp_file.write_text(json.dumps({"fingerprint": "0" * 64}), encoding="utf-8")
    with pytest.raises(RuntimeError) as err:
        run_final(cfg, env)
    msg = str(err.value)
    assert "uv run python scripts/evade.py --config configs/evasion/t.yaml" in msg
    assert "--stage final --overwrite" in msg


def test_model_change_is_never_silently_reused(env):
    cfg = small_cfg()
    run_tune(cfg, env)
    run_final(cfg, env)
    # Any file in a model directory is part of its hash.
    (env.runs / "corrected_binary_main_xgb__seed0" / "model" / "extra.txt").write_text("x")
    with pytest.raises(RuntimeError, match="--stage tune --overwrite"):
        run_final(cfg, env)  # tuning used the old seed-0 models
    run_tune(cfg, env, overwrite=True)
    with pytest.raises(RuntimeError, match="--stage final --overwrite"):
        run_final(cfg, env)  # the finished part was made with the old models


def test_records_version_is_part_of_the_fingerprints(env, monkeypatch):
    cfg = small_cfg()
    run_tune(cfg, env)
    run_final(cfg, env)
    monkeypatch.setattr(evrun, "RECORDS_VERSION", evrun.RECORDS_VERSION + 1)
    with pytest.raises(RuntimeError, match="--overwrite"):
        run_tune(cfg, env)
    run_tune(cfg, env, overwrite=True)
    with pytest.raises(RuntimeError, match="--stage final --overwrite"):
        run_final(cfg, env)


def _set_tuning(env, **kw):
    path = env.evasion / "t" / "tuning.json"
    tuning = json.loads(path.read_text(encoding="utf-8"))
    tuning.update(kw)
    path.write_text(json.dumps(tuning), encoding="utf-8")
    return tuning


def test_final_refuses_when_strength_check_failed(env):
    cfg = small_cfg()
    run_tune(cfg, env)
    t = _set_tuning(env, strength_ok=False, r2_gradient_inf=0.25)
    with pytest.raises(RuntimeError) as err:
        run_final(cfg, env)
    msg = str(err.value)
    ref = t["r2_gradient"][str(float(max(cfg.eps)))]
    assert "25.0%" in msg and f"{100 * ref:.1f}%" in msg and "--ignore-strength" in msg
    assert not _parts(env)[0].exists()
    out = run_final(cfg, env, ignore_strength=True)
    assert out.exists()


def test_final_refuses_stale_tuning(env):
    cfg = small_cfg()
    run_tune(cfg, env)
    _set_tuning(env, fingerprint="f" * 64)
    with pytest.raises(RuntimeError, match="--stage tune --overwrite"):
        run_final(cfg, env)


def test_final_prints_one_progress_line_per_block(env, capsys):
    cfg = small_cfg()
    run_tune(cfg, env)
    capsys.readouterr()
    run_final(cfg, env)
    out = capsys.readouterr().out.splitlines()
    blocks = [ln for ln in out if re.match(r"\[evade\] seed 0 r[012] ", ln)]
    assert any(" r2 pgd eps=0.1 hold " in ln for ln in blocks)
    assert any(" r2 search eps=0.1 hold " in ln for ln in blocks)
    assert any(" r0 pgd rho=0.1 na " in ln for ln in blocks)
    assert any(" r1 search rho_bridge=0.1 na " in ln for ln in blocks)
    assert all(re.search(r" \d+s$", ln) for ln in blocks)


def test_train_box_is_loaded_once_per_process(env, monkeypatch):
    calls = []
    real = evrun.train_box

    def counting(paths, feats):
        calls.append(1)
        return real(paths, feats)

    monkeypatch.setattr(evrun, "train_box", counting)
    evrun._BOX_CACHE.clear()
    feats = load_target(env, "mlp", 0).features
    a = evrun._train_box(env, feats)
    b = evrun._train_box(env, feats)
    assert len(calls) == 1 and a is b


def test_adding_a_seed_does_not_invalidate_finished_seed(env):
    run_tune(small_cfg(), env)
    run_final(small_cfg(), env)
    # Seed 0 passes its fingerprint check; the run then stops because seed 1 has no trained run.
    with pytest.raises(FileNotFoundError, match="seed1"):
        run_final(small_cfg(seeds=[0, 1]), env)
