import dataclasses
import importlib.util
import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

from conftest import cfg as tiny_cfg

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_all.py"


def _load_run_all():
    spec = importlib.util.spec_from_file_location("run_all", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_all"] = mod
    spec.loader.exec_module(mod)
    return mod


def _smoke_root(out: str) -> Path:
    line = next(x for x in out.splitlines() if x.startswith("smoke root: "))
    return Path(line.removeprefix("smoke root: ").strip())


def test_smoke_runs_whole_pipeline(prepared_tmp, capsys):
    run_all = _load_run_all()
    env_before = os.environ.get("IDS_ROOT")
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        code = run_all.main(["--smoke"], root=prepared_tmp.root)
    elapsed = time.perf_counter() - t0
    out = capsys.readouterr().out
    root = _smoke_root(out)
    try:
        assert code == 0, out
        assert (root / "results" / "REPORT.md").is_file()
        assert list((root / "results" / "runs").glob("*/meta.json"))
        assert not (prepared_tmp.root / "results" / "runs").exists()
        assert os.environ.get("IDS_ROOT") == env_before
        assert elapsed < 120
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_no_match_returns_2(prepared_tmp, capsys):
    run_all = _load_run_all()
    assert run_all.main(["--only", "nope_*"], root=prepared_tmp.root) == 2
    assert "no configs match nope_*" in capsys.readouterr().out


def test_resume_skips_existing_seed0_and_reuses_params(prepared_tmp, capsys, monkeypatch):
    run_all = _load_run_all()
    name = "original_binary_main_rf"
    seen = []
    real = run_all.run_experiment

    def fake(c, seed, paths, overwrite=False, best_params=None):
        seen.append((c.name, seed, best_params))
        return real(c, seed, paths, overwrite=overwrite, best_params=best_params)

    monkeypatch.setattr(run_all, "run_experiment", fake)
    # seed 0 pre-seeded with a known chosen_params, using the tiny grid
    c = tiny_cfg("original", "binary", "main", "rf")
    real(c, 0, prepared_tmp)
    seed0 = prepared_tmp.runs / f"{c.name}__seed0"
    meta = json.loads((seed0 / "meta.json").read_text(encoding="utf-8"))
    real_load = run_all.load_config

    def tiny(p, root=None):
        c = real_load(p, root=root)
        return dataclasses.replace(tiny_cfg(c.dataset, c.task, c.split, c.model), name=c.name)

    monkeypatch.setattr(run_all, "load_config", tiny)
    monkeypatch.setattr(
        run_all, "build_report", lambda *a, **k: None
    )  # partial runs: not under test
    code = run_all.main(["--only", name], root=prepared_tmp.root)
    cap = capsys.readouterr()
    out = cap.out
    assert code == 0, cap.err
    assert f"{name} seed 0: skipped (exists)" in out
    assert [(n, s) for n, s, _ in seen] == [(name, 1), (name, 2)]
    assert all(b == meta["chosen_params"] for _, _, b in seen)
    assert (prepared_tmp.runs / f"{name}__seed2" / "meta.json").is_file()


def test_failure_in_one_config_does_not_stop_others(prepared_tmp, capsys, monkeypatch):
    run_all = _load_run_all()
    real = run_all.run_experiment

    def fake(c, seed, paths, overwrite=False, best_params=None):
        if c.name == "original_binary_main_xgb":
            raise RuntimeError("boom")
        return real(c, seed, paths, overwrite=overwrite, best_params=best_params)

    monkeypatch.setattr(run_all, "run_experiment", fake)
    monkeypatch.setattr(run_all, "_shrink", lambda c: c)
    real_load = run_all.load_config

    def tiny(p, root=None):
        c = real_load(p, root=root)
        return dataclasses.replace(tiny_cfg(c.dataset, c.task, c.split, c.model), name=c.name)

    monkeypatch.setattr(run_all, "load_config", tiny)
    monkeypatch.setattr(
        run_all, "build_report", lambda *a, **k: None
    )  # partial runs: not under test
    code = run_all.main(["--only", "original_binary_main_*"], root=prepared_tmp.root)
    captured = capsys.readouterr()
    assert code == 1
    assert "original_binary_main_xgb__seed0: boom" in captured.err
    for ok in ("rf", "mlp"):
        assert (prepared_tmp.runs / f"original_binary_main_{ok}__seed0" / "meta.json").is_file()
