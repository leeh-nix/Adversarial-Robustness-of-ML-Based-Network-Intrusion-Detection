"""Run every experiment (3 seeds each), cross-evaluate, and build the report.

Runs whose directory already exists are skipped, so an interrupted run resumes.
--smoke runs the whole pipeline on a small sample in a temp directory.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import fnmatch
import importlib.util
import os
import shutil
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path

import pandas as pd

from idsbase.config import ExperimentConfig, Paths, load_config
from idsbase.data.manifest import MANIFEST_NAME
from idsbase.data.prepare import DATASET_VARIANTS
from idsbase.data.splits import make_holdout_split, make_main_split, save_split
from idsbase.eval.report import build_report
from idsbase.training import chosen_params_for, run_experiment, run_id

REPO_ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
SMOKE_ROWS_PER_CLASS = 300
SMOKE_SEED = 42


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_smoke_root(source: Paths) -> Paths:
    """Temp root with a stratified sample of each processed parquet, fresh splits, manifests."""
    smoke = Paths(Path(tempfile.mkdtemp(prefix="ids-smoke-")))
    for variant, (src_release, _) in DATASET_VARIANTS.items():
        pq = source.processed(variant)
        if not pq.is_file():
            continue
        df = pd.read_parquet(pq)
        parts = [
            g.sample(min(len(g), SMOKE_ROWS_PER_CLASS), random_state=SMOKE_SEED)
            for _, g in df.groupby("y_multi")
        ]
        sample = pd.concat(parts).sort_values("row_id").reset_index(drop=True)
        out = smoke.processed(variant)
        out.parent.mkdir(parents=True, exist_ok=True)
        sample.to_parquet(out, index=False)
        summary = pq.parent / f"{variant}_summary.json"
        if summary.is_file():
            shutil.copy(summary, out.parent / summary.name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # tiny classes go wholly to train
            main = make_main_split(sample)
        save_split(main, smoke.splits(variant, "main"))
        save_split(make_holdout_split(sample, main), smoke.splits(variant, "holdout_dos"))
        raw_dst = smoke.raw(src_release)
        raw_dst.mkdir(parents=True, exist_ok=True)
        manifest = source.raw(src_release) / MANIFEST_NAME
        if manifest.is_file():
            shutil.copy(manifest, raw_dst / MANIFEST_NAME)
    return smoke


def _shrink(cfg: ExperimentConfig) -> ExperimentConfig:
    first = copy.deepcopy(cfg.grid[0])
    if cfg.model == "mlp":
        first["max_epochs"] = 1
    return dataclasses.replace(cfg, grid=[first])


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="tiny end-to-end run in a temp dir")
    parser.add_argument("--only", metavar="PATTERN", help="fnmatch on the experiment name")
    parser.add_argument("--overwrite", action="store_true", help="redo runs that already exist")
    args = parser.parse_args(argv)

    source = Paths(root) if root is not None else Paths.default()
    paths = _build_smoke_root(source) if args.smoke else source
    if args.smoke:
        print(f"smoke root: {paths.root}", flush=True)

    yamls = sorted((REPO_ROOT / "configs" / "experiments").glob("*.yaml"))
    cfgs = [load_config(p, root=REPO_ROOT) for p in yamls]
    if args.only:
        cfgs = [c for c in cfgs if fnmatch.fnmatch(c.name, args.only)]
    if not cfgs:
        print(f"no configs match {args.only}")
        return 2
    if args.smoke:
        cfgs = [_shrink(c) for c in cfgs]

    old_env = os.environ.get("IDS_ROOT")
    os.environ["IDS_ROOT"] = str(paths.root)
    t_start = time.perf_counter()
    failures: list[str] = []
    attempted = [
        c.name for c in cfgs if not (args.smoke and not paths.processed(c.dataset).is_file())
    ]
    try:
        total = len(cfgs) * len(SEEDS)
        i = 0
        for cfg in cfgs:
            for seed in SEEDS:
                i += 1
                rid = run_id(cfg, seed)
                tag = f"[{i}/{total}] {cfg.name} seed {seed}"
                if args.smoke and not paths.processed(cfg.dataset).is_file():
                    print(f"{tag}: skipped (no data for {cfg.dataset})", flush=True)
                    continue
                if (paths.runs / rid).exists() and not args.overwrite:
                    print(f"{tag}: skipped (exists)", flush=True)
                    continue
                t0 = time.perf_counter()
                try:
                    best = chosen_params_for(cfg, paths) if seed > 0 else None
                    if seed > 0 and best is None:
                        raise RuntimeError(f"seed 0 run missing for {cfg.name}")
                    run_experiment(cfg, seed, paths, overwrite=args.overwrite, best_params=best)
                except Exception as exc:  # noqa: BLE001 - keep going; report at the end
                    traceback.print_exc()
                    print(f"{tag}: FAILED ({exc})", flush=True)
                    failures.append(f"{rid}: {exc}")
                    continue
                print(f"{tag}: done in {time.perf_counter() - t0:.0f} s", flush=True)

        try:
            cross = _load_script("cross_eval")
            cross.main(["--overwrite"] if args.overwrite else [])
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            failures.append(f"cross_eval: {exc}")
        try:
            build_report(paths, seeds=SEEDS, expected_names=attempted)
            print(paths.root / "results" / "REPORT.md", flush=True)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            failures.append(f"report: {exc}")
    finally:
        if old_env is None:
            os.environ.pop("IDS_ROOT", None)
        else:
            os.environ["IDS_ROOT"] = old_env

    print(f"total elapsed: {time.perf_counter() - t_start:.0f} s")
    if failures:
        print(f"{len(failures)} failure(s):", file=sys.stderr)
        for f in failures:
            print(f"  {f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
