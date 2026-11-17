"""Run the evasion experiment: tuning on validation flows, then the final test-sample stage."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from idsbase.config import Paths
from idsbase.evasion.run import load_evasion_config, run_final, run_tune


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", choices=["tune", "final", "all"], default="all")
    parser.add_argument("--overwrite", action="store_true", help="redo tuning and all seeds")
    parser.add_argument(
        "--ignore-strength",
        action="store_true",
        help="run the final stage even though tuning's attack-strength check failed",
    )
    args = parser.parse_args(argv)
    paths = Paths.default()
    cfg = load_evasion_config(args.config)
    t0 = time.perf_counter()
    if args.stage in ("tune", "all"):
        res = run_tune(cfg, paths, overwrite=args.overwrite)
        print(f"tuning written to {paths.evasion / cfg.name / 'tuning.json'}")
        print(f"  strength_ok={res['strength_ok']} headline={res['mlp_r2_headline']}")
    if args.stage in ("final", "all"):
        out = run_final(cfg, paths, overwrite=args.overwrite, ignore_strength=args.ignore_strength)
        print(f"wrote {out}")
    print(f"done in {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
