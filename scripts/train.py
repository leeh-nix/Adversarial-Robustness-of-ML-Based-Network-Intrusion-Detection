"""Train one experiment for one seed. Seed 0 tunes; other seeds reuse seed 0's parameters."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from idsbase.config import Paths, load_config
from idsbase.training import chosen_params_for, run_experiment, run_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    paths = Paths.default()
    cfg = load_config(args.config, root=paths.root)
    best = None
    if args.seed > 0:
        best = chosen_params_for(cfg, paths)
        if best is None:
            print(
                f"error: {run_id(cfg, 0)} not found; run seed 0 first "
                f"(--config {args.config} --seed 0)",
                file=sys.stderr,
            )
            return 1
    out = run_experiment(cfg, args.seed, paths, overwrite=args.overwrite, best_params=best)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
