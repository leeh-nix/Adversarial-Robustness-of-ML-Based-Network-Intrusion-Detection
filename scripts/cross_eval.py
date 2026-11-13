"""Score the corrected main-split test set with every original main-split run."""

from __future__ import annotations

import argparse

import yaml

from idsbase.config import Paths
from idsbase.training import predict_with_run

OUT_NAME = "cross_corrected_test_predictions.parquet"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    paths = Paths.default()
    n = 0
    for run_dir in sorted(p for p in paths.runs.glob("*") if (p / "config.yaml").is_file()):
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        if cfg["dataset"] != "original" or cfg["split"] != "main":
            continue
        out = run_dir / OUT_NAME
        if out.exists() and not args.overwrite:
            print(f"skip {run_dir.name} (exists)")
            continue
        predict_with_run(run_dir, "corrected", "test", paths).to_parquet(out, index=False)
        print(f"wrote {out}")
        n += 1
    print(f"{n} run(s) cross-evaluated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
