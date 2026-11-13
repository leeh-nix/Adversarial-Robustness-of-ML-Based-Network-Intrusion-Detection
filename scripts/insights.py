"""Write the insight figures to results/figures/insights/ from finished runs (no retraining)."""

from __future__ import annotations

import argparse

from idsbase.config import Paths
from idsbase.eval.insights import FIGURES, build_insights


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", nargs="+", choices=sorted(FIGURES), help="build just these figures"
    )
    args = parser.parse_args(argv)
    build_insights(Paths.default(), args.only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
