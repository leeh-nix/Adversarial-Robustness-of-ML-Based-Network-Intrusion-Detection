"""Write the evasion tables, figures and results/EVASION.md from a finished evasion run."""

from __future__ import annotations

import argparse

from idsbase.config import Paths
from idsbase.evasion.report import build_evasion_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="default", help="run name under results/evasion/")
    args = parser.parse_args(argv)
    build_evasion_report(Paths.default(), args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
