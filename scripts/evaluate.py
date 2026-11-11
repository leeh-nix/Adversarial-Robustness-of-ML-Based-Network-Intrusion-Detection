"""Build the evaluation tables, figures and REPORT.md from results/runs/."""

from __future__ import annotations

from idsbase.config import Paths
from idsbase.eval.report import build_report


def main() -> int:
    paths = Paths.default()
    build_report(paths)
    print(paths.root / "results" / "REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
