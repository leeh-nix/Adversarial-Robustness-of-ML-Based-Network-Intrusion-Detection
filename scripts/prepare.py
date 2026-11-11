"""Prepare one dataset variant: verify raw data, clean, label, deduplicate, write Parquet."""

from __future__ import annotations

import argparse

from idsbase.config import Paths
from idsbase.data.prepare import DATASET_VARIANTS, prepare
from idsbase.data.report import PrepareSummary


def format_summary(s: PrepareSummary) -> str:
    lines = [
        f"dataset: {s.version}",
        f"rows after load: {s.rows_raw}",
        "",
        f"{'step':<24}{'rows in':>12}{'rows out':>12}  reason",
    ]
    for st in s.steps:
        lines.append(f"{st.step:<24}{st.rows_in:>12}{st.rows_out:>12}  {st.reason}")
    mode = "dropped" if s.attempted_mode == "drop" else "relabelled as benign"
    lines += [
        "",
        f"attempted rows: {s.attempted_dropped} ({mode})",
        f"conflicting feature vectors: {s.conflicting_vectors}",
        f"features: {len(s.features)}",
        f"manifest hash: {s.manifest_hash}",
        "",
        f"{'class':<24}{'rows':>12}",
    ]
    lines += [f"{k:<24}{v:>12}" for k, v in s.class_counts.items()]
    lines.append(f"{'total':<24}{sum(s.class_counts.values()):>12}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=list(DATASET_VARIANTS))
    args = parser.parse_args(argv)
    print(format_summary(prepare(args.dataset, Paths.default())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
