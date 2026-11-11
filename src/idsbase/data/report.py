"""Row-accounting records shared by the cleaning steps."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class StepLog:
    """One data-preparation step: how many rows went in and came out, and why."""

    step: str
    rows_in: int
    rows_out: int
    reason: str


@dataclass
class PrepareSummary:
    """Outcome of ``prepare``: row accounting, label stats and provenance."""

    version: str
    rows_raw: int
    steps: list[StepLog]
    attempted_dropped: int  # number of Attempted rows found (dropped or relabelled)
    conflicting_vectors: int
    class_counts: dict[str, int]
    features: list[str]
    manifest_hash: str
    attempted_mode: str = "drop"  # "drop" or "benign"

    def to_json(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> PrepareSummary:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d["steps"] = [StepLog(**s) for s in d["steps"]]
        return cls(**d)
