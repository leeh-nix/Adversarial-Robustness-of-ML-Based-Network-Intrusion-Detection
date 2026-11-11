"""Row-accounting records shared by the cleaning steps."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StepLog:
    """One data-preparation step: how many rows went in and came out, and why."""

    step: str
    rows_in: int
    rows_out: int
    reason: str
