"""Canonical class labels, families and attempted-row handling."""

from __future__ import annotations

import re
from typing import Literal

import pandas as pd

from idsbase.data.report import StepLog
from idsbase.data.schema import LABEL_COLUMN

CLASSES: tuple[str, ...] = (
    "benign",
    "dos_hulk",
    "dos_goldeneye",
    "dos_slowloris",
    "dos_slowhttptest",
    "ddos",
    "portscan",
    "ftp_patator",
    "ssh_patator",
    "bot",
    "web_bruteforce",
    "web_xss",
    "web_sqli",
    "infiltration",
    "heartbleed",
    "infiltration_portscan",
)

FAMILIES: dict[str, str] = {
    "benign": "benign",
    "dos_hulk": "dos",
    "dos_goldeneye": "dos",
    "dos_slowloris": "dos",
    "dos_slowhttptest": "dos",
    "ddos": "ddos",
    "portscan": "portscan",
    "ftp_patator": "bruteforce",
    "ssh_patator": "bruteforce",
    "bot": "bot",
    "web_bruteforce": "web",
    "web_xss": "web",
    "web_sqli": "web",
    "infiltration": "infiltration",
    "heartbleed": "heartbleed",
    "infiltration_portscan": "infiltration",
}

# Keys are normalised labels (lowercase, non-alphanumeric runs -> one space, stripped).
LABEL_ALIASES: dict[str, str] = {
    "benign": "benign",
    "dos hulk": "dos_hulk",
    "dos goldeneye": "dos_goldeneye",
    "dos slowloris": "dos_slowloris",
    "dos slowhttptest": "dos_slowhttptest",
    "ddos": "ddos",
    "portscan": "portscan",
    "ftp patator": "ftp_patator",
    "ssh patator": "ssh_patator",
    "bot": "bot",
    "botnet": "bot",
    "web attack brute force": "web_bruteforce",
    "web attack xss": "web_xss",
    "web attack sql injection": "web_sqli",
    "infiltration": "infiltration",
    "heartbleed": "heartbleed",
    "infiltration portscan": "infiltration_portscan",
}

_ATTEMPTED_SUFFIX = " attempted"


def _normal_form(raw: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(raw).lower()).strip()


def normalise_label(raw: str) -> str:
    """Map a raw label string of either release to a class name in ``CLASSES``."""
    key = _normal_form(raw)
    try:
        return LABEL_ALIASES[key]
    except KeyError:
        raise ValueError(f"unknown label {raw!r} (normalised {key!r})") from None


def is_attempted(raw: str) -> bool:
    """True for corrected-release ``... - Attempted`` labels."""
    form = _normal_form(raw)
    return form == "attempted" or form.endswith(_ATTEMPTED_SUFFIX)


def _strip_attempted(raw: str) -> str:
    return _normal_form(raw).removesuffix(_ATTEMPTED_SUFFIX)


def add_label_columns(
    df: pd.DataFrame, attempted: Literal["drop", "benign"] = "drop"
) -> tuple[pd.DataFrame, list[StepLog], int]:
    """Add ``y_multi``, ``y_binary`` and ``family``; handle Attempted rows.

    ``attempted="drop"`` removes them (step ``"attempted"``); ``"benign"`` keeps
    them relabelled as benign (step ``"attempted_relabelled"``). Returns the
    number of attempted rows either way.
    """
    if attempted not in ("drop", "benign"):
        raise ValueError(f"attempted must be 'drop' or 'benign', got {attempted!r}")
    labels = df[LABEL_COLUMN]
    mask = labels.map(is_attempted).astype(bool)
    n_att = int(mask.sum())
    rows_in = len(df)

    out = df.copy()
    classes = labels.map(lambda s: normalise_label(_strip_attempted(s)))
    if attempted == "drop":
        out = out.loc[~mask].copy()
        classes = classes.loc[~mask]
        log = StepLog("attempted", rows_in, len(out), "dropped Attempted-category flows")
    else:
        classes = classes.where(~mask, "benign")
        log = StepLog(
            "attempted_relabelled", rows_in, len(out), "relabelled Attempted flows as benign"
        )
    out["y_multi"] = classes
    out["y_binary"] = (classes != "benign").astype(int)
    out["family"] = classes.map(FAMILIES)
    return out, [log], n_att
