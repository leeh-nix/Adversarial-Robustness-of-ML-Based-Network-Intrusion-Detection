"""Tables, figures and ``results/EVASION.md`` from a finished evasion run.

Reads ``results/evasion/<name>/{records.parquet,meta.json,tuning.json}`` and writes
``results/tables/evasion_*.{csv,md}``, ``results/figures/evasion/*.png`` and
``results/EVASION.md``. Nothing here retrains or attacks anything.

Plain-language vocabulary used throughout:

* *detected*: the model's score for a clean attack flow is at or above its threshold.
* *evaded*: after the attack, the same flow scores below the threshold.
* *evasion rate*: evaded / detected, computed per model seed and then averaged over seeds.
  Flows a seed's model never detected are not counted at all (they cannot "evade").
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from idsbase.config import Paths
from idsbase.data.labels import CLASSES, FAMILIES
from idsbase.eval.insights import (
    INK,
    INK_2,
    MODEL_NAME,
    SEQ_BLUE,
    SERIES,
    SURFACE,
    save_figure,
    style,
)
from idsbase.eval.report import to_markdown

MODELS = ("xgb", "rf", "mlp")
RUNGS = ("r0", "r1", "r2")
# Order used to break ties between methods: simplest attack first, so a tie never favours the
# costlier score-based search.
METHODS = ("pgd", "transfer", "search")
RUNG_NAME = {
    "r0": "R0 (edit any feature)",
    "r1": "R1 (attacker-side features only)",
    "r2": "R2 (attacker knobs, consistent flow)",
}
RUNG_COLOR = {"r0": SERIES[6], "r1": SERIES[3], "r2": SERIES[7]}
KNOBS = (("p", "padding"), ("d", "delay"), ("k", "extra packets"))
KEYS = ["model", "cls", "rung", "method", "budget_kind", "budget", "variant", "sample"]
# A flag is raised only when the hold/stretch gap is bigger than both this and the seed noise.
VARIANT_MIN_GAP = 0.01
# Rates within this many points are described as "about the same" in the generated reading.
SAME_POINTS = 0.01


# ------------------------------------------------------------------ rates
def evasion_rates(records: pd.DataFrame, threshold: str = "fpr001") -> pd.DataFrame:
    """Evasion rate per model, class, rung, method, budget and variant, plus pooled ``all``.

    Per seed the rate is evaded / detected (flows the seed's model did not detect leave the
    denominator). ``mean`` and ``std`` (sample std, ddof = 1) are taken over seeds; ``std`` is NaN
    when only one seed has data. The ``cls == "all"`` rows pool the class counts within each seed
    first, so a big class weighs more than a small one.
    """
    det = records[f"detected_{threshold}"].astype(bool)
    ev = records[f"evaded_{threshold}"].astype(bool) & det
    work = records.assign(_det=det.astype(int), _ev=ev.astype(int))
    per_class = work.groupby([*KEYS, "seed"], as_index=False)[["_det", "_ev"]].sum()
    pooled = per_class.assign(cls="all")
    pooled = pooled.groupby([*KEYS, "seed"], as_index=False)[["_det", "_ev"]].sum()
    both = pd.concat([per_class, pooled], ignore_index=True)
    # A seed with nothing detected has no rate (NaN), and is left out of mean/std/n_seeds.
    both["rate"] = np.where(
        both["_det"] > 0, both["_ev"] / both["_det"].where(both["_det"] > 0), np.nan
    )
    out = both.groupby(KEYS, as_index=False).agg(
        mean=("rate", "mean"),
        std=("rate", lambda s: s.std(ddof=1)),
        n_detected=("_det", "mean"),
        n_seeds=("rate", "count"),
    )
    return _sorted(out)


def on_search_sample(records: pd.DataFrame) -> pd.DataFrame:
    """Records restricted, per seed, to the flows of that seed's search sample.

    Gradient and transfer attacks run on the full sample, score-based search on a smaller
    subsample with a different class mix (the big classes are capped harder). A comparison
    across methods is only fair on the same flows, so every cross-method number in the report
    uses this: each seed's rows whose ``row_id`` appears in a ``sample == "search"`` row of that
    seed, all relabelled ``sample = "search"``. A seed without search rows is kept whole.
    """
    if records.empty:
        return records
    parts = []
    for _, g in records.groupby("seed", sort=False):
        ids = g.loc[g["sample"] == "search", "row_id"].unique()
        if len(ids) == 0:
            parts.append(g)
            continue
        parts.append(g[g["row_id"].isin(ids)].assign(sample="search"))
    return pd.concat(parts, ignore_index=True)


def with_nested_radius(records: pd.DataFrame) -> pd.DataFrame:
    """Matched-size (``rho_bridge``) rows credited with evasions found at a smaller radius.

    The R0/R1 balls are nested: an adversarial row found at radius ``rho`` is also allowed at any
    radius ``rho_used >= rho``. The matched-size attack is a separate run with its own starting
    point and can miss a flow the smaller-radius run evaded (score-based search on the forest
    depends heavily on where it starts). So a bridge row counts as evaded when the same seed,
    model, rung, method and flow was evaded at any ``rho <= rho_used``. Sizes and scores of the
    row are left as they were.
    """
    if records.empty or "rho_used" not in records.columns:
        return records
    is_br = (records["budget_kind"] == "rho_bridge").to_numpy()
    plain = records[records["budget_kind"] == "rho"]
    if not is_br.any() or plain.empty:
        return records
    key = ["seed", "model", "rung", "method", "cls", "row_id"]
    flags = [c for c in ("evaded_fpr001", "evaded_maxf1") if c in records.columns]
    out = records.copy()
    idx = pd.MultiIndex.from_frame(out[key])
    for rho, g in plain.groupby("budget"):
        applies = is_br & (out["rho_used"].to_numpy() >= float(rho))
        if not applies.any():
            continue
        for flag in flags:
            won = pd.MultiIndex.from_frame(g.loc[g[flag].astype(bool), key])
            hit = applies & idx.isin(won)
            out.loc[hit, flag] = True
    return out


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    """Stable, readable row order: model, class (data order), rung, method, budget."""
    order = {
        "model": {m: i for i, m in enumerate(MODELS)},
        "rung": {r: i for i, r in enumerate(RUNGS)},
        "method": {m: i for i, m in enumerate(METHODS)},
        "cls": {c: i for i, c in enumerate([*CLASSES, "all"])},
    }
    keys = [c for c in ("model", "cls", "rung", "method", "budget_kind", "budget") if c in df]
    key_df = df[keys].copy()
    for col, mapping in order.items():
        if col in key_df:
            key_df[col] = key_df[col].map(mapping).fillna(len(mapping))
    idx = key_df.sort_values(keys, kind="stable").index
    return df.loc[idx].reset_index(drop=True)


def _pooled_hold(rates: pd.DataFrame) -> pd.DataFrame:
    """Pooled rows of the headline variant: R0/R1 have no variant ('na'), R2 uses 'hold'."""
    return rates[(rates["cls"] == "all") & rates["variant"].isin(["hold", "na"])]


def _best_rows(df: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    """The row with the highest mean in each group; ties go to the earlier method in METHODS.

    The returned rows keep the index labels they had in ``df`` so callers can flag them in place.
    """
    d = df.dropna(subset=["mean"]).rename_axis("_orig").reset_index()
    if d.empty:
        return df.iloc[0:0]
    d = _sorted(d)
    best = d.loc[d.groupby(group, sort=False)["mean"].idxmax()]
    return best.set_index("_orig").rename_axis(df.index.name)


def evasion_headline(rates: pd.DataFrame, full_rates: pd.DataFrame | None = None) -> pd.DataFrame:
    """Pooled hold-variant rates; ``best`` marks the strongest method per model/rung/budget.

    ``rates`` should come from ``on_search_sample`` records, so that ``best`` compares methods
    on the same flows. ``full_rates`` (rates of all records) adds ``full_mean``, ``full_std``
    and ``full_n_detected``: the gradient and transfer rates on the full sample, the
    larger-sample estimate for those methods (NaN for search, which only runs on the subsample).
    """
    h = _pooled_hold(rates)
    h = h[h["budget_kind"] != "rho_bridge"]
    h = _sorted(h).drop(columns=["cls", "variant"])
    group = ["model", "rung", "budget_kind", "budget"]
    best = _best_rows(h, group)
    h["best"] = False
    h.loc[best.index, "best"] = True
    h = h.reset_index(drop=True)
    if full_rates is not None:
        f = _pooled_hold(full_rates)
        f = f[(f["budget_kind"] != "rho_bridge") & (f["sample"] == "full")]
        f = f[[*group, "method", "mean", "std", "n_detected"]].rename(
            columns={"mean": "full_mean", "std": "full_std", "n_detected": "full_n_detected"}
        )
        h = h.merge(f, on=[*group, "method"], how="left")
    return h


def evasion_by_class(rates: pd.DataFrame, headline: pd.DataFrame) -> pd.DataFrame:
    """R2 per class for each model's best R2 method at the largest eps."""
    r2 = headline[headline["rung"] == "r2"]
    if r2.empty:
        return pd.DataFrame(columns=["model", "cls", "method", "sample", "budget", "mean", "std"])
    eps = float(r2["budget"].max())
    best = r2[r2["best"] & (r2["budget"] == eps)]
    parts = []
    for b in best.itertuples():
        sub = rates[
            (rates["model"] == b.model)
            & (rates["rung"] == "r2")
            & (rates["method"] == b.method)
            & (rates["variant"] == "hold")
            & (rates["budget_kind"] == "eps")
            & (rates["budget"] == eps)
        ]
        parts.append(sub)
    if not parts:
        return pd.DataFrame(columns=["model", "cls", "method", "sample", "budget", "mean", "std"])
    out = pd.concat(parts)
    cols = ["model", "cls", "method", "sample", "budget", "mean", "std", "n_detected", "n_seeds"]
    return _sorted(out)[cols].reset_index(drop=True)


def evasion_variants(records: pd.DataFrame, threshold: str = "fpr001") -> pd.DataFrame:
    """R2 ``hold`` vs ``stretch`` per model, method and eps (classes pooled), compared as pairs.

    Both variants attack the same flows on the same models, so for every seed where both exist
    the difference ``stretch - hold`` is taken, and ``mean_diff`` is the mean of those. ``differs``
    is True when ``|mean_diff|`` is above VARIANT_MIN_GAP and, with two or more seeds, also above
    the sample std of the per-seed differences. With one seed there is no noise estimate, so only
    the minimum gap applies. Seeds where a variant is missing are left out of that cell.
    """
    cols = ["model", "method", "sample", "budget", "hold_mean", "hold_std", "stretch_mean"]
    cols += ["stretch_std", "n_seeds", "mean_diff", "differs"]
    r2 = records[(records["rung"] == "r2") & records["variant"].isin(["hold", "stretch"])]
    if r2.empty:
        return pd.DataFrame(columns=cols)
    det = r2[f"detected_{threshold}"].astype(bool)
    ev = r2[f"evaded_{threshold}"].astype(bool) & det
    work = r2.assign(_det=det.astype(int), _ev=ev.astype(int))
    cell = ["model", "method", "sample", "budget"]
    per = work.groupby([*cell, "seed", "variant"], as_index=False)[["_det", "_ev"]].sum()
    per = per[per["_det"] > 0].copy()
    per["rate"] = per["_ev"] / per["_det"]
    wide = per.pivot_table(index=[*cell, "seed"], columns="variant", values="rate")
    if not {"hold", "stretch"} <= set(wide.columns):
        return pd.DataFrame(columns=cols)
    wide = wide.dropna(subset=["hold", "stretch"])
    wide["diff"] = wide["stretch"] - wide["hold"]
    out = (
        wide.reset_index()
        .groupby(cell, as_index=False)
        .agg(
            hold_mean=("hold", "mean"),
            hold_std=("hold", lambda v: v.std(ddof=1)),
            stretch_mean=("stretch", "mean"),
            stretch_std=("stretch", lambda v: v.std(ddof=1)),
            n_seeds=("diff", "count"),
            mean_diff=("diff", "mean"),
            diff_std=("diff", lambda v: v.std(ddof=1)),
        )
    )
    big = out["mean_diff"].abs() > VARIANT_MIN_GAP
    noisy = out["diff_std"].notna() & (out["mean_diff"].abs() <= out["diff_std"])
    out["differs"] = big & ~noisy
    return _sorted(out.drop(columns="diff_std"))[cols].reset_index(drop=True)


def evasion_bridge(records: pd.DataFrame, rates: pd.DataFrame, threshold: str = "fpr001"):
    """R0/R1 at the matched radius next to R2, per eps.

    R2's perturbation size is the median L-inf / L2 (MLP input space, standardised units) of its
    attempted (detected) and its successful flows; R0/R1 rows are the evasion at ``rho_bridge``
    (radius = R2's median L-inf, ``rho_used``).
    """
    det = records[f"detected_{threshold}"].astype(bool)
    ev = records[f"evaded_{threshold}"].astype(bool)
    is_r2 = (records["rung"] == "r2") & (records["variant"] == "hold")
    is_br = records["budget_kind"] == "rho_bridge"
    sel = (is_r2 | is_br) & det
    base = records[sel]
    cell = ["model", "rung", "method", "budget"]
    size = base.groupby(cell).agg(
        rho_used=("rho_used", "median"),
        linf_attempted=("linf", "median"),
        l2_attempted=("l2", "median"),
    )
    won = (
        base[ev[sel]].groupby(cell).agg(linf_evaded=("linf", "median"), l2_evaded=("l2", "median"))
    )
    rate = rates[
        (rates["cls"] == "all")
        & (
            ((rates["rung"] == "r2") & (rates["variant"] == "hold"))
            | (rates["budget_kind"] == "rho_bridge")
        )
    ].set_index(cell)[["sample", "mean", "std", "n_detected", "n_seeds"]]
    out = rate.join(size, how="left").join(won, how="left").reset_index()
    out = out.rename(columns={"budget": "eps"})
    cols = [
        "eps",
        "model",
        "rung",
        "method",
        "sample",
        "mean",
        "std",
        "n_detected",
        "n_seeds",
        "rho_used",
        "linf_attempted",
        "linf_evaded",
        "l2_attempted",
        "l2_evaded",
    ]
    out = _sorted(out.rename(columns={"eps": "budget"})).rename(columns={"budget": "eps"})
    return out[cols].sort_values(["eps"], kind="stable").reset_index(drop=True)


def _shared_methods(sub: pd.DataFrame) -> list[str]:
    """Methods every rung present in ``sub`` (one model, one eps) has a rate for, METHODS order.

    R0/R1 at matched size have gradient (or transfer) and search, like R2, in current runs;
    older runs have no R0/R1 search at matched size, and then only the shared methods count.
    """
    d = sub.dropna(subset=["mean"])
    sets = [set(g["method"]) for _, g in d.groupby("rung")]
    shared = set.intersection(*sets) if sets else set()
    return [m for m in METHODS if m in shared]


def _shared_best(sub: pd.DataFrame) -> pd.DataFrame:
    """Best row per (model, rung) of one eps, over the methods shared by all rungs of a model."""
    parts = []
    for _, g in sub.groupby("model", sort=False):
        shared = _shared_methods(g)
        parts.append(_best_rows(g[g["method"].isin(shared)], ["model", "rung"]))
    return pd.concat(parts) if parts else sub.iloc[0:0]


def evasion_matched(bridge: pd.DataFrame) -> pd.DataFrame:
    """The matched-size table with the methods side by side: one row per eps, model and rung.

    ``<method>_mean`` / ``<method>_std`` are the rates of each method; ``best_method`` is the
    strongest of the methods all three rungs share for that model (so best-versus-best compares
    like with like), and ``rho_used`` the R0/R1 radius.
    """
    cols = ["eps", "model", "rung", "rho_used"]
    if bridge is None or bridge.empty:
        return pd.DataFrame(columns=[*cols, "best_method"])
    keys = ["eps", "model", "rung"]
    out = bridge.groupby(keys, as_index=False, sort=False).agg(rho_used=("rho_used", "median"))
    for m in METHODS:
        sub = bridge[bridge["method"] == m]
        if sub.empty:
            continue
        piece = sub[[*keys, "mean", "std"]].rename(columns={"mean": f"{m}_mean", "std": f"{m}_std"})
        out = out.merge(piece, on=keys, how="left")
    best = []
    for eps, g in bridge.groupby("eps", sort=False):
        b = _shared_best(g)
        best += [(eps, r.model, r.rung, r.method) for r in b.itertuples()]
    best_df = pd.DataFrame(best, columns=[*keys, "best_method"])
    out = out.merge(best_df, on=keys, how="left")
    out = _sorted(out.rename(columns={"eps": "budget"})).rename(columns={"budget": "eps"})
    return out.sort_values("eps", kind="stable").reset_index(drop=True)


def out_of_box_shares(records: pd.DataFrame, threshold: str = "fpr001") -> dict[float, float]:
    """Share of attacked R2 ``hold`` rows (all targets and methods) outside the training range.

    R0/R1 results are clipped to the training ``[min, max]`` box and R2 rows are not (they come
    from the flow mapping), so this says how often R2 used values no model saw in training.
    Empty when the records have no ``out_of_box`` column (runs made before it existed).
    """
    if "out_of_box" not in records:
        return {}
    r2 = records[
        (records["rung"] == "r2")
        & (records["variant"] == "hold")
        & records[f"detected_{threshold}"].astype(bool)
    ]
    shares = r2.groupby("budget")["out_of_box"].mean()
    return {float(b): float(v) for b, v in shares.items()}


def evasion_overhead(records: pd.DataFrame, threshold: str = "fpr001") -> pd.DataFrame:
    """What successful R2 evasions cost, and which knob did the work (seeds pooled).

    Medians are over successful flows. ``share_*`` is the share of successes whose knob was
    non-zero (one success can use several knobs, so the shares need not add up to 1).
    """
    ev = records[f"evaded_{threshold}"].astype(bool) & records[f"detected_{threshold}"].astype(bool)
    r2 = records[(records["rung"] == "r2") & (records["variant"] == "hold") & ev]
    group = ["model", "method", "sample", "budget"]

    def summarise(g: pd.DataFrame) -> pd.Series:
        s = {
            "n_success": len(g),
            "median_add_bytes": g["add_bytes"].median(),
            "median_add_time_us": g["add_time_us"].median(),
            "median_add_packets": g["add_packets"].median(),
        }
        for col, name in KNOBS:
            s[f"share_{name.replace(' ', '_')}"] = float((g[col] > 0).mean())
        return pd.Series(s)

    parts = []
    for cls_label, frame in (("all", r2), *((c, r2[r2["cls"] == c]) for c in CLASSES)):
        if frame.empty:
            continue
        t = frame.groupby(group).apply(summarise, include_groups=False).reset_index()
        t.insert(1, "cls", cls_label)
        parts.append(t)
    if not parts:
        return pd.DataFrame(columns=[*group, "cls", "n_success"])
    out = pd.concat(parts, ignore_index=True)
    out["n_success"] = out["n_success"].astype(int)
    return _sorted(out.assign(rung="r2")).drop(columns="rung").reset_index(drop=True)


TUNING_MEANING = {
    "n_tuning_flows": "validation flows used to choose attack settings",
    "pgd_base": "starting gradient-attack settings (steps, restarts, step size)",
    "r2_eps2_base_rate": "R2 evasion on validation flows at the largest eps, starting settings",
    "r2_eps2_doubled_rate": "same, with steps and restarts doubled",
    "r0_rho05_base_rate": "R0 evasion at the middle rho (tune_rho), starting settings",
    "r0_rho05_doubled_rate": "same, with steps and restarts doubled",
    "chosen_pgd_actions": "settings used for the action-space (R2) gradient attack",
    "chosen_pgd_features": "settings used for the feature-space (R0/R1) gradient attack",
    "r2_gradient": "MLP R2 evasion by eps, gradient attack (validation flows)",
    "r2_score": (
        "MLP R2 evasion by eps, score-based search started from the gradient result "
        "(validation flows)"
    ),
    "r2_score_unseeded": (
        "MLP R2 evasion by eps, score-based search started from nothing (unseeded; shows what "
        "search alone finds)"
    ),
    "tune_eps": "the eps the step-doubling check for R2 ran at (the largest eps)",
    "tune_rho": "the rho the step-doubling check for R0 ran at (the middle rho)",
    "r2_gradient_inf": "MLP R2 gradient evasion with an effectively unlimited budget",
    "strength_ref_eps": "the eps the unlimited-budget check is compared against",
    "strength_ok": "True when the unlimited-budget result is not weaker than the reference eps",
    "mlp_r2_headline": "which MLP R2 attack was stronger and is used as the headline",
    "fingerprint": "hash identifying the tuning inputs",
    "r2_gradient_inf_chained": "same unlimited-budget check, starting from the eps results",
    "strength_tolerance": "how much weaker the unlimited-budget result may be before it fails",
    "mlp_r2_headline_rate": "the headline MLP R2 rate on validation flows",
}


def evasion_strength(tuning: dict) -> pd.DataFrame:
    """Attack-strength checks and chosen settings from ``tuning.json`` (read generically)."""
    rows = []

    def walk(prefix: str, value) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(f"{prefix}.{k}" if prefix else str(k), v)
        else:
            top = prefix.split(".")[0]
            rows.append({"setting": prefix, "value": value, "meaning": TUNING_MEANING.get(top, "")})

    walk("", tuning)
    return pd.DataFrame(rows, columns=["setting", "value", "meaning"])


def strength_summary(tuning: dict) -> str:
    """Plain statement of the attack-strength checks: did check 1 pass, and check 2's numbers."""
    ok = tuning.get("strength_ok")
    ref = tuning.get("strength_ref_eps")
    key = None if ref is None else str(float(ref))
    grad = tuning.get("r2_gradient", {})
    inf_rate = tuning.get("r2_gradient_inf")
    if ok is None:
        first = "The attack-strength check (check 1) was not recorded for this run."
    else:
        verdict = "passed" if ok else "FAILED"
        first = f"Attack-strength check {verdict}"
        if inf_rate is not None and key in grad:
            first += (
                f": with an effectively unlimited budget the MLP R2 gradient attack evaded "
                f"{_pct(inf_rate)} of validation flows, against {_pct(grad[key])} at "
                f"ε = {float(ref):g}"
            )
        first += "." if ok else " (the gradient attack may be too weak to trust)."
    parts = [first]
    seeded, unseeded = tuning.get("r2_score", {}), tuning.get("r2_score_unseeded", {})
    if key in grad and (key in seeded or key in unseeded):
        bits = [f"gradient {_pct(grad[key])}"]
        if key in seeded:
            bits.append(f"search started from the gradient result {_pct(seeded[key])}")
        if key in unseeded:
            bits.append(f"search started from nothing {_pct(unseeded[key])}")
        parts.append(f"Check 2 (MLP, R2, ε = {float(ref):g}, validation flows): {', '.join(bits)}.")
    return " ".join(parts)


# ------------------------------------------------------------------ text helpers
def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _ms(mean: float, std: float) -> str:
    if pd.isna(mean):
        return "n/a"
    return f"{mean:.4f} ± {'n/a' if pd.isna(std) else f'{std:.4f}'}"


def _num(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        if pd.isna(v):
            return "n/a"
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}"
    return str(v)


def display_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Reader-friendly copy of a table: ``mean``/``std`` pairs become ``mean ± std``, NaN is n/a."""
    out = df.copy()
    for col in [c for c in df.columns if c == "mean" or c.endswith("_mean")]:
        prefix = col[: -len("mean")]
        std = f"{prefix}std"
        if std not in out:
            continue
        label = f"{prefix.replace('_', ' ')}rate (mean ± std)"
        out[col] = [_ms(m, s) for m, s in zip(out[col], out[std], strict=True)]
        out = out.rename(columns={col: label}).drop(columns=std)
    if "model" in out:
        out["model"] = out["model"].map(lambda m: MODEL_NAME.get(m, m))
    if "rung" in out:
        out["rung"] = out["rung"].str.upper()
    for c in out.columns:
        if "rate (mean" not in c:
            out[c] = [_num(v) for v in out[c]]
    return out


def _write_table(df: pd.DataFrame, tables: Path, name: str, note: str = "") -> str:
    """Write csv (numbers, n/a for missing) and md (reader-friendly); returns the md text."""
    tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / f"{name}.csv", index=False, encoding="utf-8", na_rep="n/a")
    md = to_markdown(display_frame(df)) if len(df) else "_No data._\n"
    (tables / f"{name}.md").write_text((note + "\n\n" if note else "") + md, encoding="utf-8")
    return md


def _largest_budget_cells(head: pd.DataFrame) -> dict[tuple[str, str], tuple[float, str, float]]:
    """(model, rung) -> (best mean, method, budget) at the largest budget of the rung's own kind.

    R0/R1 budgets (rho) and R2 budgets (eps) are separate grids, so the largest is taken per
    ``budget_kind`` and nothing is dropped if the two grids differ.
    """
    cells: dict[tuple[str, str], tuple[float, str, float]] = {}
    for _, kind in head.groupby("budget_kind"):
        big = kind[kind["budget"] == kind["budget"].max()]
        for r in _best_rows(big, ["model", "rung"]).itertuples():
            cells[(r.model, r.rung)] = (float(r.mean), r.method, float(r.budget))
    return cells


def _matched_counts(bridge: pd.DataFrame | None):
    """R2 and R0/R1 at matched size, at the largest eps that has R0/R1 bridge rows.

    Best versus best over the same method set: per model, only the methods all its rungs have
    at that eps. Returns (eps, radius, best, info) with ``info`` holding the methods compared
    per model, whether any rung had to drop a method, and the seeds and flows behind it.
    """
    if bridge is None or bridge.empty:
        return None
    has_r01 = bridge[bridge["rung"].isin(["r0", "r1"])]
    if has_r01.empty:
        return None
    eps = float(has_r01["eps"].max())
    at = bridge[(bridge["eps"] == eps) & bridge["mean"].notna()]
    best = {}
    for r in _shared_best(at).itertuples():
        best[(r.model, r.rung)] = (float(r.mean), r.method, float(r.n_detected), int(r.n_seeds))
    dropped, shared = False, {}
    for m, g in at.groupby("model", sort=False):
        shared[m] = _shared_methods(g)
        dropped |= set(g["method"]) != set(shared[m])
    radius = has_r01[has_r01["eps"] == eps]["rho_used"].median()
    info = {
        "shared": shared,
        "dropped": dropped,
        "n_seeds": max((v[3] for v in best.values()), default=0),
        "flows": sorted({v[2] for v in best.values()}),
    }
    return eps, radius, best, info


def headline_reading(head: pd.DataFrame, bridge: pd.DataFrame | None = None) -> str:
    """Generated reading of the headline numbers.

    Sentence 1 gives each rung at its own largest budget, with the units named and no comparison
    across units. Sentence 2 compares R2 with R0 and R1 only at matched perturbation size, from
    the bridge table. Nothing is assumed about which rung is higher; it counts what the numbers say.
    """
    cells = _largest_budget_cells(head)
    if not cells:
        return "The headline table has no data, so there is nothing to read from it."
    rho = sorted({v[2] for (_, r), v in cells.items() if r != "r2"})
    eps = sorted({v[2] for (_, r), v in cells.items() if r == "r2"})
    units = []
    if rho:
        units.append(f"R0/R1 at radius ρ = {', '.join(f'{b:g}' for b in rho)}")
    if eps:
        units.append(f"R2 at overhead ε = {', '.join(f'{b:g}' for b in eps)}")
    parts = []
    for m in MODELS:
        shown = [f"{r.upper()} {_pct(cells[(m, r)][0])}" for r in RUNGS if (m, r) in cells]
        missing = [r.upper() for r in RUNGS if (m, r) not in cells]
        text = ", ".join(shown) if shown else "no data"
        if shown and missing:
            text += f" ({', '.join(missing)}: no data)"
        parts.append(f"{MODEL_NAME[m]}: {text}")
    first = (
        f"At each rung's largest budget ({'; '.join(units)}; different units, so this sentence "
        f"does not compare rungs), using each rung's best method, the share of detected attack "
        f"flows that evaded was {'; '.join(parts)}."
    )

    matched = _matched_counts(bridge)
    if matched is None:
        second = (
            "A matched-size comparison of R2 with R0 and R1 is not available (no R0/R1 rows at "
            "R2's perturbation size), so R2 is not compared with them here."
        )
    else:
        eps_m, radius, best, info = matched

        def versus(other: str) -> str:
            lower = same = higher = 0
            for m in MODELS:
                if (m, "r2") in best and (m, other) in best:
                    diff = best[(m, "r2")][0] - best[(m, other)][0]
                    if abs(diff) <= SAME_POINTS:
                        same += 1
                    elif diff < 0:
                        lower += 1
                    else:
                        higher += 1
            total = lower + same + higher
            if total == 0:
                return f"R2 could not be compared with {other.upper()} (no model has both)"
            return (
                f"against {other.upper()}, R2 evaded fewer flows for {lower} of {total} models, "
                f"about the same (within 1 point) for {same} and more for {higher}"
            )

        rad = f", median L-inf {radius:.2f}" if np.isfinite(radius) else ""
        flows = info["flows"]
        if not flows:
            span = "no"
        elif flows[0] == flows[-1]:
            span = f"{flows[0]:,.0f}"
        else:
            span = f"{flows[0]:,.0f} to {flows[-1]:,.0f}"
        seeds = info["n_seeds"]
        basis = (
            f"best method per rung, on {seeds} seed{'s' if seeds != 1 else ''} and {span} "
            "detected flows per model and seed"
        )
        if info["dropped"]:
            names = sorted({", ".join(v) for v in info["shared"].values() if v})
            methods = "; ".join(names) or "none"
            basis += (
                f"; this run has no matched-size rows for some methods, so only the methods all "
                f"three rungs share are compared ({methods})"
            )
        else:
            basis += "; every rung uses the same methods"
        second = (
            f"At matched perturbation size (R2 at ε = {eps_m:g}{rad}; R0/R1 given that "
            f"radius; {basis}), counting models, {versus('r0')}; {versus('r1')}."
        )
    text = f"{first} {second}"
    if "sample" in head and (head["sample"] == "search").any():
        text += (
            " Both comparisons use the smaller search sample for every method, so that all "
            "methods are judged on the same flows; they are noisier than the full-sample "
            "gradient and transfer rates (the `full` columns of the headline table)."
        )
    return text


# ------------------------------------------------------------------ figures
def _sample_name(df: pd.DataFrame) -> str:
    """'search sample' when the numbers come from ``on_search_sample`` records."""
    kinds = set(df["sample"]) if "sample" in df else set()
    if kinds == {"search"}:
        return "search sample"
    if kinds == {"full"}:
        return "full sample"
    return "full and search samples"


def _ax_note(ax, text: str) -> None:
    ax.text(0.5, 0.5, text, ha="center", va="center", color=INK_2, transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


def _percent_axis(ax) -> None:
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])


def _errbar(ax, x, mean, std, color, label, marker="o") -> None:
    ax.plot(x, mean, color=color, linewidth=1.4, marker=marker, markersize=4, label=label)
    std = np.asarray(std, dtype=float)
    ok = np.isfinite(std)
    if ok.any():
        ax.errorbar(
            np.asarray(x)[ok],
            np.asarray(mean)[ok],
            yerr=std[ok],
            fmt="none",
            ecolor=color,
            elinewidth=0.9,
            capsize=2,
        )


def fig_rate_vs_budget(head: pd.DataFrame, out: Path) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.6), sharey=True)
    cells = _largest_budget_cells(head)
    for ax, m in zip(axes, MODELS, strict=True):
        ax.set_title(MODEL_NAME[m], color=INK)
        drawn = False
        for r in RUNGS:
            if (m, r) not in cells:
                continue
            method = cells[(m, r)][1]
            d = head[(head["model"] == m) & (head["rung"] == r) & (head["method"] == method)]
            d = d.sort_values("budget")
            _errbar(
                ax, d["budget"], d["mean"], d["std"], RUNG_COLOR[r], f"{RUNG_NAME[r]}, {method}"
            )
            drawn = True
        if not drawn:
            _ax_note(ax, "no data")
            continue
        budgets = sorted(head["budget"].unique())
        ax.set_xscale("log")
        ax.set_xticks(budgets)
        ax.set_xticklabels([f"{b:g}" for b in budgets])
        ax.minorticks_off()
        ax.set_xlabel("budget (R2: eps, R0/R1: rho; different units)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    axes[0].set_ylabel("detected flows that evade")
    _percent_axis(axes[0])
    fig.suptitle(
        f"Evasion rate against attack budget, {_sample_name(head)} (error bars: std over seeds)",
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save_figure(fig, out, "01_evasion_vs_budget.png")


def fig_class_heatmap(by_class: pd.DataFrame, out: Path) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    if by_class.empty:
        _ax_note(ax, "no R2 data")
        return save_figure(fig, out, "02_r2_by_class_heatmap.png")
    present = [c for c in CLASSES if c in set(by_class["cls"])] + ["all"]
    models = [m for m in MODELS if m in set(by_class["model"])]
    grid = np.full((len(present), len(models)), np.nan)
    for i, c in enumerate(present):
        for j, m in enumerate(models):
            v = by_class[(by_class["cls"] == c) & (by_class["model"] == m)]["mean"]
            if len(v):
                grid[i, j] = v.iloc[0]
    cmap = LinearSegmentedColormap.from_list("seq", SEQ_BLUE)
    ax.imshow(np.nan_to_num(grid, nan=0.0), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    for i in range(len(present)):
        for j in range(len(models)):
            v = grid[i, j]
            label = "n/a" if np.isnan(v) else f"{100 * v:.0f}%"
            ink = "#ffffff" if (not np.isnan(v) and v >= 0.55) else INK
            ax.text(j, i, label, ha="center", va="center", fontsize=8, color=ink)
    methods = by_class.groupby("model")["method"].first()
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([f"{MODEL_NAME[m]}\n({methods[m]})" for m in models])
    ax.set_yticks(range(len(present)))
    ax.set_yticklabels(present)
    ax.axhline(len(present) - 1.5, color=INK_2, linewidth=1.0)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    eps = by_class["budget"].iloc[0]
    ax.set_title(
        f"R2 evasion by attack class at eps = {eps:g}, {_sample_name(by_class)}", color=INK
    )
    fig.tight_layout()
    return save_figure(fig, out, "02_r2_by_class_heatmap.png")


def fig_knob_usage(records: pd.DataFrame, head: pd.DataFrame, out: Path) -> str:
    """Per model, the share of successful R2 flows that used each knob, stacked by class family."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2), sharey=True)
    r2 = head[head["rung"] == "r2"]
    eps = float(r2["budget"].max()) if len(r2) else np.nan
    best = r2[r2["best"] & (r2["budget"] == eps)].set_index("model")["method"] if len(r2) else {}
    families = list(dict.fromkeys(FAMILIES[c] for c in CLASSES if c in set(records["cls"])))
    colors = dict(zip(families, SERIES, strict=False))
    for ax, m in zip(axes, MODELS, strict=True):
        ax.set_title(MODEL_NAME[m], color=INK)
        if m not in best:
            _ax_note(ax, "no data")
            continue
        s = records[
            (records["model"] == m)
            & (records["rung"] == "r2")
            & (records["variant"] == "hold")
            & (records["method"] == best[m])
            & (records["budget"] == eps)
            & records["evaded_fpr001"].astype(bool)
            & records["detected_fpr001"].astype(bool)
        ]
        if s.empty:
            _ax_note(ax, "no successful flows")
            continue
        fam = s["cls"].map(FAMILIES)
        bottom = np.zeros(len(KNOBS))
        for f in families:
            share = np.array([((s[col] > 0) & (fam == f)).sum() / len(s) for col, _ in KNOBS])
            ax.bar(
                range(len(KNOBS)),
                share,
                bottom=bottom,
                width=0.6,
                color=colors[f],
                edgecolor=SURFACE,
                linewidth=1,
                label=f,
            )
            bottom += share
        ax.grid(axis="x", visible=False)
        ax.set_xticks(range(len(KNOBS)))
        ax.set_xticklabels([n for _, n in KNOBS])
        ax.set_xlabel(f"{best[m]}, {len(s):,} successes")
    axes[0].set_ylabel("share of successful flows using the knob")
    _percent_axis(axes[0])
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes:
        h, lab = ax.get_legend_handles_labels()
        if len(h) > len(handles):
            handles, labels = h, lab
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=len(labels),
            title="attack family",
            frameon=False,
        )
    fig.suptitle(
        f"Which knob did the work (R2, eps = {eps:g}, {_sample_name(records)}); "
        "bars stacked by attack family",
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    return save_figure(fig, out, "03_knob_usage.png")


def fig_bridge(bridge: pd.DataFrame, out: Path) -> str:
    epss = sorted(bridge["eps"].unique()) if len(bridge) else []
    fig, axes = plt.subplots(
        1, max(len(epss), 1), figsize=(3.9 * max(len(epss), 1), 4.4), sharey=True
    )
    axes = np.atleast_1d(axes)
    if not epss:
        _ax_note(axes[0], "no data")
    width = 0.26
    for ax, eps in zip(axes, epss, strict=False):
        sub = bridge[bridge["eps"] == eps]
        chosen = _shared_best(sub.dropna(subset=["mean"]))
        for k, r in enumerate(RUNGS):
            xs, ys, es = [], [], []
            for i, m in enumerate(MODELS):
                best = chosen[(chosen["model"] == m) & (chosen["rung"] == r)]
                if best.empty:
                    continue
                xs.append(i + (k - 1) * width)
                ys.append(best["mean"].iloc[0])
                es.append(best["std"].iloc[0])
            if not xs:
                continue
            ax.bar(xs, ys, width=width * 0.92, color=RUNG_COLOR[r], label=RUNG_NAME[r])
            for x, y in zip(xs, ys, strict=True):
                # A zero-height bar is invisible, so every bar carries its value.
                ax.text(
                    x,
                    y + 0.012,
                    f"{100 * y:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color=INK_2,
                )
            es = np.asarray(es, dtype=float)
            ok = np.isfinite(es)
            if ok.any():
                ax.errorbar(
                    np.asarray(xs)[ok],
                    np.asarray(ys)[ok],
                    yerr=es[ok],
                    fmt="none",
                    ecolor=INK_2,
                    elinewidth=0.9,
                    capsize=2,
                )
        rho = sub[sub["rung"] != "r2"]["rho_used"].median() if len(sub) else np.nan
        title = f"eps = {eps:g}" + (f", median radius {rho:.2f}" if np.isfinite(rho) else "")
        ax.set_title(title, color=INK)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([MODEL_NAME[m] for m in MODELS])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("detected flows that evade")
    _percent_axis(axes[0])
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(
        "R0, R1 and R2 at the same perturbation size "
        f"(best of the same methods, {_sample_name(bridge)})",
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    return save_figure(fig, out, "04_bridge_matched_size.png")


# ------------------------------------------------------------------ report text
LIMITS = """\
- **Uniform actions.** Each knob is applied identically to every forward packet of a flow (the
  same padding, the same delay, the same extra packets). A smarter attacker could shape packets one
  by one, so these numbers are not an upper bound on what an attacker could do.
- **Feature level only.** The attack edits a flow's 76 summary numbers through a model of how those
  numbers are produced. It never builds or sends real packets. A small packet-level test checks the
  mapping's arithmetic against the project's own flow model. It does not check that model against
  the real CICFlowMeter extractor. It assumes forward packets without payload have length 0, and
  that each extra packet adds one `fwd_seg_size_min` of header and carries the ACK and PSH flags.
  Whether the numbers survive the real extractor is the follow-up this report does not answer.
- **Extra packets assume the flow's last packet came from the attacker.** If the last packet was
  actually a reply, the new duration is slightly over-estimated.
- **26 of the 76 features cannot be derived exactly** (flow IAT max/min/std, backward IAT,
  active/idle, bulk, subflow). `hold` (the headline) keeps their original values except for the
  ordering clamps. `stretch` lets the timing ones grow with the delay. The comparison is in the
  variants table; if the two disagree the report opens with a warning.
- **Ignored side effects.** The responder's ACKs for extra packets, bulk-transfer features, subflow
  features and active/idle periods are not modelled. A real extractor would change them.
- **R0 and R1 are deliberately allowed to be impossible flows.** They only keep numbers inside the
  training range, with no consistency between features. That is why they are an optimistic
  baseline for the attacker, not a realistic attack.
- **R1 is not a strict superset of R2.** R2 can move `flow_iat_max` (through the ordering clamp)
  and, in `stretch`, three backward-gap features, all of which R1 holds fixed. R0 and R1 results
  are clipped to the training value range and R2 rows are not. So the gap between R1 and R2 is
  not purely the cost of keeping the flow consistent. {out_of_box}
- **"Search" is a score-only search started from the gradient or transfer result.** Wherever a
  table says `search`, the search began at that target's gradient (MLP) or transferred (trees)
  row and kept it if nothing scored lower, so it is never below that row on the flows it attacks.
  The attacker is assumed able to do both. How score-only search does by itself is shown once,
  for the MLP on validation flows (`r2_score_unseeded` in the strength table).
- **Score-based numbers use a subsample** (the `search` sample; sizes in the provenance section)
  and a fixed query budget per flow, so they are noisier than full-sample gradient and transfer
  numbers, and a larger budget could find more evasions. Every comparison across methods uses
  this subsample for all methods, so that the methods are judged on the same flows.
- **Only flows every seed-0 model detected were attacked.** Evasion is measured on detected
  flows only; a flow a seed's model missed anyway is not counted (the count is in the provenance).
  On seeds 1 and 2 the transfer rows also include flows that seed's MLP did not detect: they are
  passed on unmodified and count as transfer failures for the tree models.
- **One threshold was targeted.** Attacks aim at the false-alarm rate <= 0.1% threshold. The max-F1
  table reads the same final scores at another threshold and is a lower bound, because nothing
  was aimed at it. On seeds 1 and 2 a flow detected at max-F1 but not at the 0.1% threshold was
  never attacked at all, yet it is in the max-F1 denominator.
- **Seeds vary the model, not the flows.** The std over seeds reflects retraining noise only;
  the attacked flows are one fixed sample, and with fewer than two seeds the std is n/a.
- **Nine attack classes only.** Web attacks, Infiltration and Heartbleed have too few test rows.
- **Nothing here is a deployed-defence claim.** It measures how much a model's score can be moved,
  not whether a real IDS stack would miss the traffic.
"""


def _provenance(meta: dict) -> str:
    cfg = meta.get("config", {})
    sizes = meta.get("sample_sizes", {})

    def span(kind: str) -> str:
        v = sizes.get(kind, {})
        if not v:
            return "n/a"
        lo, hi = min(v.values()), max(v.values())
        return f"{lo}" if lo == hi else f"{lo} to {hi}"

    seeds = cfg.get("seeds", [])
    undetected = meta.get("undetected", {})
    und = "; ".join(
        f"seed {s}: " + ", ".join(f"{MODEL_NAME.get(m, m)} {n}" for m, n in sorted(v.items()))
        for s, v in undetected.items()
    )
    hashes = {s: v for s, v in meta.get("model_hashes", {}).items()}
    hash_txt = "; ".join(
        f"seed {s}: " + ", ".join(f"{m} {h[:8]}" for m, h in v.items()) for s, v in hashes.items()
    )
    dirty = " (working tree had uncommitted changes)" if meta.get("git_dirty") else ""
    return "\n".join(
        [
            (
                f"- Run name `{cfg.get('name', 'n/a')}`, git commit `{str(meta.get('git_commit') or 'unknown')[:8]}`"
                f"{dirty}."
            ),
            (
                f"- Model seeds: {', '.join(map(str, seeds)) or 'n/a'}. Models are the existing "
                "corrected binary main-split detectors; nothing was retrained."
            ),
            (
                f"- Attack flows per class: {span('full')} (gradient and transfer attacks); "
                f"{span('search')} (score-based search sample)."
            ),
            (
                f"- Flows a seed's model did not detect (excluded from that seed's rates): "
                f"{und or 'n/a'}."
            ),
            (
                f"- R2 budgets eps {cfg.get('eps', 'n/a')}; R0/R1 radii rho {cfg.get('rho', 'n/a')}; "
                f"score-based queries per flow {cfg.get('queries', 'n/a')}; gradient settings "
                f"{cfg.get('pgd', 'n/a')} (the settings actually chosen are in the strength table)."
            ),
            f"- `stretch` variant run on seeds {cfg.get('stretch_seeds', 'n/a')}.",
            f"- Model hashes: {hash_txt or 'n/a'}.",
            (
                "- Thresholds come from each model's own validation predictions; attack settings were "
                "tuned on validation flows with seed-0 models only. No test flow was used to choose "
                "anything."
            ),
            "- Success is always judged by the target model's own score on the final raw features.",
        ]
    )


INTRO = """\
This report asks one question: **how easily can an attack flow be edited so that a trained
detector no longer flags it?** Three kinds of edit ("rungs") are compared:

- **R0**: change any of the 76 flow numbers freely (the textbook adversarial-example number).
- **R1**: change only the numbers an attacker could influence, but with no check that they stay
  consistent with each other.
- **R2**: the attacker only turns four real-world knobs: pad its packets, delay its packets, add
  extra packets, and choose the size of those extra packets. The flow numbers are then computed
  consistently from the knobs.

An **evasion rate** is the share of attack flows the detector caught before the attack that it
no longer catches after it. Flows it never caught are left out. All rates here use the threshold
where the detector raises at most 0.1% false alarms on benign validation flows (`fpr001`),
averaged over model seeds. "Std" is the spread between seeds; it shows as `n/a` when there is only
one seed.
"""

GUIDE = {
    "headline": (
        "Each row is one model, rung, method and budget, with all attack classes pooled. Every "
        "rung has the same two methods on every model: gradient (`pgd`, MLP) or `transfer` "
        "(trees, the MLP's result tried on them), and `search`, a score-only search started from "
        "the gradient or transfer result (the attacker is assumed able to do both). The `rate` "
        "and `best` columns use the **search sample** for every method, so all methods are "
        "judged on the same flows; `best` marks the stronger method for that model, rung and "
        "budget. The `full rate` and `full n_detected` columns are the gradient and transfer "
        "rates on the **full sample** (the larger-sample estimate for those methods; search only "
        "runs on the subsample). R2 budgets are eps, R0/R1 budgets are rho; they are different "
        "units, so use the matched-size table below for a like-for-like comparison."
    ),
    "transfer": (
        "Transfer rows (an example tuned against the MLP and then tried on a tree model) need not "
        "rise with the budget: an example tuned at a larger radius can transfer worse. On seeds 1 "
        "and 2, transfer rows include flows that seed's MLP did not detect; those are passed on "
        "unmodified and count as transfer failures."
    ),
    "by_class": (
        "R2 at the largest eps for each model's best R2 method, split by attack class, on the "
        "search sample (where the best method was chosen). Small classes have few flows, so "
        "single-class numbers are noisier than the pooled `all` row."
    ),
    "bridge": (
        "For each eps, R2's perturbation size (median L-inf and L2 in the MLP's standardised input "
        "space, for attempted flows and for successful ones) and the R0/R1 evasion rate when the "
        "radius is set to R2's median L-inf (`rho_used`). This is the like-for-like comparison. "
        "A flow already evaded at a smaller radius of the headline table counts as evaded here "
        "too, because that edited flow is also allowed at the larger radius (the sizes shown are "
        "those of the matched-radius run itself). "
        "All numbers use the search sample; the first table puts the methods side by side and "
        "names the best of the methods all three rungs share (`best_method`), the second has the "
        "sizes per method."
    ),
    "variants": (
        "R2 `hold` against `stretch` (the 26 approximated features held or stretched). Both "
        "variants attack the same flows on the same models, so they are compared as pairs: for "
        "each seed where both were run, stretch minus hold, then the mean of those differences "
        "(`mean_diff`). `differs` is True when the mean difference is larger than 0.01 and, with "
        "two or more seeds, also larger than the std of the per-seed differences (with one seed "
        "there is no noise estimate, so only the 0.01 applies)."
    ),
    "overhead": (
        "What successful R2 evasions cost: median extra bytes, extra time (microseconds) and extra "
        "packets, and the share of successes in which each knob was non-zero (one success can "
        "use several knobs). Shown pooled over classes; the csv has every class."
    ),
    "maxf1": (
        "The same pooled table read at the max-F1 threshold (rates on the search sample, `full` "
        "columns on the full sample). **This is a lower bound**: the attack was aimed at the 0.1% "
        "false-alarm threshold, not at this one, and on seeds 1 and 2 a flow detected at max-F1 "
        "but not at the 0.1% threshold was never attacked at all."
    ),
    "strength": (
        "Checks that the attacks are strong enough to trust: gradient against score-based search "
        "(started from the gradient result, and started from nothing), doubling the gradient "
        "steps, and an unlimited budget. All on validation flows with the seed-0 MLP."
    ),
}

FIGURE_GUIDE = [
    (
        "01_evasion_vs_budget.png",
        "Evasion rate against budget",
        (
            "One panel per model, one line per rung (its best method, named in the legend, with "
            "every method on the search sample so the choice compares like with like). Higher "
            "means easier to evade. Vertical bars are the std over seeds (absent with one seed). "
            "R2 and "
            "R0/R1 budgets have different units, so compare slopes here, not the x positions; "
            "transfer lines may dip."
        ),
    ),
    (
        "02_r2_by_class_heatmap.png",
        "R2 evasion by class",
        (
            "Rows are attack classes, columns are models (best R2 method in brackets), darker is a "
            "higher evasion rate at the largest eps. The bottom row pools all classes."
        ),
    ),
    (
        "03_knob_usage.png",
        "Which knob did the work",
        (
            "For the successful R2 flows, the height of each bar is the share that used that knob "
            "(non-zero), coloured by the attack family of the flow. Bars can overlap because one "
            "success can use several knobs."
        ),
    ),
    (
        "04_bridge_matched_size.png",
        "R0, R1 and R2 at matched size",
        (
            "One panel per eps. R0 and R1 get a radius equal to R2's median perturbation size, so "
            "the bars compare the rungs at comparable perturbation size. Each bar is the best of "
            "the methods all three rungs share for that model, on the search sample."
        ),
    ),
]


def _warning(variants: pd.DataFrame) -> str:
    bad = variants[variants["differs"]] if len(variants) else variants
    if bad.empty:
        return ""
    cells = ", ".join(
        f"{MODEL_NAME.get(r.model, r.model)}/{r.method}/eps {r.budget:g}" for r in bad.itertuples()
    )
    return (
        "WARNING: the `hold` and `stretch` variants give different R2 evasion rates for "
        f"{len(bad)} of {len(variants)} cells ({cells}). The headline numbers depend on how the "
        "26 approximated features are treated; read them with the variants table.\n\n"
    )


def _out_of_box_text(records: pd.DataFrame) -> str:
    shares = out_of_box_shares(records)
    if not shares:
        return (
            "The share of R2 rows outside the training range was not recorded for this run "
            "(no `out_of_box` column)."
        )
    per = "; ".join(f"ε = {b:g}: {_pct(v)}" for b, v in sorted(shares.items()))
    return (
        "Share of attacked R2 `hold` rows (all targets and methods) with some feature outside "
        f"the training range: {per}. This includes flows already outside it before any edit."
    )


def _embed(df: pd.DataFrame) -> str:
    return to_markdown(display_frame(df)) if len(df) else "_No data._\n"


# ------------------------------------------------------------------ driver
def build_evasion_report(paths: Paths, name: str) -> None:
    run = paths.evasion / name
    records = with_nested_radius(pd.read_parquet(run / "records.parquet"))
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    tuning = json.loads((run / "tuning.json").read_text(encoding="utf-8"))
    tables, fig_dir = paths.tables, paths.figures / "evasion"
    style()

    # Cross-method numbers (best flags, best-method selections, the reading, the matched-size
    # table and the figures drawing a best method) use ``common``: every method on the search
    # sample. Per-method tables (variants, overhead) and the headline's `full` columns use all
    # records, with the sample named in each row.
    common = on_search_sample(records)
    rates = evasion_rates(records, "fpr001")
    rates_c = evasion_rates(common, "fpr001")
    head = evasion_headline(rates_c, rates)
    by_class = evasion_by_class(rates_c, head)
    variants = evasion_variants(records, "fpr001")
    bridge = evasion_bridge(common, rates_c)
    matched = evasion_matched(bridge)
    overhead = evasion_overhead(records)
    maxf1 = evasion_headline(evasion_rates(common, "maxf1"), evasion_rates(records, "maxf1"))
    strength = evasion_strength(tuning)

    variants["differs"] = variants["differs"].astype(bool)
    on_ss = f"Rates use the {_sample_name(head)} for every method"
    _write_table(
        head,
        tables,
        "evasion_headline",
        note=f"{on_ss}; `full` columns: gradient and transfer on the full sample.",
    )
    _write_table(by_class, tables, "evasion_by_class", note=f"{on_ss}.")
    _write_table(bridge, tables, "evasion_bridge", note=f"{on_ss}.")
    _write_table(matched, tables, "evasion_matched", note=f"{on_ss}.")
    sample_col = "The `sample` column names the flows each row uses."
    _write_table(variants, tables, "evasion_variants", note=sample_col)
    _write_table(overhead, tables, "evasion_overhead", note=sample_col)
    _write_table(
        maxf1,
        tables,
        "evasion_maxf1",
        note=(
            "Lower bound: attacks were aimed at the fpr001 threshold. "
            f"{on_ss}; `full` columns: gradient and transfer on the full sample."
        ),
    )
    _write_table(strength, tables, "evasion_strength", note="Validation flows, seed-0 MLP.")

    fig_names = [
        fig_rate_vs_budget(head, fig_dir),
        fig_class_heatmap(by_class, fig_dir),
        fig_knob_usage(common, head, fig_dir),
        fig_bridge(bridge, fig_dir),
    ]
    for f in fig_names:
        print(f"wrote {fig_dir / f}")

    overhead_all = overhead[overhead["cls"] == "all"] if len(overhead) else overhead
    sections = [
        f"{_warning(variants)}# Constraint-aware evasion of the CICIDS2017 detectors\n",
        INTRO,
        "## How it was produced\n\n" + _provenance(meta) + "\n",
        "## Headline\n\n"
        + GUIDE["headline"]
        + "\n\n"
        + _embed(head)
        + f"\n**Reading.** {headline_reading(head, bridge)}\n\n{GUIDE['transfer']}\n",
        "## How to read each figure\n\n"
        + "\n\n".join(
            f"### {title}\n\n![{title}](figures/evasion/{file})\n\n{text}"
            for file, title, text in FIGURE_GUIDE
        )
        + "\n",
        "## Supporting tables\n",
        f"### R2 by class\n\n{GUIDE['by_class']}\n\n{_embed(by_class)}",
        (
            f"### R0, R1 and R2 at matched size\n\n{GUIDE['bridge']}\n\n{_embed(matched)}\n"
            f"{_embed(bridge)}"
        ),
        f"### `hold` against `stretch`\n\n{GUIDE['variants']}\n\n{_embed(variants)}",
        f"### Overhead and knobs\n\n{GUIDE['overhead']}\n\n{_embed(overhead_all)}",
        f"### Max-F1 threshold (lower bound)\n\n{GUIDE['maxf1']}\n\n{_embed(maxf1)}",
        (
            f"### Attack-strength checks\n\n**{strength_summary(tuning)}**\n\n"
            f"{GUIDE['strength']}\n\n{_embed(strength)}"
        ),
        "## Limits\n\n" + LIMITS.replace("{out_of_box}", _out_of_box_text(records)),
        (
            "## Files\n\nTables: `results/tables/evasion_*.csv|md`. Figures: "
            "`results/figures/evasion/`. Per-flow records: `results/evasion/<run>/records.parquet` "
            "(not tracked).\n"
        ),
    ]
    text = "\n".join(sections)
    text = re.sub(r"\n{3,}", "\n\n", text)
    (paths.root / "results" / "EVASION.md").write_text(text, encoding="utf-8")
    print(f"wrote {paths.root / 'results' / 'EVASION.md'}")
