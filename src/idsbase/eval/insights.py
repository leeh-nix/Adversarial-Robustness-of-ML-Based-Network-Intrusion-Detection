"""Insight figures built from finished runs and the prepared data (no retraining).

Seven figures, each answering one question; `scripts/insights.py` writes them to
``results/figures/insights/``; ``results/INSIGHTS.md`` (hand-written) explains how to read them.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import roc_curve

from idsbase.config import Paths
from idsbase.data.labels import CLASSES, FAMILIES
from idsbase.data.splits import load_split
from idsbase.eval.aggregate import per_class_frame, thresholds
from idsbase.models.preprocess import LogStandardiser
from idsbase.models.xgb import XGBModel
from idsbase.training import _load_arrays, predict_with_run

# ------------------------------------------------------------------ style
# Reference categorical palette (validated light-mode order), chart chrome and ink.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

MODEL_COLOR = {"xgb": SERIES[0], "rf": SERIES[1], "mlp": SERIES[2]}
MODEL_NAME = {"xgb": "XGBoost", "rf": "Random Forest", "mlp": "MLP"}
VERSION_NAME = {
    "original": "Original",
    "corrected": "Corrected",
    "corrected_attempted_benign": "Corrected, Attempted → benign",
}

# Eight display groups for the 2-D map (fixed order -> fixed colour).
MAP_GROUPS = ("benign", "dos", "ddos", "portscan", "bruteforce", "web", "bot", "rare")
MAP_GROUP_NAME = {
    "benign": "Benign",
    "dos": "DoS (4 kinds)",
    "ddos": "DDoS",
    "portscan": "PortScan",
    "bruteforce": "FTP/SSH brute force",
    "web": "Web attacks",
    "bot": "Bot",
    "rare": "Infiltration + Heartbleed",
}

# Direction groups for feature importance.
DIRECTIONS = ("forward", "backward", "whole flow")
DIRECTION_NAME = {
    "forward": "Forward (sent by the flow's initiator)",
    "backward": "Backward (sent by the responder)",
    "whole flow": "Whole flow / both directions",
}


def style() -> None:
    """Apply the shared light chart style (also used by the evasion report)."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "font.size": 9,
            "text.color": INK,
        }
    )


def save_figure(fig, out: Path, name: str) -> str:
    """Write ``fig`` to ``out/name`` at 150 dpi and close it; returns the file name."""
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return name


# Old private names stay valid so existing callers keep working.
_style = style
_save = save_figure


# ------------------------------------------------------------------ pure helpers
def feature_direction(name: str) -> str:
    """Which side of the flow a CICFlowMeter feature describes."""
    n = name.lower()
    if n.startswith(("fwd_", "subflow_fwd")) or "_fwd_" in n:
        return "forward"
    if n.startswith(("bwd_", "subflow_bwd")) or "_bwd_" in n:
        return "backward"
    return "whole flow"


def map_group(cls: str) -> str:
    """Display group for the 2-D map."""
    fam = FAMILIES[cls]
    return "rare" if fam in ("infiltration", "heartbleed") else fam


def waterfall_frame(summary: pd.DataFrame) -> pd.DataFrame:
    """Per variant: rows after loading, then after each cleaning step, with rows removed."""
    steps = summary[summary["step"] != "(summary)"]
    rows = []
    for variant, g in steps.groupby("variant", sort=False):
        rows.append(
            {"variant": variant, "stage": "loaded", "rows": int(g["rows_in"].iloc[0]), "removed": 0}
        )
        for r in g.itertuples(index=False):
            rows.append(
                {
                    "variant": variant,
                    "stage": r.step,
                    "rows": int(r.rows_out),
                    "removed": int(r.rows_in) - int(r.rows_out),
                }
            )
    return pd.DataFrame(rows)


def stratified_sample(labels: np.ndarray, cap: int, seed: int) -> np.ndarray:
    """Positions of at most ``cap`` rows per label (all rows of smaller labels)."""
    rng = np.random.default_rng(seed)
    picks = []
    for lab in np.unique(labels):
        pos = np.flatnonzero(labels == lab)
        picks.append(pos if len(pos) <= cap else rng.choice(pos, cap, replace=False))
    return np.sort(np.concatenate(picks))


# ------------------------------------------------------------------ run access
def _run(paths: Paths, name: str, seed: int = 0) -> Path:
    d = paths.runs / f"{name}__seed{seed}"
    if not (d / "meta.json").is_file():
        raise FileNotFoundError(f"missing run {d.name}; run scripts/run_all.py first")
    return d


def _preds(run: Path, file: str = "test_predictions.parquet") -> pd.DataFrame:
    return pd.read_parquet(run / file)


def _log10_score(s: np.ndarray, floor: float) -> np.ndarray:
    return np.log10(np.clip(s, 10.0**floor, 1.0))


# ------------------------------------------------------------------ 1. cleaning waterfall
STAGE_LABEL = {
    "loaded": "Loaded",
    "non_finite": "Drop NaN / inf",
    "attempted": "Drop Attempted",
    "attempted_relabelled": "Attempted → benign",
    "conflicting_duplicates": "Drop conflicting\nduplicates",
    "exact_duplicates": "Drop exact\nduplicates",
}


def fig_cleaning(paths: Paths, out: Path) -> str:
    df = waterfall_frame(pd.read_csv(paths.tables / "prepare_summary.csv"))
    variants = list(dict.fromkeys(df["variant"]))
    fig, axes = plt.subplots(1, len(variants), figsize=(4.2 * len(variants), 3.8), sharey=True)
    for ax, v in zip(np.atleast_1d(axes), variants):
        g = df[df["variant"] == v].reset_index(drop=True)
        x = np.arange(len(g))
        ax.bar(x, g["rows"] / 1e6, width=0.62, color=SERIES[0], edgecolor=SURFACE, linewidth=2)
        for i, r in g.iterrows():
            label = f"{r.rows / 1e6:.2f}M"
            if r.removed:
                label += f"\n−{r.removed:,}"
            ax.text(
                i, r.rows / 1e6 + 0.04, label, ha="center", va="bottom", fontsize=7, color=INK_2
            )
        ax.set_xticks(x, [STAGE_LABEL.get(s, s) for s in g["stage"]], rotation=35, ha="right")
        kept = g["rows"].iloc[-1] / g["rows"].iloc[0]
        ax.set_title(f"{VERSION_NAME.get(v, v)}: {kept:.0%} kept")
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("Rows (millions)")
    np.atleast_1d(axes)[0].set_ylim(0, df["rows"].max() / 1e6 * 1.18)
    fig.suptitle("How many flows survive each cleaning step", fontweight="bold", color=INK)
    fig.tight_layout()
    return _save(fig, out, "01_cleaning_waterfall.png")


# ------------------------------------------------------------------ 2. per-class F1 heatmap
def per_class_f1(paths: Paths, seeds=(0, 1, 2)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean test F1 per class (rows) x run (columns), and test support per class x version."""
    f1, support = {}, {}
    for version in ("original", "corrected"):
        for model in ("xgb", "rf", "mlp"):
            frames = [
                per_class_frame(_run(paths, f"{version}_multiclass_main_{model}", s)) for s in seeds
            ]
            f1[f"{VERSION_NAME[version]}\n{MODEL_NAME[model]}"] = pd.concat(
                [f["f1"] for f in frames], axis=1
            ).mean(axis=1)
            support[version] = frames[0]["support"]
    return pd.DataFrame(f1).reindex(CLASSES), pd.DataFrame(support).reindex(CLASSES)


def fig_per_class(paths: Paths, out: Path) -> str:
    f1, support = per_class_f1(paths)
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(SEQ_BLUE)
    fig, ax = plt.subplots(figsize=(8.6, 6.6))
    ax.imshow(f1.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    for j, col in enumerate(f1.columns):
        version = "original" if col.startswith("Original") else "corrected"
        for i, cls in enumerate(f1.index):
            v = f1.iloc[i, j]
            unreliable = support.loc[cls, version] < 30
            ink = "#ffffff" if v >= 0.55 and not unreliable else INK
            ax.text(
                j,
                i,
                f"{v:.2f}" + ("*" if unreliable else ""),
                ha="center",
                va="center",
                fontsize=7.5,
                color=ink,
            )
            if unreliable:
                ax.add_patch(
                    plt.Rectangle(
                        (j - 0.5, i - 0.5),
                        1,
                        1,
                        facecolor=SURFACE,
                        alpha=0.62,
                        edgecolor="none",
                        zorder=2,
                    )
                )
    for x in np.arange(-0.5, f1.shape[1], 1):
        ax.axvline(x, color=SURFACE, linewidth=2)
    for y in np.arange(-0.5, f1.shape[0], 1):
        ax.axhline(y, color=SURFACE, linewidth=2)
    ax.axvline(2.5, color=INK_2, linewidth=1.2)
    ax.set_xticks(range(f1.shape[1]), f1.columns)
    ax.xaxis.tick_top()
    ax.set_yticks(
        range(len(f1.index)),
        [
            f"{c}  (n={support.loc[c, 'original']:,} / {support.loc[c, 'corrected']:,})"
            for c in f1.index
        ],
    )
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Test F1 (mean of 3 seeds)")
    cb.outline.set_visible(False)
    ax.set_title("Per-class F1: where each model and dataset version succeeds", pad=38)
    fig.text(
        0.01,
        -0.01,
        "n = test rows (original / corrected).  * faded: fewer than 30 test rows in that version, so the F1 is unreliable.",
        fontsize=7.5,
        color=INK_2,
    )
    fig.tight_layout()
    return _save(fig, out, "02_per_class_f1_heatmap.png")


# ------------------------------------------------------------------ 3. detection vs false alarms
def fig_low_fpr(paths: Paths, out: Path, benign_per_day: float = 1_000_000) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, version in zip(axes, ("original", "corrected")):
        for model in ("xgb", "rf", "mlp"):
            p = _preds(_run(paths, f"{version}_binary_main_{model}"))
            fpr, tpr, _ = roc_curve(p["y_true"], p["score"])
            keep = fpr > 0
            ax.plot(
                fpr[keep],
                np.clip(1 - tpr[keep], 1e-5, 1),
                color=MODEL_COLOR[model],
                linewidth=2,
                label=MODEL_NAME[model],
            )
        ax.set_xscale("log")
        ax.set_xlim(1e-5, 1e-1)
        ax.set_yscale("log")
        ax.set_ylim(5e-5, 0.2)
        for f in (1e-4, 1e-3):
            ax.axvline(f, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
            ax.text(
                f * 1.12,
                0.1,
                f"FPR {f:g}\n≈ {f * benign_per_day:,.0f} false\nalerts/day",
                fontsize=7,
                color=INK_2,
                va="top",
            )
        ax.set_title(VERSION_NAME[version])
        ax.set_xlabel("False-alarm rate (share of benign flows flagged), log scale")
    axes[0].set_ylabel("Missed attacks (share), log scale: lower is better")
    axes[1].legend(loc="upper right")
    fig.suptitle(
        "Binary detection where it matters: very low false-alarm rates (seed 0)",
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.01,
        -0.02,
        f"Alert counts assume {benign_per_day:,.0f} benign flows per day. ROC-AUC rounds to 1.0000 for every model; "
        "the left edge of these curves is where they actually differ.",
        fontsize=7.5,
        color=INK_2,
    )
    fig.tight_layout()
    return _save(fig, out, "03_detection_vs_false_alarms.png")


# ------------------------------------------------------------------ 4. cross-eval score histograms
def _hist(ax, values: np.ndarray, color: str, label: str, bins: np.ndarray) -> None:
    w = np.full(len(values), 1.0 / max(len(values), 1))
    ax.hist(
        values,
        bins=bins,
        weights=w,
        color=color,
        alpha=0.55,
        label=label,
        edgecolor=SURFACE,
        linewidth=0.4,
    )


def fig_cross_eval_scores(paths: Paths, out: Path) -> str:
    floor = -40
    bins = np.linspace(floor, 0, 81)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for row, model in enumerate(("mlp", "xgb")):
        run = _run(paths, f"original_binary_main_{model}")
        thr = thresholds(_preds(run, "val_predictions.parquet"))["maxf1"]
        for col, (file, title) in enumerate(
            (
                ("test_predictions.parquet", "on original test (its own data)"),
                (
                    "cross_corrected_test_predictions.parquet",
                    "on corrected test (shifted features)",
                ),
            )
        ):
            ax = axes[row, col]
            p = _preds(run, file)
            s = _log10_score(p["score"].to_numpy(), floor)
            y = p["y_true"].to_numpy()
            _hist(ax, s[y == 0], SERIES[0], "Benign flows", bins)
            _hist(ax, s[y == 1], SERIES[1], "Attack flows", bins)
            ax.axvline(np.log10(max(thr, 10.0**floor)), color=INK, linewidth=1)
            ax.text(
                np.log10(max(thr, 10.0**floor)) - 0.6,
                0.93,
                "threshold",
                transform=ax.get_xaxis_transform(),
                ha="right",
                fontsize=7,
                color=INK,
            )
            ax.set_yscale("log")
            ax.set_ylim(1e-5, 1.5)
            ax.set_title(f"Original-trained {MODEL_NAME[model]} {title}", fontsize=10)
            if col == 0:
                ax.set_ylabel("Share of flows (log)")
            if row == 1:
                ax.set_xlabel(f"log10(attack score), clipped at {floor}")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle(
        "Cross-evaluation: the MLP's ranking flips on the corrected data, XGBoost's holds",
        fontweight="bold",
        color=INK,
    )
    fig.tight_layout()
    return _save(fig, out, "04_cross_eval_score_distributions.png")


# ------------------------------------------------------------------ 5. feature importance
def xgb_gain(run: Path) -> pd.Series:
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    model = XGBModel.load(run / "model")
    gain = model.model.get_booster().get_score(importance_type="total_gain")
    feats = meta["features"]
    s = pd.Series(
        {f: gain.get(f"f{i}", gain.get(f, 0.0)) for i, f in enumerate(feats)}, dtype=float
    )
    return s / s.sum()


def fig_feature_importance(paths: Paths, out: Path, top: int = 15) -> str:
    gains = {v: xgb_gain(_run(paths, f"{v}_binary_main_xgb")) for v in ("original", "corrected")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    dir_color = dict(zip(DIRECTIONS, SERIES[:3]))
    for ax, (v, g) in zip(axes, gains.items()):
        g = g.sort_values(ascending=False).head(top)[::-1]
        colors = [dir_color[feature_direction(f)] for f in g.index]
        ax.barh(
            range(len(g)), g.to_numpy(), color=colors, height=0.7, edgecolor=SURFACE, linewidth=2
        )
        ax.set_yticks(range(len(g)), g.index)
        for i, val in enumerate(g.to_numpy()):
            ax.text(val + 0.005, i, f"{val:.1%}", va="center", fontsize=7, color=INK_2)
        ax.set_xlim(0, g.max() * 1.22)
        ax.set_title(f"{VERSION_NAME[v]} (binary XGBoost, seed 0)")
        ax.set_xlabel("Share of total gain")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.grid(axis="y", visible=False)
        top3 = g[::-1].head(3).sum()
        ax.text(
            0.98,
            0.03,
            f"top 3 = {top3:.0%} of gain",
            transform=ax.transAxes,
            ha="right",
            fontsize=8,
            color=INK_2,
        )
    handles = [plt.Rectangle((0, 0), 1, 1, color=dir_color[d]) for d in DIRECTIONS]
    fig.legend(
        handles,
        [DIRECTION_NAME[d] for d in DIRECTIONS],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        "Which features the detector relies on, coloured by who sends the packets",
        fontweight="bold",
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return _save(fig, out, "05_feature_importance_by_direction.png")


# ------------------------------------------------------------------ 6. held-out DoS scores
def fig_holdout_scores(paths: Paths, out: Path) -> str:
    floor = -8
    bins = np.linspace(floor, 0, 65)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, version in zip(axes, ("original", "corrected")):
        run = _run(paths, f"{version}_binary_holdout_dos_xgb")
        thr = thresholds(_preds(run, "val_predictions.parquet"))
        test = _preds(run)  # benign test rows + every DoS row (never seen in training)
        main = predict_with_run(run, version, "test", paths)  # main test, for seen attack families
        fam = pd.read_parquet(paths.processed(version), columns=["row_id", "family"]).set_index(
            "row_id"
        )["family"]
        seen = main[~fam.loc[main["row_id"]].isin(["benign", "dos"]).to_numpy()]
        y = test["y_true"].to_numpy()
        s = _log10_score(test["score"].to_numpy(), floor)
        _hist(ax, s[y == 0], SERIES[0], "Benign", bins)
        _hist(
            ax,
            _log10_score(seen["score"].to_numpy(), floor),
            SERIES[2],
            "Attacks seen in training",
            bins,
        )
        _hist(ax, s[y == 1], SERIES[1], "DoS (never seen)", bins)
        for key, ls, label in (("maxf1", "-", "max-F1"), ("fpr001", (0, (3, 2)), "FPR 0.001")):
            t = np.log10(max(thr[key], 10.0**floor))
            ax.axvline(t, color=INK, linewidth=1, linestyle=ls)
            ax.text(
                t - 0.08,
                0.95,
                label,
                transform=ax.get_xaxis_transform(),
                fontsize=7,
                color=INK,
                va="top",
                ha="right",
            )
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 1.5)
        ax.set_title(f"{VERSION_NAME[version]}, XGBoost seed 0")
        ax.set_xlabel(f"log10(attack score), clipped at {floor}")
    axes[0].set_ylabel("Share of flows (log)")
    axes[0].legend(loc="upper center")
    fig.suptitle(
        "An attack family the model never saw scores between benign and known attacks",
        fontweight="bold",
        color=INK,
    )
    fig.tight_layout()
    return _save(fig, out, "06_holdout_dos_scores.png")


# ------------------------------------------------------------------ 7. 2-D map
def embed_sample(paths: Paths, version: str, cap: int, seed: int) -> pd.DataFrame:
    features = json.loads((_run(paths, f"{version}_binary_main_xgb") / "meta.json").read_text())[
        "features"
    ]
    ids = load_split(paths.splits(version, "main"))["train"]
    X, y, _, _ = _load_arrays(paths, version, features, {"train": ids}, "multiclass")["train"]
    pos = stratified_sample(y, cap, seed)
    Z = LogStandardiser().fit(X[pos]).transform(X[pos])
    Z = PCA(n_components=30, random_state=seed).fit_transform(Z)
    xy = TSNE(n_components=2, perplexity=40, init="pca", random_state=seed).fit_transform(Z)
    cls = np.asarray(CLASSES)[y[pos]]
    return pd.DataFrame(
        {"x": xy[:, 0], "y": xy[:, 1], "cls": cls, "group": [map_group(c) for c in cls]}
    )


def fig_map(paths: Paths, out: Path, cap: int = 1500, seed: int = 0) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
    color = dict(zip(MAP_GROUPS, SERIES))
    for ax, version in zip(axes, ("original", "corrected")):
        d = embed_sample(paths, version, cap, seed)
        for g in MAP_GROUPS:
            part = d[d["group"] == g]
            if len(part):
                ax.scatter(
                    part["x"],
                    part["y"],
                    s=4,
                    color=color[g],
                    alpha=0.7,
                    linewidths=0,
                    label=MAP_GROUP_NAME[g],
                )
        ax.set_title(f"{VERSION_NAME[version]} ({len(d):,} training flows)")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=6, color=color[g])
        for g in MAP_GROUPS
    ]
    fig.legend(
        handles,
        [MAP_GROUP_NAME[g] for g in MAP_GROUPS],
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.04),
    )
    fig.suptitle(
        f"2-D map (t-SNE) of a training sample: up to {cap:,} flows per class",
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.5,
        0.925,
        "Axes have no units; distances between far-apart clusters are not meaningful. Small classes are shown in full.",
        ha="center",
        fontsize=7.5,
        color=INK_2,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.92))
    return _save(fig, out, "07_tsne_map.png")


FIGURES = {
    "cleaning": fig_cleaning,
    "per_class": fig_per_class,
    "low_fpr": fig_low_fpr,
    "cross_eval": fig_cross_eval_scores,
    "importance": fig_feature_importance,
    "holdout": fig_holdout_scores,
    "map": fig_map,
}


def build_insights(paths: Paths, only: list[str] | None = None) -> list[str]:
    _style()
    out = paths.figures / "insights"
    names = []
    for key, fn in FIGURES.items():
        if only and key not in only:
            continue
        names.append(fn(paths, out))
        print(f"wrote {out / names[-1]}")
    return names
