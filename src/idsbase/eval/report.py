"""Build result tables, figures and REPORT.md from the run directories."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve

from idsbase.config import Paths
from idsbase.data.labels import CLASSES
from idsbase.data.prepare import DATASET_VARIANTS
from idsbase.data.report import PrepareSummary
from idsbase.eval.aggregate import (
    BINARY_METRICS,
    MIN_DELTA,
    OPERATING_POINTS,
    compare,
    evaluate_run,
    mean_std,
    multiclass_predictions,
    per_class_frame,
)

EXPERIMENTS_DIR = Path(__file__).resolve().parents[3] / "configs" / "experiments"
DEFAULT_SEEDS = (0, 1, 2)
MODELS = ("xgb", "rf", "mlp")
KEYS = ["dataset", "task", "split", "model"]


# ---------------------------------------------------------------- helpers
def fmt(values) -> str:
    m, s = mean_std(list(values))
    return f"{m:.4f} ± {s:.4f}"


def to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def write_table(df: pd.DataFrame, tables: Path, name: str) -> None:
    tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / f"{name}.csv", index=False, encoding="utf-8")
    (tables / f"{name}.md").write_text(to_markdown(df), encoding="utf-8")


def _expected(seeds, names=None) -> list[tuple[str, int]]:
    if names is None:
        names = sorted(p.stem for p in EXPERIMENTS_DIR.glob("*.yaml"))
    return [(n, s) for n in names for s in seeds]


def _load_runs(paths: Paths, seeds, names=None) -> tuple[pd.DataFrame, dict[tuple[str, int], Path]]:
    dirs: dict[tuple[str, int], Path] = {}
    rows = []
    for d in sorted(paths.runs.glob("*__seed*")):
        if d.suffix == ".tmp" or not (d / "meta.json").is_file():
            continue
        r = evaluate_run(d)
        rows.append(r)
        dirs[(r["name"], r["seed"])] = d
    missing = [(n, s) for n, s in _expected(seeds, names) if (n, s) not in dirs]
    if missing:
        listing = ", ".join(f"{n} seed{s}" for n, s in missing)
        warnings.warn(f"missing runs ({len(missing)}): {listing}", UserWarning, stacklevel=3)
    return pd.DataFrame(rows), dirs


def _groups(df: pd.DataFrame, **where):
    sub = df
    for k, v in where.items():
        sub = sub[sub[k] == v]
    return sub.groupby(KEYS, sort=True)


# ---------------------------------------------------------------- tables
def prepare_table(paths: Paths) -> pd.DataFrame:
    rows = []
    for variant in DATASET_VARIANTS:
        p = paths.processed(variant).parent / f"{variant}_summary.json"
        if not p.is_file():
            continue
        s = PrepareSummary.from_json(p)
        for st in s.steps:
            rows.append(
                {
                    "variant": variant,
                    "step": st.step,
                    "rows_in": st.rows_in,
                    "rows_out": st.rows_out,
                }
            )
        rows.append(
            {
                "variant": variant,
                "step": "(summary)",
                "rows_in": s.rows_raw,
                "rows_out": sum(s.class_counts.values()),
                "attempted_count": s.attempted_dropped,
                "attempted_mode": s.attempted_mode,
                "conflicting_vectors": s.conflicting_vectors,
                "feature_count": len(s.features),
                "final_class_counts": "; ".join(f"{k}={v}" for k, v in s.class_counts.items()),
            }
        )
    return pd.DataFrame(rows).astype(object).fillna("")


def binary_main_table(runs: pd.DataFrame) -> pd.DataFrame:
    cols = ["pr_auc", "roc_auc"] + [f"{m}_{op}" for op in OPERATING_POINTS for m in BINARY_METRICS]
    rows = []
    for (dataset, _, _, model), g in _groups(runs, task="binary", split="main"):
        rows.append({"dataset": dataset, "model": model, **{c: fmt(g[c]) for c in cols}})
    return pd.DataFrame(rows)


def multiclass_main_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, _, _, model), g in _groups(runs, task="multiclass", split="main"):
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "macro_f1": fmt(g["macro_f1"]),
                "weighted_f1": fmt(g["weighted_f1"]),
            }
        )
    return pd.DataFrame(rows)


def per_class_tables(runs: pd.DataFrame, dirs) -> dict[str, pd.DataFrame]:
    out = {}
    for (dataset, _, _, model), g in _groups(runs, task="multiclass", split="main"):
        g = g.sort_values("seed")
        frames = [per_class_frame(dirs[(n, int(s))]) for n, s in zip(g["name"], g["seed"])]
        first = frames[0]  # lowest seed present (seed 0 normally)
        out[f"per_class_{dataset}_{model}"] = pd.DataFrame(
            {
                "class": list(CLASSES),
                **{
                    m: np.mean([f[m].to_numpy() for f in frames], axis=0).round(4)
                    for m in ("precision", "recall", "f1")
                },
                "support": first["support"].to_numpy(),
                "unreliable": first["unreliable"].to_numpy(),
            }
        )
    return out


def comparison_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    main = runs[runs["split"] == "main"]
    for task, metric in (("binary", "pr_auc"), ("multiclass", "macro_f1")):
        if metric not in main:  # no runs of this task in the run set
            continue
        for model in MODELS:
            sub = main[(main["task"] == task) & (main["model"] == model)]
            orig = sub[sub["dataset"] == "original"].sort_values("seed")[metric].tolist()
            variants = ["corrected"] + (["corrected_attempted_benign"] if task == "binary" else [])
            for variant in variants:
                corr = sub[sub["dataset"] == variant].sort_values("seed")[metric].tolist()
                if not orig or not corr:
                    continue
                c = compare(orig, corr)
                rows.append(
                    {
                        "task": task,
                        "model": model,
                        "corrected_variant": variant,
                        "metric": f"test_{metric}",
                        "original": f"{c['orig_mean']:.4f} ± {c['orig_std']:.4f}",
                        "corrected": f"{c['corr_mean']:.4f} ± {c['corr_std']:.4f}",
                        "delta": f"{c['delta']:+.4f}",
                        "verdict": c["verdict"],
                    }
                )
    return pd.DataFrame(rows)


def cross_eval_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    main = runs[runs["split"] == "main"]
    for task, metric in (("binary", "pr_auc"), ("multiclass", "macro_f1")):
        if metric not in main:  # no runs of this task in the run set
            continue
        for model in MODELS:
            sub = main[(main["task"] == task) & (main["model"] == model)]
            orig = sub[sub["dataset"] == "original"]
            corr = sub[sub["dataset"] == "corrected"]
            if orig.empty or corr.empty or f"cross_{metric}" not in orig:
                continue
            rows.append(
                {
                    "task": task,
                    "model": model,
                    "metric": f"test_{metric}",
                    "original_on_original": fmt(orig[metric]),
                    "original_on_corrected": fmt(orig[f"cross_{metric}"].dropna()),
                    "corrected_on_corrected": fmt(corr[metric]),
                }
            )
    return pd.DataFrame(rows)


def holdout_table(runs: pd.DataFrame) -> pd.DataFrame:
    cols = ["dos_recall_maxf1", "dos_recall_fpr001", "benign_fpr_maxf1", "benign_fpr_fpr001"]
    rows = []
    for (dataset, _, _, model), g in _groups(runs, task="binary", split="holdout_dos"):
        rows.append({"dataset": dataset, "model": model, **{c: fmt(g[c]) for c in cols}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def _seed0(runs: pd.DataFrame, dirs, **where) -> Path | None:
    sub = runs[runs["seed"] == 0]
    for k, v in where.items():
        sub = sub[sub[k] == v]
    return dirs[(sub.iloc[0]["name"], 0)] if len(sub) else None


def pr_figures(runs: pd.DataFrame, dirs, out: Path) -> list[str]:
    made = []
    for model in MODELS:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        drawn = False
        for dataset in ("original", "corrected"):
            d = _seed0(runs, dirs, dataset=dataset, task="binary", split="main", model=model)
            if d is None:
                continue
            t = pd.read_parquet(d / "test_predictions.parquet")
            p, r, _ = precision_recall_curve(t["y_true"], t["score"])
            ax.plot(r, p, label=dataset)
            drawn = True
        if drawn:
            ax.set(xlabel="recall", ylabel="precision", title=f"PR curve, test set ({model})")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / f"pr_{model}.png", dpi=120)
            made.append(f"pr_{model}.png")
        plt.close(fig)
    return made


def confusion_figures(runs: pd.DataFrame, dirs, out: Path) -> list[str]:
    made = []
    ticks = list(range(len(CLASSES)))
    for dataset in ("original", "corrected"):
        for model in MODELS:
            d = _seed0(runs, dirs, dataset=dataset, task="multiclass", split="main", model=model)
            if d is None:
                continue
            t = pd.read_parquet(d / "test_predictions.parquet")
            true, pred = multiclass_predictions(t)
            cm = confusion_matrix(true, pred, labels=list(CLASSES)).astype(float)
            rows = cm.sum(axis=1, keepdims=True)
            norm = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
            fig, ax = plt.subplots(figsize=(10, 9))
            im = ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
            ax.set_xticks(ticks, CLASSES, rotation=90)
            ax.set_yticks(ticks, CLASSES)
            ax.set(xlabel="predicted", ylabel="true", title=f"{dataset} / {model} (row-normalised)")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(out / f"confusion_{dataset}_{model}.png", dpi=110)
            plt.close(fig)
            made.append(f"confusion_{dataset}_{model}.png")
    return made


def holdout_figure(runs: pd.DataFrame, out: Path) -> list[str]:
    h = runs[(runs["split"] == "holdout_dos") & (runs["task"] == "binary")]
    if h.empty:
        return []
    datasets = sorted(h["dataset"].unique())
    width = 0.8 / len(datasets)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, dataset in enumerate(datasets):
        means, stds = [], []
        for model in MODELS:
            vals = h[(h["dataset"] == dataset) & (h["model"] == model)]["dos_recall_maxf1"]
            m, s = mean_std(vals.tolist()) if len(vals) else (0.0, 0.0)
            means.append(m)
            stds.append(s)
        ax.bar(np.arange(len(MODELS)) + i * width, means, width, yerr=stds, label=dataset)
    ax.set_xticks(np.arange(len(MODELS)) + width * (len(datasets) - 1) / 2, MODELS)
    ax.set(ylabel="DoS recall (max-F1 threshold)", ylim=(0, 1.05), title="Held-out DoS family")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "holdout_dos.png", dpi=120)
    plt.close(fig)
    return ["holdout_dos.png"]


# ---------------------------------------------------------------- report
def _section(title: str, name: str, df: pd.DataFrame) -> str:
    if df.empty:
        return f"### {title}\n\n_no runs for {name}_\n"
    return f"### {title}\n\n{to_markdown(df)}\n[{name}.csv](tables/{name}.csv)\n"


def build_report(paths: Paths, seeds: tuple[int, ...] = DEFAULT_SEEDS, expected_names=None) -> None:
    """``expected_names``: experiment names that should have runs (default: every YAML)."""
    runs, dirs = _load_runs(paths, seeds, expected_names)
    paths.tables.mkdir(parents=True, exist_ok=True)
    paths.figures.mkdir(parents=True, exist_ok=True)

    tables: list[tuple[str, str, pd.DataFrame]] = [
        ("Data preparation", "prepare_summary", prepare_table(paths))
    ]
    if not runs.empty:
        tables += [
            ("Binary, main split", "binary_main", binary_main_table(runs)),
            ("Multiclass, main split", "multiclass_main", multiclass_main_table(runs)),
            ("Original vs corrected", "comparison", comparison_table(runs)),
            ("Cross-evaluation", "cross_eval", cross_eval_table(runs)),
            ("Held-out DoS", "holdout_dos", holdout_table(runs)),
        ]
        pc = per_class_tables(runs, dirs)
        tables += [(f"Per class: {n[10:]}", n, df) for n, df in pc.items()]
    for _, name, df in tables:
        write_table(df, paths.tables, name)

    figures: list[str] = []
    if not runs.empty:
        figures += pr_figures(runs, dirs, paths.figures)
        figures += confusion_figures(runs, dirs, paths.figures)
        figures += holdout_figure(runs, paths.figures)

    lines = [
        "# CICIDS2017 baseline: original vs corrected release",
        "",
        "## How these results were produced",
        "",
        (
            f"- Seeds {', '.join(map(str, seeds))}; data split seed 42. "
            "Tables show mean ± std (sample std, ddof=1) over seeds."
        ),
        (
            "- A difference counts only if |Δ| exceeds both the summed seed stds and "
            f"{MIN_DELTA}; otherwise it is reported as `within noise`."
        ),
        "- Hyperparameters tuned on seed 0 only (validation set) and reused for the other seeds.",
        (
            "- Thresholds are chosen on the validation set only: max-F1, and the smallest "
            "threshold with FPR ≤ 0.001 (`fpr001`). They are then applied to the test set."
        ),
        "- A multiclass class with test support < 30 is flagged `unreliable`.",
        (
            "- Attempted rows: `original` and `corrected` drop them; "
            "`corrected_attempted_benign` relabels them as benign."
        ),
        (
            "- Cross-evaluation scores the corrected test set with the original-trained models, "
            "using thresholds from the original run's own validation predictions."
        ),
        "",
        "## Caveats",
        "",
        (
            "- Cross-evaluation scores the corrected re-extraction of the same captured traffic, "
            "so it measures label/extraction shift, not generalisation to new traffic."
        ),
        (
            "- The `portscan` class differs between versions in size and composition: the "
            "original collapses to about 1.9k distinct flows after deduplication, and the "
            "corrected release merges `Infiltration - Portscan` into portscan. Per-class "
            "numbers are not comparable to published results."
        ),
        (
            "- Macro-F1 is sensitive to classes flagged `unreliable` (fewer than 30 test rows); "
            "compare it with care."
        ),
        (
            "- Attack prevalence differs between versions, which shifts the PR-AUC baseline "
            "(the score of a random classifier)."
        ),
        (
            "- XGBoost seed variance comes from row and column subsampling (0.8); "
            "the other models vary through their own seeded randomness."
        ),
        "",
        "## Tables",
        "",
    ]
    lines += [_section(t, n, df) for t, n, df in tables]
    lines += ["## Figures", ""]
    lines += [f"![{f}](figures/{f})" for f in figures]
    out = paths.root / "results" / "REPORT.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
