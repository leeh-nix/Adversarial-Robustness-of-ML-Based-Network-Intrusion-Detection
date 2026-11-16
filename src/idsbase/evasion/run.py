"""Config-driven evasion experiment: a tuning stage on validation flows, then the final stage.

Tuning (seed-0 models, validation flows, all classes pooled) fixes the attack strength before
any test flow is touched. The final stage then attacks the test sample with the seed-0 sample
definition against every seed's models and writes one row per flow x target x seed x rung x
method x budget x variant.

Two rules shape the code:

* A flow that a target does not detect at the fpr001 threshold is counted but never attacked for
  that target (it keeps its original row and zero actions). Evading a detector that never caught
  the flow would be meaningless.
* Budgets run in ascending order and every attack gets the previous budget's result as ``init``
  (and the attacks keep the better of ``init`` and their own result), so evasion cannot fall as
  the budget grows. That is what "monotone by construction" means here.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from idsbase.config import Paths
from idsbase.evasion.actions import FlowMapper, flow_violations
from idsbase.evasion.attacks import (
    PGDConfig,
    _to_z,
    feature_rung,
    pgd_actions,
    pgd_features,
    random_search_features,
    search_actions,
)
from idsbase.evasion.budget import Budget, BudgetConfig
from idsbase.evasion.data import (
    Target,
    eligible_sample,
    load_target,
    subsample,
    train_box,
)
from idsbase.training import RENAME_RETRIES, _git, file_sha256

MODELS = ("mlp", "xgb", "rf")
TREES = ("xgb", "rf")
RUNGS = ("r0", "r1")
ZERO_ACTION = np.array([0.0, 0.0, 0.0, 1.0])
# Doubling PGD steps and restarts must buy more than this much evasion to be adopted.
TUNE_GAIN = 0.02
# eps = inf may fall this far short of the largest eps (restart noise) before the attack is weak.
STRENGTH_TOLERANCE = 0.02

COLUMNS = [
    "row_id", "cls", "model", "seed", "rung", "method", "budget_kind", "budget", "variant",
    "sample", "p", "d", "k", "q", "score_before", "score_after", "thr_fpr001", "thr_maxf1",
    "detected_fpr001", "detected_maxf1", "evaded_fpr001", "evaded_maxf1", "add_bytes",
    "add_time_us", "add_packets", "linf", "l2", "rho_used",
]  # fmt: skip


@dataclass
class EvasionConfig:
    name: str
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    per_class: int = 1000
    search_per_class: int = 300
    tune_per_class: int = 200
    sample_seed: int = 0
    eps: list[float] = field(default_factory=lambda: [0.1, 0.5, 2.0])
    rho: list[float] = field(default_factory=lambda: [0.1, 0.5, 2.0])
    variants: list[str] = field(default_factory=lambda: ["hold", "stretch"])
    stretch_seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    queries: int = 2000
    pgd: dict = field(default_factory=lambda: {"steps": 100, "restarts": 5, "step_frac": 0.1})
    budget: dict = field(default_factory=dict)

    def pgd_config(self) -> PGDConfig:
        return PGDConfig(**self.pgd)

    def budget_config(self) -> BudgetConfig:
        return BudgetConfig(**self.budget)


def load_evasion_config(path: Path) -> EvasionConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return EvasionConfig(**raw)


# --- small file helpers --------------------------------------------------------------------


def _replace(tmp: Path, dest: Path) -> None:
    """Rename ``tmp`` over ``dest``; retried because Windows can hold the file briefly."""
    for attempt in range(RENAME_RETRIES + 1):
        try:
            tmp.replace(dest)
            return
        except PermissionError:
            if attempt == RENAME_RETRIES:
                raise
            time.sleep(1)


def _write_text(dest: Path, text: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    _replace(tmp, dest)


def _write_parquet(dest: Path, df: pd.DataFrame) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    df.to_parquet(tmp, index=False)
    _replace(tmp, dest)


def _out_dir(cfg: EvasionConfig, paths: Paths) -> Path:
    return paths.evasion / cfg.name


# --- helpers shared by both stages ---------------------------------------------------------


def _load_targets(paths: Paths, seed: int) -> dict[str, Target]:
    return {m: load_target(paths, m, seed) for m in MODELS}


def _scorer(target: Target):
    """``target.score`` that tolerates zero rows (tree models fail on empty input)."""
    return lambda X: target.score(X) if len(X) else np.zeros(0)


def _rate(target: Target, X_adv: np.ndarray) -> float:
    """Share of flows whose adversarial row scores below the target's fpr001 threshold."""
    if len(X_adv) == 0:
        return float("nan")
    return float((_scorer(target)(X_adv) < target.thresholds["fpr001"]).mean())


def _better_rows(score, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per row the lower-scoring of two candidate rows (ties keep ``a``)."""
    return np.where((score(b) < score(a))[:, None], b, a)


def _better_actions(score, mapper: FlowMapper, X: np.ndarray, a: np.ndarray, b: np.ndarray):
    sa, sb = score(mapper.apply_np(X, a)), score(mapper.apply_np(X, b))
    return np.where((sb < sa)[:, None], b, a)


def _check_valid(mapper, X, A, features, row_id, label) -> np.ndarray:
    """Edited rows of the final integer actions; a rule violation is a hard error."""
    adv = mapper.apply_np(X, A)
    touched = (adv != X).any(axis=1)  # rows the actions really changed
    if touched.any():
        bad = flow_violations(adv[touched], features)
        hits = {rule: row_id[touched][v].tolist() for rule, v in bad.items() if v.any()}
        if hits:
            msg = "; ".join(f"{rule}: row_ids {ids[:10]}" for rule, ids in hits.items())
            raise AssertionError(f"R2 produced invalid flows ({label}): {msg}")
    return adv


# --- tuning --------------------------------------------------------------------------------


def _doubled(c: PGDConfig) -> PGDConfig:
    return PGDConfig(steps=2 * c.steps, restarts=2 * c.restarts, step_frac=c.step_frac)


def _fingerprint(obj) -> str:
    """Short stable hash of a JSON-able object (used to tell whether outputs still match)."""
    text = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _seed_hashes(targets: dict[str, Target]) -> dict[str, str]:
    return {m: _model_hash(t.run_dir) for m, t in targets.items()}


def _tune_fingerprint(cfg: EvasionConfig, seed0_hashes: dict[str, str]) -> str:
    """Config fields that change what tuning computes, plus the seed-0 models it used."""
    keys = ("tune_per_class", "sample_seed", "eps", "queries", "pgd", "budget")
    return _fingerprint({"config": {k: getattr(cfg, k) for k in keys}, "models": seed0_hashes})


def run_tune(cfg: EvasionConfig, paths: Paths, overwrite: bool = False) -> dict:
    """Fix attack settings on validation flows with the seed-0 models; write tuning.json.

    A finished tuning.json is reused when it was made with the same settings and models;
    otherwise this refuses (``overwrite`` redoes it).
    """
    targets = _load_targets(paths, 0)
    fp = _tune_fingerprint(cfg, _seed_hashes(targets))
    path = _out_dir(cfg, paths) / "tuning.json"
    if path.exists() and not overwrite:
        done = json.loads(path.read_text(encoding="utf-8"))
        if done.get("fingerprint") != fp:
            raise RuntimeError(
                f"{path} was made with a different config or seed-0 models; "
                "rerun with --overwrite to redo tuning (and then the final stage)"
            )
        print("[evade] tuning.json is current, skipping tuning", flush=True)
        return done
    mlp = targets["mlp"]
    feats = mlp.features
    val = eligible_sample(paths, "val", cfg.tune_per_class, cfg.sample_seed, list(targets.values()))
    X = val.X
    bcfg = cfg.budget_config()
    box = train_box(paths, feats)
    mapper = FlowMapper(feats, "hold")
    base = cfg.pgd_config()
    out: dict = {"fingerprint": fp, "n_tuning_flows": len(X), "pgd_base": asdict(base)}

    def r2(eps, pgd_cfg, init=None):
        A = pgd_actions(mlp.model, mapper, X, Budget(X, feats, eps, bcfg), pgd_cfg, 0, init)
        return A, _rate(mlp, mapper.apply_np(X, A))

    # 1. Is the base PGD strength enough? Double steps and restarts once; adopt on a real gain.
    _, r2_base = r2(2.0, base)
    _, r2_dbl = r2(2.0, _doubled(base))
    chosen_a = _doubled(base) if r2_dbl - r2_base > TUNE_GAIN else base
    free, up = feature_rung(feats, "r0")

    def r0(pgd_cfg):
        adv = pgd_features(mlp.model, X, 0.5, free, up, box, pgd_cfg, 0)
        return _rate(mlp, adv)

    r0_base, r0_dbl = r0(base), r0(_doubled(base))
    chosen_f = _doubled(base) if r0_dbl - r0_base > TUNE_GAIN else base
    out.update(
        r2_eps2_base_rate=r2_base,
        r2_eps2_doubled_rate=r2_dbl,
        r0_rho05_base_rate=r0_base,
        r0_rho05_doubled_rate=r0_dbl,
        chosen_pgd_actions=asdict(chosen_a),
        chosen_pgd_features=asdict(chosen_f),
    )

    # 3. Gradient vs score-based R2 on the MLP at each eps (budgets ascending, results chained).
    eps_list = sorted(set(cfg.eps))
    grad, score_based = {}, {}
    prev_g = prev_s = None
    for eps in eps_list:
        budget = Budget(X, feats, eps, bcfg)
        A_g, grad[str(float(eps))] = r2(eps, chosen_a, prev_g)
        prev_g = A_g
        init = A_g if prev_s is None else _better_actions(_scorer(mlp), mapper, X, A_g, prev_s)
        prev_s = search_actions(_scorer(mlp), mapper, X, budget, cfg.queries, 1, init)
        score_based[str(float(eps))] = _rate(mlp, mapper.apply_np(X, prev_s))
    ref = str(float(eps_list[-1]))
    out.update(r2_gradient=grad, r2_score=score_based)

    # 2. Strength check: with no budget limit (only the physical ones) the attack must not be
    # clearly weaker than at the largest eps. It runs from scratch (init=None): starting from the
    # eps result would make the comparison true by construction and hide a weak attack.
    _, inf_rate = r2(math.inf, chosen_a)
    _, inf_chained = r2(math.inf, chosen_a, prev_g)
    out.update(
        r2_gradient_inf=inf_rate,
        r2_gradient_inf_chained=inf_chained,
        strength_tolerance=STRENGTH_TOLERANCE,
        strength_ref_eps=float(eps_list[-1]),
        strength_ok=bool(inf_rate >= grad[ref] - STRENGTH_TOLERANCE),
        mlp_r2_headline="gradient" if grad[ref] >= score_based[ref] else "score",
        mlp_r2_headline_rate=max(grad[ref], score_based[ref]),
    )
    _write_text(_out_dir(cfg, paths) / "tuning.json", json.dumps(out, indent=2))
    return out


# --- final stage ---------------------------------------------------------------------------


class _Seed:
    """Everything one seed's pass needs: targets, the sample, clean scores, detection flags."""

    def __init__(self, cfg, paths, seed, targets, full, ss, tuning):
        self.cfg, self.seed, self.targets = cfg, seed, targets
        self.mlp = targets["mlp"]
        self.feats = self.mlp.features
        self.full, self.ss = full, ss
        self.X = full.X
        self.box = train_box(paths, self.feats)
        self.bcfg = cfg.budget_config()
        self.pgd_a = PGDConfig(**tuning["chosen_pgd_actions"])
        self.pgd_f = PGDConfig(**tuning["chosen_pgd_features"])
        self.before = {m: _scorer(t)(self.X) for m, t in targets.items()}
        self.det = {m: self.before[m] >= t.thresholds["fpr001"] for m, t in targets.items()}
        self.z0 = _to_z(self.mlp.model.transformer, self.X)
        self.frames: list[pd.DataFrame] = []

    def emit(
        self, idx, model, rung, method, kind, budget, variant, sample, X_adv, A=None, rho_used=None
    ) -> pd.DataFrame:
        t = self.targets[model]
        n = len(idx)
        sb, sa = self.before[model][idx], _scorer(t)(X_adv)
        thr_f, thr_m = t.thresholds["fpr001"], t.thresholds["maxf1"]
        det_f, det_m = sb >= thr_f, sb >= thr_m
        # Distances live in this seed's MLP input space (float64, not the float32 transform()).
        dz = _to_z(self.mlp.model.transformer, X_adv) - self.z0[idx]
        nan = np.full(n, np.nan)
        cols = {"p": nan, "d": nan, "k": nan, "q": nan}
        over = {"add_bytes": nan, "add_time_us": nan, "add_packets": nan}
        if A is not None:
            cols = dict(zip("pdkq", A.T, strict=True))
            # eps = inf: overhead does not depend on the limits, only on the actions.
            o = Budget(self.X[idx], self.feats, math.inf, self.bcfg).overhead(torch.from_numpy(A))
            over = {k: v.numpy() for k, v in o.items()}
        df = pd.DataFrame(
            {
                "row_id": self.full.row_id[idx],
                "cls": self.full.cls[idx],
                "model": model,
                "seed": self.seed,
                "rung": rung,
                "method": method,
                "budget_kind": kind,
                "budget": float(budget),
                "variant": variant,
                "sample": sample,
                **cols,
                "score_before": sb,
                "score_after": sa,
                "thr_fpr001": thr_f,
                "thr_maxf1": thr_m,
                "detected_fpr001": det_f,
                "detected_maxf1": det_m,
                "evaded_fpr001": det_f & (sa < thr_f),
                "evaded_maxf1": det_m & (sa < thr_m),
                **over,
                "linf": np.abs(dz).max(axis=1) if n else nan,
                "l2": np.sqrt((dz**2).sum(axis=1)) if n else nan,
                "rho_used": np.full(n, np.nan if rho_used is None else rho_used),
            }
        )
        self.frames.append(df)
        return df

    # -- R0 / R1 ----------------------------------------------------------------------------

    def mlp_features(self, rung, rho, prev) -> np.ndarray:
        """PGD on the MLP for flows it detects; the rest stay unmodified. Returns all rows."""
        free, up = feature_rung(self.feats, rung)
        idx = np.flatnonzero(self.det["mlp"])
        adv = self.X.copy()
        init = None if prev is None else prev[idx]
        adv[idx] = pgd_features(
            self.mlp.model, self.X[idx], rho, free, up, self.box, self.pgd_f, self.seed, init
        )
        return adv

    def feature_block(self, rung, rho, kind, budget, prev, rho_used=None) -> np.ndarray:
        n = np.arange(len(self.X))
        adv = self.mlp_features(rung, rho, prev)
        self.emit(n, "mlp", rung, "pgd", kind, budget, "na", "full", adv, rho_used=rho_used)
        for m in TREES:
            self.emit(n, m, rung, "transfer", kind, budget, "na", "full", adv, rho_used=rho_used)
        return adv

    def feature_search(self, rung, rho, adv, prev_search) -> None:
        free, up = feature_rung(self.feats, rung)
        for m in TREES:
            t = self.targets[m]
            cand = self.ss[self.det[m][self.ss]]
            if len(cand):  # flows this target does not detect are never attacked
                init = _better_rows(_scorer(t), adv[cand], prev_search[m][cand])
                prev_search[m][cand] = random_search_features(
                    _scorer(t),
                    self.mlp.model.transformer,
                    self.X[cand],
                    rho,
                    free,
                    up,
                    self.box,
                    self.cfg.queries,
                    self.seed + 1,
                    init,
                )
            self.emit(
                self.ss, m, rung, "search", "rho", rho, "na", "search", prev_search[m][self.ss]
            )

    # -- R2 ---------------------------------------------------------------------------------

    def r2_block(self, mapper, variant, eps, prevA, prev_search) -> tuple[np.ndarray, pd.DataFrame]:
        X, feats = self.X, self.feats
        n = np.arange(len(X))
        idx = np.flatnonzero(self.det["mlp"])
        A = np.tile(ZERO_ACTION, (len(X), 1))
        A[idx] = pgd_actions(
            self.mlp.model,
            mapper,
            X[idx],
            Budget(X[idx], feats, eps, self.bcfg),
            self.pgd_a,
            self.seed,
            None if prevA is None else prevA[idx],
        )

        def adv_of(rows, acts, label):
            return _check_valid(
                mapper, X[rows], acts, feats, self.full.row_id[rows], f"{label} eps={eps}"
            )

        adv = adv_of(n, A, "mlp pgd")
        mlp_frame = self.emit(n, "mlp", "r2", "pgd", "eps", eps, variant, "full", adv, A=A)
        for m in TREES:
            self.emit(n, m, "r2", "transfer", "eps", eps, variant, "full", adv, A=A)
        for m in MODELS:
            t = self.targets[m]
            cand = self.ss[self.det[m][self.ss]]
            if len(cand):  # flows this target does not detect are never attacked
                init = _better_actions(_scorer(t), mapper, X[cand], A[cand], prev_search[m][cand])
                prev_search[m][cand] = search_actions(
                    _scorer(t),
                    mapper,
                    X[cand],
                    Budget(X[cand], feats, eps, self.bcfg),
                    self.cfg.queries,
                    self.seed + 1,
                    init,
                )
            As = prev_search[m][self.ss]
            adv_s = adv_of(self.ss, As, f"{m} search")
            self.emit(self.ss, m, "r2", "search", "eps", eps, variant, "search", adv_s, A=As)
        return A, mlp_frame


def _run_seed(cfg, paths, seed, targets, full, ss, tuning) -> pd.DataFrame:
    s = _Seed(cfg, paths, seed, targets, full, ss, tuning)

    for rung in RUNGS:
        prev = None
        prev_search = {m: s.X.copy() for m in TREES}
        for rho in sorted(cfg.rho):
            prev = s.feature_block(rung, rho, "rho", rho, prev)
            s.feature_search(rung, rho, prev, prev_search)

    hold_frames: dict[float, pd.DataFrame] = {}
    for variant in cfg.variants:
        if variant == "stretch" and seed not in cfg.stretch_seeds:
            continue
        mapper = FlowMapper(s.feats, variant)
        prevA = None
        prev_search = {m: np.tile(ZERO_ACTION, (len(s.X), 1)) for m in MODELS}
        for eps in sorted(cfg.eps):
            prevA, frame = s.r2_block(mapper, variant, eps, prevA, prev_search)
            if variant == "hold":
                hold_frames[eps] = frame

    # Bridge: R0/R1 at the radius R2's own MLP perturbations used (median L-inf over the flows
    # the MLP detects), so each eps has a like-for-like R0/R1 row.
    for rung in RUNGS:
        for eps in sorted(hold_frames):
            f = hold_frames[eps]
            used = f.linf[f.detected_fpr001]
            if used.empty:
                continue
            rho = float(used.median())
            s.feature_block(rung, rho, "rho_bridge", eps, None, rho_used=rho)

    return pd.concat(s.frames, ignore_index=True)[COLUMNS]


def _model_hash(run_dir: Path) -> str:
    """One hash over the names and contents of every file in a run's model directory."""
    h = hashlib.sha256()
    model_dir = run_dir / "model"
    for f in sorted(p for p in model_dir.rglob("*") if p.is_file()):
        h.update(f"{f.relative_to(model_dir).as_posix()}:{file_sha256(f)}\n".encode())
    return h.hexdigest()


def run_final(cfg: EvasionConfig, paths: Paths, overwrite: bool = False) -> Path:
    out = _out_dir(cfg, paths)
    tuning_path = out / "tuning.json"
    if not tuning_path.exists():
        raise FileNotFoundError(f"{tuning_path} not found: run the tuning stage first")
    tuning = json.loads(tuning_path.read_text(encoding="utf-8"))

    # The sample is defined once, against the seed-0 models, and reused for every seed.
    targets0 = _load_targets(paths, 0)
    full = eligible_sample(paths, "test", cfg.per_class, cfg.sample_seed, list(targets0.values()))
    search = subsample(full, cfg.search_per_class, cfg.sample_seed)
    ss = np.flatnonzero(np.isin(full.row_id, search.row_id))

    parts = out / "parts"
    hashes0 = _seed_hashes(targets0)
    cfg_fp = {k: v for k, v in asdict(cfg).items() if k != "seeds"}
    frames, hashes = [], {}
    for seed in cfg.seeds:
        part, fp_file = parts / f"seed{seed}.parquet", parts / f"seed{seed}.fp.json"
        targets = targets0 if seed == 0 else _load_targets(paths, seed)
        hashes[str(seed)] = hashes0 if seed == 0 else _seed_hashes(targets)
        # What this seed's rows depend on: settings, tuning, its own models, and the seed-0
        # models that define the sample. Adding a seed to ``seeds`` changes none of this.
        fp = _fingerprint(
            {"config": cfg_fp, "tuning": tuning, "models": hashes[str(seed)], "sample": hashes0}
        )
        if part.exists() and not overwrite:
            have = None
            if fp_file.exists():
                have = json.loads(fp_file.read_text(encoding="utf-8")).get("fingerprint")
            if have != fp:
                raise RuntimeError(
                    f"{part} was made with a different config, tuning or models; "
                    "rerun with --overwrite to redo all seeds"
                )
            print(f"[evade] seed {seed}: finished, skipping", flush=True)
        else:
            t0 = time.perf_counter()
            df = _run_seed(cfg, paths, seed, targets, full, ss, tuning)
            _write_parquet(part, df)
            _write_text(fp_file, json.dumps({"fingerprint": fp}))
            secs = time.perf_counter() - t0
            print(f"[evade] seed {seed}: {len(df)} rows ({secs:.0f}s)", flush=True)
        frames.append(pd.read_parquet(part))
    records = pd.concat(frames, ignore_index=True)
    dest = out / "records.parquet"

    seen = records[records["sample"] == "full"].drop_duplicates(["seed", "model", "row_id"])
    undetected: dict[str, dict[str, int]] = {}
    for (seed, model), g in seen.groupby(["seed", "model"]):
        undetected.setdefault(str(seed), {})[model] = int((~g.detected_fpr001).sum())
    status = _git("status", "--porcelain")
    meta = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "config": asdict(cfg),
        "tuning": tuning,
        "model_hashes": hashes,
        "sample_sizes": {
            "full": {c: int((full.cls == c).sum()) for c in sorted(set(full.cls))},
            "search": {c: int((search.cls == c).sum()) for c in sorted(set(search.cls))},
        },
        "undetected": undetected,
    }
    # Stage both files, then rename meta first and records last: a crash can leave meta without
    # records (a rerun fixes that) but never records without the meta that describes them.
    meta_tmp, rec_tmp = out / "meta.json.tmp", out / "records.parquet.tmp"
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    records.to_parquet(rec_tmp, index=False)
    _replace(meta_tmp, out / "meta.json")
    _replace(rec_tmp, dest)
    return dest
