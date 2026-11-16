"""Feature-space attacks: rung R0 (any feature may change) and R1 (mask-only).

These are the two "textbook" baselines. They edit the 76 raw features directly, with no
consistency between features, so the result can be a flow no real sender could produce. That is
the point: they show how much easier evasion looks when the attacker is not held to the physics
of a flow (compare with the action-space rung R2).

Both attacks work in the MLP's input space ``z`` (signed log1p, then standardise). The radius
``rho`` is an L-infinity ball around the original point ``z0``, measured in standardised units.
R1 additionally freezes every feature outside ``RECOMPUTED`` and only lets the ``UP_ONLY``
features rise (``z >= z0``; the transform is monotone per feature, so "not below the original
in raw units" is the same as "not below in z").

Results come back as raw features: invert the transform, clip to the training box, and copy
the frozen features straight from the input so they are bitwise unchanged. Whether an attack
worked is always judged on these final raw rows, never on the internal z.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from idsbase.evasion.actions import RECOMPUTED, UP_ONLY
from idsbase.models.mlp import PREDICT_BATCH, MLPModel
from idsbase.models.preprocess import LogStandardiser

# Random search builds at most this many candidate rows at once (memory guard).
SEARCH_BATCH_ROWS = 200_000


@dataclass(frozen=True)
class PGDConfig:
    steps: int = 100
    restarts: int = 5
    step_frac: float = 0.1  # step size = step_frac * radius, in z units


def feature_rung(features: list[str], rung: Literal["r0", "r1"]) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks ``(free, up_only)``. R0: all free. R1: only RECOMPUTED free."""
    if rung == "r0":
        return np.ones(len(features), dtype=bool), np.zeros(len(features), dtype=bool)
    if rung == "r1":
        free = np.array([f in RECOMPUTED for f in features], dtype=bool)
        up = np.array([f in UP_ONLY for f in features], dtype=bool)
        return free, up & free
    raise ValueError(f"unknown rung {rung!r}")


def _to_z(transformer: LogStandardiser, X: np.ndarray) -> np.ndarray:
    """Same maths as ``LogStandardiser.transform`` but kept in float64.

    ``transform`` rounds to float32, which would make the ball around z0 slightly wrong.
    """
    X = np.asarray(X, dtype=np.float64)
    logged = np.sign(X) * np.log1p(np.abs(X))
    return (logged - transformer.mean_) / transformer.std_


def _to_raw(transformer, Z, X, free, up_only, box) -> np.ndarray:
    """Invert, clip to the box, and copy non-free features from ``X`` exactly."""
    with np.errstate(over="ignore", invalid="ignore"):  # extreme z can overflow expm1
        raw = transformer.inverse_transform(Z)
    raw = np.clip(raw, box[0], box[1])
    # The log/exp round trip can land a hair below x even when z == z0; up-only means never
    # below the original, so enforce it in raw units too.
    raw = np.where(up_only[None, :], np.maximum(raw, X), raw)
    return np.where(free[None, :], raw, X)


def _bounds(z0, rho, free, up_only):
    """Per-coordinate allowed interval of z: frozen = z0, up-only = [z0, z0+rho]."""
    lo = np.where(up_only, z0, z0 - rho)
    hi = z0 + rho
    lo = np.where(free, lo, z0)
    hi = np.where(free, hi, z0)
    return lo, hi


def _logits(mlp: MLPModel, X: np.ndarray) -> np.ndarray:
    """Network logit of raw rows, computed exactly as ``predict_scores`` feeds the network.

    The logit is monotone in the score but does not saturate, so ties are rare.
    """
    mlp.network.eval()
    Xt = torch.from_numpy(mlp.transformer.transform(X))
    out = []
    with torch.no_grad():
        for i in range(0, len(Xt), PREDICT_BATCH):
            out.append(mlp.network(Xt[i : i + PREDICT_BATCH]).squeeze(1).double())
    return torch.cat(out).numpy() if out else np.zeros(0)


def _pick_lowest(candidates: list[np.ndarray], score_fn) -> np.ndarray:
    """Per row, the candidate with the lowest score; ties keep the earlier candidate."""
    best = candidates[0].copy()
    best_s = score_fn(best)
    for cand in candidates[1:]:
        s = score_fn(cand)
        better = s < best_s
        best[better] = cand[better]
        best_s = np.where(better, s, best_s)
    return best


def pgd_features(
    mlp: MLPModel,
    X: np.ndarray,
    rho: float,
    free: np.ndarray,
    up_only: np.ndarray,
    box: tuple[np.ndarray, np.ndarray],
    cfg: PGDConfig,
    seed: int,
    init: np.ndarray | None = None,
) -> np.ndarray:
    """Sign-gradient PGD on the MLP logit inside the allowed L-inf ball; returns raw rows."""
    X = np.asarray(X, dtype=np.float64)
    if len(X) == 0:
        return X.copy()
    net = mlp.network
    net.eval()
    for p in net.parameters():  # we only want gradients w.r.t. the input
        p.requires_grad_(False)

    z0 = _to_z(mlp.transformer, X)
    lo, hi = _bounds(z0, rho, free, up_only)
    rng = np.random.default_rng(seed)  # independent of torch's / numpy's global state
    step = cfg.step_frac * rho

    def logit_and_grad(z: np.ndarray):
        t = torch.from_numpy(z.astype(np.float32)).requires_grad_(True)
        logit = net(t).squeeze(1)
        (g,) = torch.autograd.grad(logit.sum(), t)
        return logit.detach().double().numpy(), g.double().numpy()

    # Start points: the earlier (smaller-radius) result, the original point, then random ones.
    starts = []
    if init is not None:
        starts.append(np.clip(_to_z(mlp.transformer, init), lo, hi))
    starts.append(z0.copy())
    for _ in range(max(cfg.restarts - 1, 0)):
        starts.append(lo + (hi - lo) * rng.random(z0.shape))

    # Candidates are compared as final raw rows (after inverse + clip), because clipping can
    # change the score. `init` and the untouched input are candidates too, so the result is
    # never worse than either.
    candidates = []
    if init is not None:
        candidates.append(np.where(free[None, :], np.asarray(init, dtype=np.float64), X))
    candidates.append(X.copy())
    for z in starts:
        best_z, best_l = z.copy(), np.full(len(X), np.inf)
        for _ in range(cfg.steps + 1):
            logit, grad = logit_and_grad(z)
            better = logit < best_l
            best_l = np.where(better, logit, best_l)
            best_z[better] = z[better]
            z = np.clip(z - step * np.sign(grad), lo, hi)  # also resets frozen coords to z0
        candidates.append(_to_raw(mlp.transformer, best_z, X, free, up_only, box))

    return _pick_lowest(candidates, lambda R: _logits(mlp, R))


def random_search_features(
    score: Callable[[np.ndarray], np.ndarray],
    transformer: LogStandardiser,
    X: np.ndarray,
    rho: float,
    free: np.ndarray,
    up_only: np.ndarray,
    box: tuple[np.ndarray, np.ndarray],
    queries: int,
    seed: int,
    init: np.ndarray | None = None,
) -> np.ndarray:
    """Score-only attack: ``queries`` corner-biased random points per row, keep the best."""
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    if n == 0:
        return X.copy()
    z0 = _to_z(transformer, X)
    rng = np.random.default_rng(seed)

    best = X.copy()
    best_s = np.asarray(score(X), dtype=np.float64)
    if init is not None:
        init_raw = np.where(free[None, :], np.asarray(init, dtype=np.float64), X)
        s = np.asarray(score(init_raw), dtype=np.float64)
        better = s <= best_s  # on a tie prefer the supplied result
        best[better] = init_raw[better]
        best_s = np.where(better, s, best_s)

    # Each free coordinate moves by -rho, 0 or +rho; up-only ones by 0 or +rho.
    batch = max(1, SEARCH_BATCH_ROWS // n)
    rows = np.arange(n)
    done = 0
    while done < queries:
        b = min(batch, queries - done)
        sign = rng.integers(-1, 2, size=(n, b, d)).astype(np.float64)
        sign = np.where(up_only[None, None, :], np.abs(sign), sign)
        z = z0[:, None, :] + rho * sign
        raw = _to_raw(transformer, z.reshape(n * b, d), np.repeat(X, b, axis=0), free, up_only, box)
        s = np.asarray(score(raw), dtype=np.float64).reshape(n, b)
        j = s.argmin(axis=1)
        cand_s = s[rows, j]
        better = cand_s < best_s
        best[better] = raw.reshape(n, b, d)[rows, j][better]
        best_s = np.where(better, cand_s, best_s)
        done += b
    return best
