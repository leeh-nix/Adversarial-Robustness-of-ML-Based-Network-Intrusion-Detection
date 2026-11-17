"""Evasion attacks: feature space (rungs R0, R1) and action space (rung R2).

R0 (any feature may change) and R1 (mask-only) are the two "textbook" baselines. They edit the
76 raw features directly, with no consistency between features, so the result can be a flow no
real sender could produce. That is the point: they show how much easier evasion looks when the
attacker is not held to the physics of a flow.

R2 (bottom of this file) is the project's own rung: the attacker picks the four add-only knobs
(p, d, k, q) inside its budget and ``FlowMapper`` turns them into a consistent feature row.

R0 and R1 work in the MLP's input space ``z`` (signed log1p, then standardise). The radius
``rho`` is an L-infinity ball around the original point ``z0``, measured in standardised units.
R1 additionally freezes every feature outside ``RECOMPUTED`` and only lets the ``UP_ONLY``
features rise (``z >= z0``; the transform is monotone per feature, so "not below the original
in raw units" is the same as "not below in z").

Results come back as raw features: invert the transform, clip to the training box, and copy
the frozen features straight from the input so they are bitwise unchanged. Whether an attack
worked is always judged on these final raw rows, never on the internal z.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from idsbase.evasion.actions import KNOBS, RECOMPUTED, UP_ONLY, FlowMapper
from idsbase.evasion.budget import Budget
from idsbase.models.mlp import PREDICT_BATCH, MLPModel
from idsbase.models.preprocess import LogStandardiser

# The searches build at most this many candidate rows at once (memory guard). Random search
# holds about eight (rows x 76) float64 temporaries at a time, so 32k rows peak near 160 MB.
SEARCH_BATCH_ROWS = 32_768


@dataclass(frozen=True)
class PGDConfig:
    steps: int = 100
    restarts: int = 5
    # Step size as a fraction of the allowed range: of the radius rho (z units) in R0/R1, of
    # each knob's range (u units, see pgd_actions) in R2.
    step_frac: float = 0.1


def _step_size(cfg: PGDConfig, t: int) -> float:
    """Step (as a fraction of the allowed range) for PGD step ``t``.

    A fixed step can only land on a grid of ``step_frac`` around the start, so it cannot settle
    into minima narrower than that. Halving it at 1/2 and again at 3/4 of the steps lets the
    first half explore and the last quarter refine at a quarter of the original size.
    """
    if t >= cfg.steps * 3 // 4:
        return cfg.step_frac / 4
    if t >= cfg.steps // 2:
        return cfg.step_frac / 2
    return cfg.step_frac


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


@contextmanager
def _eval_mode(net: torch.nn.Module) -> Iterator[torch.nn.Module]:
    """Run ``net`` in eval mode (dropout off) and put its previous mode back afterwards.

    The attacks only need gradients with respect to their own inputs. ``torch.autograd.grad``
    returns exactly those and never writes ``.grad`` on the weights, so the caller's parameters
    (and their ``requires_grad`` flags) are left alone.
    """
    was_training = net.training
    net.eval()
    try:
        yield net
    finally:
        net.train(was_training)


def _logits(mlp: MLPModel, X: np.ndarray) -> np.ndarray:
    """Network logit of raw rows, computed exactly as ``predict_scores`` feeds the network.

    The logit is monotone in the score but does not saturate, so ties are rare.
    """
    Xt = torch.from_numpy(mlp.transformer.transform(X))
    out = []
    with _eval_mode(mlp.network) as net, torch.no_grad():
        for i in range(0, len(Xt), PREDICT_BATCH):
            out.append(net(Xt[i : i + PREDICT_BATCH]).squeeze(1).double())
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
    with _eval_mode(mlp.network) as net:
        return _pgd_features(mlp, net, X, rho, free, up_only, box, cfg, seed, init)


def _pgd_features(mlp, net, X, rho, free, up_only, box, cfg, seed, init) -> np.ndarray:
    z0 = _to_z(mlp.transformer, X)
    lo, hi = _bounds(z0, rho, free, up_only)
    rng = np.random.default_rng(seed)  # independent of torch's / numpy's global state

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
        for t in range(cfg.steps + 1):
            logit, grad = logit_and_grad(z)
            better = logit < best_l
            best_l = np.where(better, logit, best_l)
            best_z[better] = z[better]
            step = _step_size(cfg, t) * rho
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


# --- Rung R2: action space ------------------------------------------------------------------
#
# Both R2 attacks search over whole-number knobs (p, d, k, q) inside a per-flow ``Budget`` and
# judge every candidate the same way: round it to feasible whole numbers, map it to a raw row
# with ``FlowMapper.apply_np`` and score that row. Zero actions map to the input row exactly, so
# the zero action is always a candidate and the result is never worse than doing nothing.

# Lower end of each knob in KNOBS order: p, d, k >= 0 and q >= 1. With k = 0 the value of q has
# no effect, so this row is also "no action".
_A_LOWER = np.array([0.0, 0.0, 0.0, 1.0])
# Coordinate refinement tries four moves (halve, double, +step, -step) on each knob.
_MOVES_PER_KNOB = 4


def _zero_actions(n: int) -> np.ndarray:
    return np.tile(_A_LOWER, (n, 1))


def _integer_box(budget: Budget) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi), each (n, 4): the whole-number range of each knob when used alone.

    Final actions are whole numbers, so a knob whose bound is below 1 (for example room for 0.3
    of an extra packet) can only ever be 0. Flooring the bound gives such a knob zero range, so
    the optimiser does not chase fractional values that rounding would throw away. Knobs that
    cannot act on a flow (padding without payload packets, delay with one forward packet) already
    have bound 0 and therefore zero range too.
    """
    hi = np.floor(budget.upper().numpy())
    lo = np.broadcast_to(_A_LOWER, hi.shape).copy()
    return lo, np.maximum(hi, lo)


def _round(budget: Budget, A: np.ndarray) -> np.ndarray:
    """Whole, feasible knobs (``round_feasible`` rounds down); q reported as 1 where k = 0."""
    a = torch.from_numpy(np.ascontiguousarray(A, dtype=np.float64))
    out = budget.round_feasible(a).numpy().copy()
    out[out[:, 2] == 0, 3] = 1.0  # no extra packets: q changes nothing, report the lower bound
    return out


def _map_and_score(score, mapper: FlowMapper, X: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Scores of the edited rows ``mapper.apply_np(X, A)``, in chunks (memory guard)."""
    out = np.empty(len(X))
    for i in range(0, len(X), SEARCH_BATCH_ROWS):
        sl = slice(i, i + SEARCH_BATCH_ROWS)
        out[sl] = np.asarray(score(mapper.apply_np(X[sl], A[sl])), dtype=np.float64)
    return out


def _score_candidates(score, mapper: FlowMapper, X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Scores (b, n) of candidate actions ``C`` (b, n, 4), using few, large score calls.

    Candidates for all flows are stacked so a model is called on big arrays (trees are much
    faster that way), but never on more than ``SEARCH_BATCH_ROWS`` rows at once.
    """
    b, n, _ = C.shape
    per_call = max(1, SEARCH_BATCH_ROWS // n)
    out = np.empty((b, n))
    for j in range(0, b, per_call):
        c = C[j : j + per_call]
        Xr = np.tile(X, (len(c), 1)) if len(c) > 1 else X
        scored = _map_and_score(score, mapper, Xr, c.reshape(-1, 4))
        out[j : j + len(c)] = scored.reshape(len(c), n)
    return out


def _take_better(best_A, best_s, C, S, ties: bool = False) -> np.ndarray:
    """In place: per row, replace the incumbent by the lowest-scoring candidate of ``C`` if it
    is strictly lower (or equal, with ``ties``). Returns the rows that changed."""
    rows = np.arange(C.shape[1])
    j = S.argmin(axis=0)  # first of equal minima, so earlier candidates win ties
    s = S[j, rows]
    better = s <= best_s if ties else s < best_s
    best_A[better] = C[j, rows][better]
    best_s[better] = s[better]
    return better


def _random_actions(rng: np.random.Generator, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Whole-number knobs: each at its lower end with probability 1/2, else log-uniform.

    Log-uniform because the useful size of a knob spans orders of magnitude (a 1 us delay and a
    1 s delay are both plausible). Sampling on [1, hi + 1) and flooring gives every whole value
    up to ``hi`` a chance, including ``hi`` itself; a knob with ``hi = 0`` stays 0.

    The on/off coin is only flipped for knobs that can act: p, d, k with nonzero range (q only
    matters when k is on). A draw with all of them off is the zero action, which is already
    known, so such rows are redrawn until some knob is on. Rows with no usable knob at all can
    only give the zero action.
    """
    shape = hi.shape
    a = np.clip(np.floor(np.exp(rng.random(shape) * np.log(hi + 1.0))), lo, hi)
    live = hi[:, :3] > lo[:, :3]
    on = (rng.random((shape[0], 3)) < 0.5) & live
    redraw = ~on.any(axis=1) & live.any(axis=1)
    while redraw.any():
        on[redraw] = (rng.random((int(redraw.sum()), 3)) < 0.5) & live[redraw]
        redraw = ~on.any(axis=1) & live.any(axis=1)
    q_on = (rng.random(shape[0]) < 0.5) & on[:, 2]  # q is free only when extra packets exist
    on = np.concatenate([on, q_on[:, None]], axis=1)
    return np.where(on, a, lo)


def _random_draw(rng, lo, hi, budget: Budget) -> np.ndarray:
    """A random feasible whole-number candidate for the search.

    The extra-packet size is capped so the bytes left after padding fit ``k`` packets. Without
    the cap a large ``q`` breaks the byte limit and the projection has to shrink padding and
    ``q`` to make room, so the drawn padding would be lost; capping ``q`` keeps the draw as
    drawn wherever it can.
    """
    a = _random_actions(rng, lo, hi)
    left = budget.byte_lim.numpy() - budget.na.numpy() * a[:, 0]
    q_cap = np.floor(left / np.maximum(a[:, 2], 1.0))
    a[:, 3] = np.where(a[:, 2] >= 1, np.clip(a[:, 3], 1.0, np.maximum(q_cap, 1.0)), a[:, 3])
    return _round(budget, a)


def _random_start(rng, lo, hi, budget: Budget, packets_only: bool) -> np.ndarray:
    """A random feasible whole-number start for PGD.

    One-forward-packet flows have no gap to copy, so a fractional ``k`` in (0, 1) makes the
    mapped duration tiny and the rate features huge: finite, but not a real flow, and its
    gradient is misleading. Random starts therefore begin at a whole ``k >= 1`` wherever the
    flow has room for one packet. ``packets_only`` starts use extra packets alone (p = d = 0),
    with ``q`` capped so the bytes fit, which keeps that whole ``k`` feasible as drawn.
    """
    a = _random_actions(rng, lo, hi)
    room = hi[:, 2] >= 1
    a[:, 2] = np.where(room, np.maximum(a[:, 2], 1.0), a[:, 2])
    if packets_only:
        a[:, :2] = 0.0
        byte_lim = budget.byte_lim.numpy()
        q_cap = np.floor(byte_lim / np.maximum(a[:, 2], 1.0))
        a[:, 3] = np.where(room, np.clip(a[:, 3], 1.0, np.maximum(q_cap, 1.0)), a[:, 3])
    return _round(budget, a)


def _move(A, step, lo, hi, move: int) -> np.ndarray:
    """One coordinate move on knob ``move // 4``: halve, double, +step or -step."""
    j, kind = divmod(move, _MOVES_PER_KNOB)
    v, s = A[:, j], step[:, j]
    if kind == 0:
        new = np.floor(v / 2)
    elif kind == 1:  # double; a knob at its lower end jumps by one step instead
        new = np.where(v > lo[:, j], 2 * v, lo[:, j] + s)
    elif kind == 2:
        new = v + s
    else:
        new = v - s
    out = A.copy()
    out[:, j] = np.clip(new, lo[:, j], hi[:, j])
    return out


def pgd_actions(
    mlp: MLPModel,
    mapper: FlowMapper,
    X: np.ndarray,
    budget: Budget,
    cfg: PGDConfig,
    seed: int,
    init: np.ndarray | None = None,
) -> np.ndarray:
    """White-box R2 attack on the MLP: projected sign-gradient descent on the four knobs.

    The knobs have wildly different scales (bytes, microseconds, packets), so the optimiser
    works on ``u`` in [0, 1]^4 with ``a = lo + u * (hi - lo)``: a step of ``step_frac`` moves
    every knob by the same share of its own range (halved at 1/2 and again at 3/4 of the steps,
    see ``_step_size``). Each iterate is projected into the budget,
    and the loss is the MLP logit of the mapped row (transform done in torch, float64, cast to
    float32 for the network like ``predict_scores``).

    Starts: ``init`` (if given), the zero action, then ``restarts - 1`` random whole-number
    starts. Judging: at every step the iterate is rounded to feasible whole numbers (rounded
    down, rounded to nearest, and with each of k, d and p zeroed in turn before projecting and
    rounding down) and the *rounded* actions are mapped and scored; the
    lowest logit over all of them, the zero action and ``init`` wins. This keeps the gradient's
    view of fractional knobs (notably fractional ``k`` on one-packet flows) from ever deciding
    the result. Returns (n, 4) whole-number feasible actions; rows with no improvement get the
    zero action (0, 0, 0, 1).
    """
    X = np.asarray(X, dtype=np.float64)
    if len(X) == 0:
        return np.zeros((0, len(KNOBS)))
    with _eval_mode(mlp.network) as net:
        return _pgd_actions(mlp, net, mapper, X, budget, cfg, seed, init)


def _pgd_actions(mlp, net, mapper, X, budget, cfg, seed, init) -> np.ndarray:
    n = len(X)
    lo, hi = _integer_box(budget)
    rng = np.random.default_rng(seed)

    def logit_rows(R: np.ndarray) -> np.ndarray:
        return _logits(mlp, R)

    best_A = _zero_actions(n)
    best_s = _logits(mlp, X)  # the zero action maps to X exactly

    def judge(C: np.ndarray) -> None:
        _take_better(best_A, best_s, C, _score_candidates(logit_rows, mapper, X, C))

    starts = []
    if init is not None:
        a_init = _round(budget, init)  # feasible already; rounded again defensively
        judge(a_init[None])
        starts.append(a_init)
    starts.append(_zero_actions(n))
    for r in range(max(cfg.restarts - 1, 0)):
        starts.append(_random_start(rng, lo, hi, budget, packets_only=r % 2 == 0))

    x_t = torch.from_numpy(X)
    lo_t, span_t = torch.from_numpy(lo), torch.from_numpy(hi - lo)
    has_range = span_t > 0
    mean = torch.from_numpy(np.asarray(mlp.transformer.mean_, dtype=np.float64))
    std = torch.from_numpy(np.asarray(mlp.transformer.std_, dtype=np.float64))

    def to_u(a: torch.Tensor) -> torch.Tensor:
        # Knobs with zero range sit at u = 0 (no division by a zero span).
        safe = torch.where(has_range, span_t, torch.ones_like(span_t))
        return torch.where(has_range, (a - lo_t) / safe, torch.zeros_like(a))

    def grad_of_logit(a: torch.Tensor) -> torch.Tensor:
        a = a.clone().requires_grad_(True)
        raw = mapper.apply(x_t, a)
        # Same maths as LogStandardiser.transform (and _to_z), but in torch so it differentiates.
        z = (torch.sign(raw) * torch.log1p(torch.abs(raw)) - mean) / std
        logit = net(z.float()).squeeze(1)
        (g,) = torch.autograd.grad(logit.sum(), a)
        return g.double()

    def direction(a: torch.Tensor) -> torch.Tensor:
        """Sign of the gradient with respect to u (a = lo + u * span, span >= 0).

        Sign steps only need the sign, so an infinite gradient (it happens as k -> 0 on
        one-packet flows, where the rates blow up) still gives a usable direction and is kept.
        A NaN has no direction and counts as 0, as does a knob with zero range.
        """
        # nan_to_num turns NaN into 0 and +-inf into the largest float of the same sign.
        s = torch.sign(torch.nan_to_num(grad_of_logit(a), nan=0.0))
        return torch.where(has_range, s, torch.zeros_like(s))

    def judged(raw: torch.Tensor, a_np: np.ndarray) -> np.ndarray:
        """Whole-number candidates for one iterate: the projected iterate ``a_np`` rounded down
        and rounded to nearest, then the unprojected iterate ``raw`` with k (and q), d and p
        zeroed in turn, each projected and rounded down.

        Sign steps push iterates into corners where every knob is large, and there the knobs
        compete for the same limits (k and d for time, p and k*q for bytes). Dropping one knob
        before projecting gives the others the whole of that limit, so a good one- or two-knob
        answer near a corner is scored too. Zeroing after projecting would not: the others
        would keep only the share they had left beside the dropped knob.
        """
        cands = [_round(budget, a_np), _round(budget, np.round(a_np))]
        for j in (2, 1, 0):  # k, d, p
            z = raw.clone()
            z[:, j] = 0.0
            if j == 2:
                z[:, 3] = 1.0  # q means nothing without extra packets
            cands.append(_round(budget, budget.project(z).numpy()))
        return np.stack(cands)

    for a0 in starts:
        u = to_u(torch.from_numpy(a0))
        for t in range(cfg.steps + 1):
            raw = lo_t + u * span_t
            a = budget.project(raw)
            a_np = a.numpy()
            judge(judged(raw, a_np))
            if t == cfg.steps:
                break
            u = torch.clamp(to_u(a) - _step_size(cfg, t) * direction(a), 0.0, 1.0)
    return best_A


def search_actions(
    score: Callable[[np.ndarray], np.ndarray],
    mapper: FlowMapper,
    X: np.ndarray,
    budget: Budget,
    queries: int,
    seed: int,
    init: np.ndarray | None = None,
) -> np.ndarray:
    """Score-only R2 attack for any model: ``queries`` scored candidates per flow, at most.

    Every scored row is one query, including the zero action (the flow as it is) and ``init``,
    which come first. Phase 1 (60 % of the queries) samples random whole-number actions (each
    usable knob off with probability 1/2, else log-uniform up to its bound; never all off),
    projected and rounded, stacked into large score calls. Phase 2 (the rest) refines the
    incumbent one knob at a time (halve, double, +step, -step), projected and rounded; a sweep
    that brings no improvement halves the step, as in a pattern search, and moves that would
    re-score a known point are replaced by random candidates. All flows are scored together
    each round, so a model sees big arrays. Returns
    (n, 4) whole-number feasible actions, never worse than the zero action or ``init``.
    """
    if queries < 1:
        raise ValueError("queries must be at least 1 (the unmodified flow is one query)")
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if n == 0:
        return np.zeros((0, len(KNOBS)))
    lo, hi = _integer_box(budget)
    rng = np.random.default_rng(seed)

    zero = _zero_actions(n)
    best_A = zero.copy()
    best_s = _score_candidates(score, mapper, X, zero[None])[0]
    used = 1
    if init is not None and used < queries:
        C = _round(budget, np.asarray(init, dtype=np.float64))[None]
        _take_better(best_A, best_s, C, _score_candidates(score, mapper, X, C), ties=True)
        used += 1

    # Phase 1: independent random candidates. They do not depend on each other, so as many as
    # the memory guard allows are stacked into one score call.
    n_random = round(0.6 * queries)
    per_call = max(1, SEARCH_BATCH_ROWS // n)
    while used < n_random:
        b = min(per_call, n_random - used)
        C = np.stack([_random_draw(rng, lo, hi, budget) for _ in range(b)])
        _take_better(best_A, best_s, C, _score_candidates(score, mapper, X, C))
        used += b

    # Phase 2: coordinate pattern search. Each step size starts at a quarter of the knob range
    # and is halved for a row whenever a full sweep of its moves finds nothing better. Queries
    # are never spent on a known point: a move that rounds back to the incumbent (a knob with
    # zero range, q while k = 0, a knob already at its bound) or to the zero action (scored
    # first) is replaced by a random candidate,
    # and so is every move of a row that has converged (a full sweep at step 1 with no gain,
    # after which sweeps would only repeat candidates already scored).
    n_moves = _MOVES_PER_KNOB * len(KNOBS)
    step0 = np.maximum(np.ceil((hi - lo) / 4), 1.0)
    step = step0.copy()
    move = 0
    improved = np.zeros(n, dtype=bool)  # any improvement in the current sweep
    converged = np.zeros(n, dtype=bool)
    while used < queries:
        cand = _round(budget, _move(best_A, step, lo, hi, move % n_moves))
        known = (cand == best_A).all(axis=1) | (cand == zero).all(axis=1) | converged
        if known.any():
            cand[known] = _random_draw(rng, lo, hi, budget)[known]
        S = _score_candidates(score, mapper, X, cand[None])
        changed = _take_better(best_A, best_s, cand[None], S)
        # A converged row that a random candidate improves restarts the refinement there.
        jumped = changed & converged
        step[jumped] = step0[jumped]
        converged &= ~jumped
        improved |= changed & ~jumped
        used += 1
        move += 1
        if move % n_moves == 0:  # full sweep done: shrink the step on rows that did not improve
            stuck = ~improved & ~converged
            converged |= stuck & (step == 1).all(axis=1)
            step = np.where(stuck[:, None], np.maximum(np.floor(step / 2), 1.0), step)
            improved[:] = False
    return best_A
