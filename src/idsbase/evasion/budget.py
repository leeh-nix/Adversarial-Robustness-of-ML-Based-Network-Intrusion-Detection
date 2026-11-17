"""Per-flow budgets for the evasion attacker (spec 5.3).

The attacker's four add-only knobs (see ``actions.KNOBS``: p, d, k, q) may not cost more than
a fraction ``eps`` of the flow itself, and may never break two physical limits:

- bytes:   ``n_data*p + k*q <= eps * max(fwd_bytes, byte_floor*n_fwd)``
- time:    added duration ``<= eps * max(flow_duration, time_floor)``
- packets: ``k <= ceil(eps * n_fwd)``
- physical: a padded packet stays within ``max(fwd_packet_length_max, mss)`` and the new
  duration stays within the extractor's flow timeout.

The floors exist because PortScan-like flows carry no payload and last almost no time, so a
purely proportional budget would be zero for them.

Added time follows the action mapping exactly: delay ``d`` on each of the ``n_fwd - 1`` forward
gaps, then ``k`` extra packets each one gap ``g = fwd_iat_total/(n_fwd-1) + d`` after the previous
(``default_gap_us`` when the flow has a single forward packet and so no gap to copy).

``Budget`` offers three things on top of the limits:

- ``upper``: a box (each knob's largest value when used alone) for the optimiser;
- ``project``: pull any candidate back inside the budget (used on continuous knobs), cutting
  only the knobs that cost what is over: d and k for time, then p and q for bytes;
- ``round_feasible``: turn knobs into whole numbers without leaving the budget.

Everything is float64 and works on the raw (unscaled) features.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from idsbase.evasion.actions import NO_GAP_DEFAULT_US

_BISECT_STEPS = 30  # 2**-30 resolution on the scale factor; plenty for float64 knobs
_ROUND_RETRIES = 3


@dataclass(frozen=True)
class BudgetConfig:
    byte_floor_per_packet: int = 64
    time_floor_us: int = 1000
    mss: int = 1460
    max_duration_us: int = 119_999_999
    default_gap_us: int = int(NO_GAP_DEFAULT_US)


DEFAULT_BUDGET_CONFIG = BudgetConfig()


class Budget:
    """Budget limits for a batch of flows. ``eps = math.inf`` keeps only the physical limits."""

    def __init__(
        self,
        X: np.ndarray,
        features: list[str],
        eps: float,
        cfg: BudgetConfig = DEFAULT_BUDGET_CONFIG,
    ):
        if not eps > 0:
            raise ValueError("eps must be positive")
        self.eps = float(eps)
        self.cfg = cfg
        ix = {f: i for i, f in enumerate(features)}
        X = np.asarray(X, dtype=np.float64)

        def col(name: str) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(X[:, ix[name]]))

        self.nf = col("total_fwd_packet")
        self.na = col("fwd_act_data_pkts")
        fwd_bytes = col("total_length_of_fwd_packet")
        fmax = col("fwd_packet_length_max")
        dur = col("flow_duration")
        iat_total = col("fwd_iat_total")

        inf = torch.full_like(self.nf, math.inf)
        self.has_gap = self.nf > 1
        # Gap each extra packet follows when no delay is added (spec 5.4's g at d = 0).
        self.g0 = torch.where(
            self.has_gap,
            torch.clamp(iat_total / torch.clamp(self.nf - 1, min=1), min=0),
            torch.full_like(iat_total, cfg.default_gap_us),
        )

        # --- the five limits, each as a plain number per flow (inf = no limit)
        floor_bytes = torch.maximum(fwd_bytes, cfg.byte_floor_per_packet * self.nf)
        floor_time = torch.clamp(dur, min=cfg.time_floor_us)
        self.byte_lim = self.eps * floor_bytes if math.isfinite(eps) else inf
        self.time_lim = self.eps * floor_time if math.isfinite(eps) else inf
        self.pkt_lim = torch.ceil(self.eps * self.nf) if math.isfinite(eps) else inf
        # Physical: a flow already past a cap has no room (0), never negative room.
        self.size_lim = torch.clamp(cfg.mss - fmax, min=0)  # headroom for p
        self.dur_lim = torch.clamp(cfg.max_duration_us - dur, min=0)  # headroom for added time

        self._time_cap = torch.minimum(self.time_lim, self.dur_lim)
        self._upper = self._box()

    # -- box ----------------------------------------------------------------------------

    def _box(self) -> torch.Tensor:
        has_data = self.na > 0
        # p: padding does nothing without payload packets, so its bound is 0 there.
        p_byte = torch.where(has_data, self.byte_lim / torch.where(has_data, self.na, 1.0), 0.0)
        p_max = torch.where(
            has_data, torch.minimum(p_byte, self.size_lim), torch.zeros_like(p_byte)
        )
        # d: spread over the nf-1 forward gaps; no gap, no delay.
        gaps = torch.where(self.has_gap, self.nf - 1, torch.ones_like(self.nf))
        d_max = torch.where(self.has_gap, self._time_cap / gaps, torch.zeros_like(gaps))
        # k: packet count, time (k gaps of at least g0) and bytes (each packet is >= 1 byte).
        k_time = torch.where(
            self.g0 > 0, self._time_cap / torch.where(self.g0 > 0, self.g0, 1.0), math.inf
        )
        k_max = torch.minimum(torch.minimum(self.pkt_lim, k_time), self.byte_lim)
        # With a zero gap and no eps limit nothing bounds k; a flow cannot hold more packets
        # than one per default gap inside the duration cap.
        k_max = torch.where(
            torch.isinf(k_max),
            torch.full_like(k_max, self.cfg.max_duration_us / self.cfg.default_gap_us),
            k_max,
        )
        q_max = torch.full_like(k_max, float(self.cfg.mss))
        return torch.stack([p_max, d_max, k_max, q_max], dim=1)

    def upper(self) -> torch.Tensor:
        """(n, 4) per-knob upper bounds in KNOBS order; lower bounds are (0, 0, 0, 1)."""
        return self._upper.clone()

    # -- costs and violation ------------------------------------------------------------

    def overhead(self, a: torch.Tensor) -> dict[str, torch.Tensor]:
        p, d, k, q = a.unbind(dim=1)
        d = torch.where(self.has_gap, d, torch.zeros_like(d))  # nothing to delay with 1 packet
        g = self.g0 + d
        return {
            "add_bytes": self.na * p + k * q,
            "add_time_us": (self.nf - 1) * d + k * g,
            "add_packets": k,
        }

    @staticmethod
    def _excess(use: torch.Tensor, limit: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        """Relative excess (use - limit) / max(limit, scale); -inf where there is no limit."""
        finite = torch.isfinite(limit)
        lim = torch.where(finite, limit, torch.zeros_like(limit))
        rel = (use - lim) / torch.clamp(lim, min=scale)
        return torch.where(finite, rel, torch.full_like(rel, -math.inf))

    def violation(self, a: torch.Tensor) -> torch.Tensor:
        """(n,) largest relative excess over the limits; <= 0 means feasible."""
        p = a[:, 0]
        o = self.overhead(a)
        terms = [
            self._excess(o["add_bytes"], self.byte_lim),
            self._excess(o["add_time_us"], self.time_lim, float(self.cfg.time_floor_us)),
            self._excess(o["add_packets"], self.pkt_lim),
            self._excess(p, self.size_lim, float(self.cfg.mss)),
            self._excess(o["add_time_us"], self.dur_lim, float(self.cfg.time_floor_us)),
        ]
        return torch.stack(terms, dim=0).amax(dim=0)

    # -- projection and rounding --------------------------------------------------------

    def _clip(self, a: torch.Tensor) -> torch.Tensor:
        lo = torch.zeros_like(a)
        lo[:, 3] = 1.0
        return torch.maximum(torch.minimum(a, self._upper), lo)

    def _time_excess(self, a: torch.Tensor) -> torch.Tensor:
        """Largest relative excess over the two time limits (eps time budget, duration cap)."""
        t = self.overhead(a)["add_time_us"]
        floor = float(self.cfg.time_floor_us)
        return torch.maximum(
            self._excess(t, self.time_lim, floor), self._excess(t, self.dur_lim, floor)
        )

    def _byte_excess(self, a: torch.Tensor) -> torch.Tensor:
        return self._excess(self.overhead(a)["add_bytes"], self.byte_lim)

    @staticmethod
    def _bisect(a: torch.Tensor, scaled, excess) -> torch.Tensor:
        """Rows of ``a`` breaking ``excess`` replaced by ``scaled(a, s)`` with the largest s.

        ``scaled(a, 0)`` must satisfy the limit and the cost must grow with s, so bisection on
        [0, 1] finds the largest feasible s to 2**-30. Rows already inside are returned as is.
        """
        bad = excess(a) > 0
        if not bool(bad.any()):
            return a
        lo = torch.zeros(a.shape[0], dtype=a.dtype)
        hi = torch.ones(a.shape[0], dtype=a.dtype)
        for _ in range(_BISECT_STEPS):
            mid = (lo + hi) / 2
            ok = excess(scaled(a, mid)) <= 0
            lo = torch.where(ok, mid, lo)
            hi = torch.where(ok, hi, mid)
        # ``lo`` is feasible by construction (it only moves to a scale that passed).
        return torch.where(bad.unsqueeze(1), scaled(a, lo), a)

    @staticmethod
    def _scale_time_knobs(a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """Scale d and k by s; p and q untouched. Added time is (nf-1)*d + k*(g0+d)."""
        out = a.clone()
        out[:, 1:3] = a[:, 1:3] * s.unsqueeze(1)
        return out

    @staticmethod
    def _scale_byte_knobs(a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """Scale p by s and shrink q toward 1; d and k untouched (bytes are na*p + k*q)."""
        out = a.clone()
        out[:, 0] = a[:, 0] * s
        out[:, 3] = 1.0 + (a[:, 3] - 1.0) * s
        return out

    def _shrink(self, a: torch.Tensor) -> torch.Tensor:
        """Make every row feasible, cutting each knob only for the limit it actually breaks.

        One common factor on all knobs (the earlier rule) let a time overrun caused by delay and
        extra packets also throw away padding, whose only limit is bytes. So, on a row inside
        the box (packets and padded size are box bounds already):

        1. if a time limit is broken, shrink d and k together until both time limits hold;
        2. then, if the byte limit is broken, shrink p and (q toward 1) together;
        3. if bytes still do not fit with p = 0 and q = 1 (k alone is over the byte limit,
           which the box already rules out, so this is a safety net), shrink k.

        Steps 2 and 3 only lower costs, so they cannot break the time limits fixed in step 1.
        """
        a = self._bisect(a, self._scale_time_knobs, self._time_excess)
        a = self._bisect(a, self._scale_byte_knobs, self._byte_excess)

        def scale_k(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            out = x.clone()
            out[:, 2] = x[:, 2] * s
            return out

        return self._bisect(a, scale_k, self._byte_excess)

    @torch.no_grad()
    def project(self, a: torch.Tensor) -> torch.Tensor:
        """Clip to the box, then shrink, limit by limit, any row that still breaks one."""
        return self._shrink(self._clip(a.detach().to(torch.float64)))

    @torch.no_grad()
    def round_feasible(self, a: torch.Tensor) -> torch.Tensor:
        """Whole-number knobs that are inside the budget (rounds down, never up)."""
        mss = float(self.cfg.mss)

        def floor(x: torch.Tensor) -> torch.Tensor:
            y = torch.floor(x)
            y[:, 3] = torch.clamp(y[:, 3], 1.0, mss)
            return y

        out = floor(self.project(a))
        for _ in range(_ROUND_RETRIES):
            if not bool((self.violation(out) > 0).any()):
                return out
            out = floor(self._shrink(out))
        # Rounding down cannot add cost, so the loop exits above; this is a safety net.
        zero = torch.zeros_like(out)
        zero[:, 3] = 1.0
        return torch.where((self.violation(out) > 0).unsqueeze(1), zero, out)
