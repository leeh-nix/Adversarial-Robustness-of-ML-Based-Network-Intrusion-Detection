"""Turn attacker actions into a new, internally consistent CICFlowMeter feature vector.

The attacker controls only its own (forward) packets and can only add to them. Four knobs
(spec 5.2), in this order in every action array (``KNOBS``):

- ``p``: payload bytes added to every forward packet that already carries payload;
- ``d``: microseconds added to every gap between consecutive forward packets;
- ``k``: extra forward data packets appended after the last forward packet;
- ``q``: payload size in bytes of each extra packet.

``FlowMapper`` takes the 76 raw features of a flow plus the knobs and returns the 76 features
the extractor would report for the edited flow (spec 5.4). It is written once, in PyTorch and
in float64, so the white-box attack can take gradients with respect to the knobs (they are
treated as continuous numbers during optimisation); ``apply_np`` is a thin NumPy wrapper.

How it works. From the input row we read a small "state" (packet counts, byte totals, the
forward length and gap statistics as sums and sums of squared deviations, the duration) and
push it through padding, then delay, then extra packets. Every recomputed feature is then a
function ``f`` of that state. To make zero actions return the input *bitwise*, the output is
``x + f(state(a)) - f(state(0))`` rather than ``f(state(a))``: at ``a = 0`` the two ``f`` terms
are the same computation, so the difference is exactly 0. Features whose identity needs a
positive denominator (rates need ``duration > 0``; ``flow_iat_mean`` needs two packets;
``fwd_iat_mean`` needs two forward packets) fall back to the direct value ``f(state(a))`` when
the input row had no such denominator but the edited flow does (for example one forward packet
plus extra packets), and keep the input value if neither has one.

Fixed features (responder side, flags the attacker does not touch) are passed through as they
are. Approximated features (timing, bulk, subflow, active/idle: not derivable from summaries)
are held in the ``hold`` variant and partly stretched in the ``stretch`` variant, followed by
the ordering clamp on ``flow_iat_max`` (see ``FlowMapper``).

Known limits of the mapping (they are reported, not hidden):

- Actions are uniform: the same ``p`` on every data packet and the same ``d`` on every gap.
- Extra packets: ``flow_duration += k*g`` is exact only when the flow's last packet is a
  forward packet. If the responder sent the last packet, the extra packets land among the
  responder's packets and the true duration grows by less. One-forward-packet flows (no gap
  exists) use ``g = 1000`` us.
- Responder side effects are ignored: no ACKs come back for extra packets; bulk, subflow and
  active/idle features are not updated; the flow IAT min/std and backward IATs are held.
- Padding follows the spec's model that forward packets without payload have length 0, so a
  row with ``fwd_act_data_pkts = 0`` is not padded at all.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch

KNOBS = ("p", "d", "k", "q")

# Gap (us) given to extra packets when the flow has a single forward packet, so no forward gap
# exists to copy. Matches the budget constants in the implementer rules.
NO_GAP_DEFAULT_US = 1000.0

# --- Feature classes (spec 5.4). Every one of the 76 features is in exactly one of the three.

RECOMPUTED = (
    "total_fwd_packet",
    "total_length_of_fwd_packet",
    "fwd_act_data_pkts",
    "fwd_packet_length_max",
    "fwd_packet_length_mean",
    "fwd_packet_length_min",
    "fwd_packet_length_std",
    "fwd_segment_size_avg",
    "packet_length_max",
    "packet_length_mean",
    "packet_length_min",
    "packet_length_std",
    "packet_length_variance",
    "average_packet_size",
    "flow_duration",
    "flow_bytes_s",
    "flow_packets_s",
    "fwd_packets_s",
    "bwd_packets_s",
    "flow_iat_mean",
    "fwd_iat_total",
    "fwd_iat_mean",
    "fwd_iat_max",
    "fwd_iat_min",
    "fwd_iat_std",
    "down_up_ratio",
    "fwd_header_length",
    "ack_flag_count",
    "psh_flag_count",
    "fwd_psh_flags",
)

FIXED = (
    "bwd_packet_length_max",
    "bwd_packet_length_mean",
    "bwd_packet_length_min",
    "bwd_packet_length_std",
    "bwd_segment_size_avg",
    "total_bwd_packets",
    "total_length_of_bwd_packet",
    "bwd_header_length",
    "fwd_init_win_bytes",
    "bwd_init_win_bytes",
    "fwd_seg_size_min",
    "syn_flag_count",
    "fin_flag_count",
    "rst_flag_count",
    "urg_flag_count",
    "cwr_flag_count",
    "ece_flag_count",
    "fwd_urg_flags",
    "bwd_urg_flags",
    "bwd_psh_flags",
)

APPROXIMATED = (
    "flow_iat_max",
    "flow_iat_min",
    "flow_iat_std",
    "bwd_iat_total",
    "bwd_iat_mean",
    "bwd_iat_max",
    "bwd_iat_min",
    "bwd_iat_std",
    "active_max",
    "active_mean",
    "active_min",
    "active_std",
    "idle_max",
    "idle_mean",
    "idle_min",
    "idle_std",
    "fwd_bytes_bulk_avg",
    "fwd_packet_bulk_avg",
    "fwd_bulk_rate_avg",
    "bwd_bytes_bulk_avg",
    "bwd_packet_bulk_avg",
    "bwd_bulk_rate_avg",
    "subflow_fwd_packets",
    "subflow_fwd_bytes",
    "subflow_bwd_packets",
    "subflow_bwd_bytes",
)

# Recomputed features that adding packets, bytes or time can never lower (spec 6, rung R1).
UP_ONLY = (
    "total_fwd_packet",
    "total_length_of_fwd_packet",
    "fwd_act_data_pkts",
    "fwd_packet_length_max",
    "packet_length_max",
    "flow_duration",
    "fwd_iat_total",
    "fwd_iat_max",
    "fwd_header_length",
    "ack_flag_count",
    "psh_flag_count",
    "fwd_psh_flags",
)


# --- Guarded arithmetic. torch.where evaluates both branches, and a NaN or inf in the branch
# that is not chosen still poisons the gradient, so the unsafe input is replaced first.


def _div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """num / den where den > 0, else 0."""
    ok = den > 0
    return torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(num))


def _sqrt(v: torch.Tensor) -> torch.Tensor:
    """sqrt(v) where v > 0, else 0 (tiny negative variances come from rounding)."""
    ok = v > 0
    return torch.where(ok, torch.sqrt(torch.where(ok, v, torch.ones_like(v))), torch.zeros_like(v))


class FlowMapper:
    """Map (raw features, actions) to the raw features of the edited flow.

    ``features`` is the column order of ``x``; columns are looked up by name, so any order
    works as long as all 76 names are present. ``variant`` picks the rule for approximated
    features: ``hold`` keeps them, ``stretch`` also lengthens ``flow_iat_max``, ``bwd_iat_max``
    and ``bwd_iat_total`` (with ``bwd_iat_mean``) by the added delay.

    Ordering clamp (both variants): ``flow_iat_max`` is raised to at least the new
    ``flow_iat_mean`` and to at least the new ``fwd_iat_max``. Real flows often have
    ``fwd_iat_max > flow_iat_max`` (a forward gap spans several packets of the reply), so the
    second part is applied in a form that never makes the existing excess larger: on rows
    where ``fwd_iat_max <= flow_iat_max`` in the input it is exactly the spec's clamp; on the
    other rows ``flow_iat_max`` grows by as much as ``fwd_iat_max`` did. Both are no-ops at
    zero actions.
    """

    def __init__(self, features: list[str], variant: Literal["hold", "stretch"] = "hold"):
        if variant not in ("hold", "stretch"):
            raise ValueError(f"unknown variant {variant!r}")
        self.features = list(features)
        self.variant = variant
        self._ix = {f: i for i, f in enumerate(self.features)}
        missing = set(RECOMPUTED + FIXED + APPROXIMATED) - set(self._ix)
        if missing:
            raise KeyError(f"features missing from the mapper's column list: {sorted(missing)}")

    def _col(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return x[:, self._ix[name]]

    def _state(self, x: torch.Tensor, a: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward-direction summaries after padding, then delay, then extra packets."""
        c = lambda name: self._col(x, name)
        p, d, k, q = a.unbind(dim=1)
        nf, na, bf = c("total_fwd_packet"), c("fwd_act_data_pkts"), c("total_length_of_fwd_packet")
        fwd_std = c("fwd_packet_length_std")

        # Forward lengths are kept as (count, total, M2) where M2 = sum of squared deviations
        # from the mean = (n-1)*std^2. This is the same information as the sum of squares
        # SS = (n-1)*std^2 + n*mean^2, but updating M2 directly avoids subtracting two large,
        # nearly equal numbers when the spread is small.
        m2 = torch.clamp(nf - 1, min=0) * fwd_std**2
        has_data = na > 0
        all_data = na == nf  # every forward packet carries payload

        # Padding: the na data packets grow by p; packets without payload stay at length 0.
        # Shifting na of the nf values by p changes M2 by
        #   2p * (sum of those na deviations) + p^2 * na * (1 - na/nf);
        # the na data packets hold all of bf, so their deviations sum to bf - na*bf/nf.
        # (Algebraically the same as the spec's SS + 2p*bf + na*p^2 followed by SS - n*mean^2.)
        frac = _div(na, nf)
        m2 = m2 + 2 * p * bf * (1 - frac) + p**2 * na * (1 - frac)
        bf = bf + na * p
        fmax = torch.where(has_data, c("fwd_packet_length_max") + p, c("fwd_packet_length_max"))
        fmin = torch.where(all_data, c("fwd_packet_length_min") + p, c("fwd_packet_length_min"))

        # Delay: each of the nf-1 forward gaps grows by d, so the gap spread is unchanged.
        gaps = nf - 1
        has_gap = gaps > 0
        d = torch.where(has_gap, d, torch.zeros_like(d))  # one forward packet: nothing to delay
        it_total = c("fwd_iat_total") + gaps * d
        it_max = c("fwd_iat_max") + d
        it_min = c("fwd_iat_min") + d
        it_m2 = torch.clamp(gaps - 1, min=0) * c("fwd_iat_std") ** 2
        duration = c("flow_duration") + gaps * d
        # g: the gap each extra packet follows, i.e. the mean forward gap after the delay.
        g = torch.where(has_gap, _div(it_total, gaps), torch.full_like(gaps, NO_GAP_DEFAULT_US))

        # Extra packets: k packets of q bytes, one gap g apart, after the last forward packet.
        has_k = k > 0
        mean_before = _div(bf, nf)
        # Merging the nf existing lengths with k copies of q (Chan et al. pairwise update).
        m2 = m2 + _div(nf * k, nf + k) * (mean_before - q) ** 2
        bf = bf + k * q
        fmax = torch.where(has_k, torch.maximum(fmax, q), fmax)
        # Spec: min = min(min, q) when na = nf, else unchanged. Under the spec's model a flow
        # with na < nf has a zero-length packet, so its min is 0 and min(0, q) = 0: taking the
        # minimum on every row is the same rule there. It also stays right on the ~0.5% of real
        # rows where na < nf but every forward packet has bytes (min > 0), where keeping the
        # old min could leave it above the new mean once small extra packets are added.
        fmin = torch.where(has_k, torch.minimum(fmin, q), fmin)
        # The k new gaps all equal g, the current mean gap, so they add nothing to the gap M2.
        it_total = it_total + k * g
        it_max = torch.where(has_k, torch.where(has_gap, torch.maximum(it_max, g), g), it_max)
        it_min = torch.where(has_k, torch.where(has_gap, torch.minimum(it_min, g), g), it_min)
        duration = duration + k * g

        return {
            "nf": nf + k,
            "na": na + k,
            "bf": bf,
            "m2": m2,
            "fmax": fmax,
            "fmin": fmin,
            "gaps": gaps + k,
            "it_total": it_total,
            "it_max": it_max,
            "it_min": it_min,
            "it_m2": it_m2,
            "duration": duration,
            "hdr": c("fwd_header_length") + k * c("fwd_seg_size_min"),
            "ack": c("ack_flag_count") + k,
            "psh": c("psh_flag_count") + k,
            "fpsh": c("fwd_psh_flags") + k,
            "d": d,  # the delay actually applied, for the stretch variant
        }

    def _recompute(
        self, x: torch.Tensor, s: dict[str, torch.Tensor]
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor | None]]:
        """Each recomputed feature as (value, defined) where ``defined`` marks rows whose
        identity has a positive denominator (None: always defined)."""
        c = lambda name: self._col(x, name)
        nb, bb = c("total_bwd_packets"), c("total_length_of_bwd_packet")
        bstd, bmax, bmin = (c(f"bwd_packet_length_{s_}") for s_ in ("std", "max", "min"))
        nf, bf, dur = s["nf"], s["bf"], s["duration"]
        has_bwd = nb > 0

        fmean = _div(bf, nf)
        fstd = _sqrt(_div(s["m2"], nf - 1))
        n_all = nf + nb
        mu = _div(bf + bb, n_all)
        # Sample variance of all packets from the two directions: within-direction spread plus
        # the spread of the two direction means around the overall mean.
        bmean = _div(bb, nb)
        pooled = (
            s["m2"]
            + torch.clamp(nb - 1, min=0) * bstd**2
            + nf * (fmean - mu) ** 2
            + nb * (bmean - mu) ** 2
        )
        var = _div(pooled, n_all - 1)

        def rate(count: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return _div(count, dur) * 1e6, dur > 0

        return {
            "total_fwd_packet": (nf, None),
            "total_length_of_fwd_packet": (bf, None),
            "fwd_act_data_pkts": (s["na"], None),
            "fwd_packet_length_max": (s["fmax"], None),
            "fwd_packet_length_mean": (fmean, None),
            "fwd_packet_length_min": (s["fmin"], None),
            "fwd_packet_length_std": (fstd, None),
            "fwd_segment_size_avg": (fmean, None),
            "packet_length_max": (
                torch.where(has_bwd, torch.maximum(s["fmax"], bmax), s["fmax"]),
                None,
            ),
            "packet_length_mean": (mu, None),
            "packet_length_min": (
                torch.where(has_bwd, torch.minimum(s["fmin"], bmin), s["fmin"]),
                None,
            ),
            "packet_length_std": (_sqrt(var), None),
            "packet_length_variance": (var, None),
            "average_packet_size": (mu, None),
            "flow_duration": (dur, None),
            "flow_bytes_s": rate(bf + bb),
            "flow_packets_s": rate(n_all),
            "fwd_packets_s": rate(nf),
            "bwd_packets_s": rate(nb),
            "flow_iat_mean": (_div(dur, n_all - 1), n_all - 1 > 0),
            "fwd_iat_total": (s["it_total"], None),
            "fwd_iat_mean": (_div(s["it_total"], s["gaps"]), s["gaps"] > 0),
            "fwd_iat_max": (s["it_max"], None),
            "fwd_iat_min": (s["it_min"], None),
            "fwd_iat_std": (_sqrt(_div(s["it_m2"], s["gaps"] - 1)), None),
            "down_up_ratio": (_div(nb, nf), None),
            "fwd_header_length": (s["hdr"], None),
            "ack_flag_count": (s["ack"], None),
            "psh_flag_count": (s["psh"], None),
            "fwd_psh_flags": (s["fpsh"], None),
        }

    def apply(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """x: (n, 76) float64 raw features; a: (n, 4) float64 knobs in KNOBS order."""
        if x.dtype != torch.float64 or a.dtype != torch.float64:
            raise TypeError("FlowMapper works in float64; convert x and a first")
        if a.ndim != 2 or a.shape[1] != len(KNOBS) or a.shape[0] != x.shape[0]:
            raise ValueError(f"actions must have shape ({x.shape[0]}, {len(KNOBS)})")
        s_a = self._state(x, a)
        f_a = self._recompute(x, s_a)
        f_0 = self._recompute(x, self._state(x, torch.zeros_like(a)))

        cols = [x[:, j] for j in range(x.shape[1])]
        new: dict[str, torch.Tensor] = {}
        for name, (val_a, ok_a) in f_a.items():
            orig = self._col(x, name)
            delta = orig + (val_a - f_0[name][0])
            if ok_a is None:
                new[name] = delta
            else:
                # Input row had a denominator: delta form. It had none but the edited flow has
                # one: use the value directly. Neither: nothing to recompute, keep the input.
                direct = torch.where(ok_a, val_a, orig)
                new[name] = torch.where(f_0[name][1], delta, direct)

        c = lambda name: self._col(x, name)
        d, nb, nf0 = s_a["d"], c("total_bwd_packets"), c("total_fwd_packet")
        flow_iat_max = c("flow_iat_max")
        if self.variant == "stretch":
            flow_iat_max = flow_iat_max + d
            many_bwd = nb > 1  # backward gaps exist only with two or more backward packets
            bwd_add = torch.where(many_bwd, (nf0 - 1) * d, torch.zeros_like(d))
            new["bwd_iat_total"] = c("bwd_iat_total") + bwd_add
            new["bwd_iat_mean"] = c("bwd_iat_mean") + _div(bwd_add, nb - 1)
            new["bwd_iat_max"] = c("bwd_iat_max") + torch.where(many_bwd, d, torch.zeros_like(d))

        # Ordering clamp. ``fwd_reach`` is the new fwd_iat_max on rows that already satisfied
        # fwd_iat_max <= flow_iat_max; elsewhere it is flow_iat_max plus the growth of
        # fwd_iat_max, so the pre-existing excess is kept but never made larger. At zero
        # actions both forms are <= the input flow_iat_max, so the max returns it unchanged.
        x_fwd_max, x_flow_max = c("fwd_iat_max"), c("flow_iat_max")
        fwd_reach = torch.where(
            x_fwd_max <= x_flow_max,
            new["fwd_iat_max"],
            x_flow_max + (new["fwd_iat_max"] - x_fwd_max),
        )
        new["flow_iat_max"] = torch.maximum(
            torch.maximum(flow_iat_max, fwd_reach), new["flow_iat_mean"]
        )

        for name, val in new.items():
            cols[self._ix[name]] = val
        return torch.stack(cols, dim=1)

    def apply_np(self, X: np.ndarray, A: np.ndarray) -> np.ndarray:
        """NumPy wrapper around ``apply`` (no gradients)."""
        x = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float64))
        a = torch.from_numpy(np.ascontiguousarray(A, dtype=np.float64))
        with torch.no_grad():
            return self.apply(x, a).numpy()


# --- Consistency rules (spec 5.4): equalities the extractor obeys, plus the ordering rules.

# Counts, sizes and durations the mapping produces; they can never be negative.
# fwd_header_length is left out on purpose: a few real rows already have a negative value and
# the mapping only ever adds k*fwd_seg_size_min to it.
_NONNEGATIVE = (
    *tuple(
        f
        for f in RECOMPUTED
        if f
        not in (
            "fwd_header_length",
            "flow_bytes_s",
            "flow_packets_s",
            "fwd_packets_s",
            "bwd_packets_s",
            "down_up_ratio",
        )
    ),
    "flow_iat_max",
    "flow_iat_min",
)


def flow_violations(
    X: np.ndarray, features: list[str], rtol: float = 1e-3, atol: float = 1e-6
) -> dict[str, np.ndarray]:
    """One boolean array per rule, True on rows that break it.

    Equalities pass when ``|value - expected| <= atol + rtol*|expected|``; inequalities
    ``u <= v`` pass when ``u - v <= atol + rtol*|v|``. Rules whose identity needs a positive
    denominator are only checked on rows that have one.
    """
    X = np.asarray(X, dtype=np.float64)
    ix = {f: i for i, f in enumerate(features)}

    def c(name: str) -> np.ndarray:
        return X[:, ix[name]]

    def neq(value, expected, where=None):
        bad = np.abs(value - expected) > atol + rtol * np.abs(expected)
        return bad if where is None else bad & where

    def gt(u, v):
        return u - v > atol + rtol * np.abs(v)

    with np.errstate(divide="ignore", invalid="ignore"):
        nf, nb = c("total_fwd_packet"), c("total_bwd_packets")
        bf, bb = c("total_length_of_fwd_packet"), c("total_length_of_bwd_packet")
        dur = c("flow_duration")
        has_bwd, has_dur = nb > 0, dur > 0
        fmean, bmean = bf / nf, np.where(has_bwd, bb / np.where(has_bwd, nb, 1), 0.0)
        mu = (bf + bb) / (nf + nb)
        pooled = (
            np.maximum(nf - 1, 0) * c("fwd_packet_length_std") ** 2
            + np.maximum(nb - 1, 0) * c("bwd_packet_length_std") ** 2
            + nf * (c("fwd_packet_length_mean") - mu) ** 2
            + nb * (np.where(has_bwd, c("bwd_packet_length_mean"), mu) - mu) ** 2
        )
        n1 = nf + nb - 1
        pooled_std = np.sqrt(np.where(n1 > 0, pooled / np.where(n1 > 0, n1, 1), 0.0))
        rules = {
            # equalities
            "fwd_packet_length_mean": neq(c("fwd_packet_length_mean"), fmean),
            "bwd_packet_length_mean": neq(c("bwd_packet_length_mean"), bmean, has_bwd),
            "fwd_segment_size_avg": neq(c("fwd_segment_size_avg"), c("fwd_packet_length_mean")),
            "bwd_segment_size_avg": neq(c("bwd_segment_size_avg"), c("bwd_packet_length_mean")),
            "packet_length_mean": neq(c("packet_length_mean"), mu),
            "average_packet_size": neq(c("average_packet_size"), mu),
            "packet_length_variance": neq(c("packet_length_variance"), c("packet_length_std") ** 2),
            "packet_length_std": neq(c("packet_length_std"), pooled_std),
            "packet_length_max": neq(
                c("packet_length_max"),
                np.maximum(
                    c("fwd_packet_length_max"),
                    np.where(has_bwd, c("bwd_packet_length_max"), -np.inf),
                ),
            ),
            "packet_length_min": neq(
                c("packet_length_min"),
                np.minimum(c("fwd_packet_length_min"), c("bwd_packet_length_min")),
                has_bwd,
            ),
            "flow_bytes_s": neq(c("flow_bytes_s"), (bf + bb) / dur * 1e6, has_dur),
            "flow_packets_s": neq(c("flow_packets_s"), (nf + nb) / dur * 1e6, has_dur),
            "fwd_packets_s": neq(c("fwd_packets_s"), nf / dur * 1e6, has_dur),
            "bwd_packets_s": neq(c("bwd_packets_s"), nb / dur * 1e6, has_dur),
            "flow_iat_mean": neq(c("flow_iat_mean"), dur / n1, n1 > 0),
            "fwd_iat_mean": neq(c("fwd_iat_mean"), c("fwd_iat_total") / (nf - 1), nf > 1),
            "down_up_ratio": neq(c("down_up_ratio"), nb / nf),
        }
    # orderings: min <= mean <= max within each group
    for group, (lo, mid, hi) in {
        "fwd_length": ("fwd_packet_length_min", "fwd_packet_length_mean", "fwd_packet_length_max"),
        "packet_length": ("packet_length_min", "packet_length_mean", "packet_length_max"),
        "fwd_iat": ("fwd_iat_min", "fwd_iat_mean", "fwd_iat_max"),
        "flow_iat": ("flow_iat_min", "flow_iat_mean", "flow_iat_max"),
    }.items():
        rules[f"{group}_min_le_mean"] = gt(c(lo), c(mid))
        rules[f"{group}_mean_le_max"] = gt(c(mid), c(hi))
    rules["fwd_iat_max_le_flow_iat_max"] = gt(c("fwd_iat_max"), c("flow_iat_max"))
    rules["flow_iat_max_le_flow_duration"] = gt(c("flow_iat_max"), dur)
    rules["fwd_iat_total_le_flow_duration"] = gt(c("fwd_iat_total"), dur)
    rules["nonnegative"] = (X[:, [ix[f] for f in _NONNEGATIVE]] < 0).any(axis=1)
    return rules
