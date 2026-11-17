"""A tiny packet-level flow simulator: the ground truth the action mapping is tested against.

The mapping in ``idsbase.evasion.actions`` works on per-flow summaries only. To check it we
need flows where we know every packet, so we can apply an attacker edit packet by packet,
re-extract the features from scratch, and compare. This module does exactly that:

- ``simulate`` builds one flow (packet times, directions, payload lengths, flags);
- ``edit`` applies the knobs (padding, delay, extra packets) to the packets themselves;
- ``extract`` is a reference extractor for the 30 recomputed features plus the inputs the
  mapping reads (backward stats, header sizes, flow IAT max/min). Every other feature is 0.

Extractor conventions (they follow CICFlowMeter): standard deviations are sample std
(ddof = 1) and are 0 when there are fewer than two values; statistics of an empty set are 0;
rates are 0 when the duration is 0; times are integer microseconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HEADER = 32  # bytes of TCP/IP header per forward packet; also the extractor's fwd_seg_size_min
NO_GAP_DEFAULT = 1000  # us; gap used for extra packets when a flow has one forward packet


@dataclass(frozen=True)
class Packets:
    t: np.ndarray  # int64 arrival times in microseconds, non-decreasing, t[0] = 0
    fwd: np.ndarray  # bool: True for attacker -> victim packets
    length: np.ndarray  # int64 payload bytes (0 for pure control packets)
    ack: np.ndarray  # bool ACK flag
    psh: np.ndarray  # bool PSH flag


def simulate(
    rng: np.random.Generator,
    n_fwd: int,
    n_bwd: int,
    data_share: float,
    last_is_fwd: bool = True,
) -> Packets:
    """One random flow. The first packet is forward; the last one is forward if asked."""
    if n_fwd < 1:
        raise ValueError("a flow needs at least one forward packet")
    if last_is_fwd and n_fwd == 1 and n_bwd > 0:
        raise ValueError("one forward packet cannot be both first and last with backward packets")
    n = n_fwd + n_bwd
    # Directions: first is forward; the remaining packets are shuffled, with the last
    # pinned to forward when requested.
    middle_fwd = n_fwd - 1 - (1 if last_is_fwd and n > 1 else 0)
    middle = np.array([True] * middle_fwd + [False] * n_bwd)
    rng.shuffle(middle)
    tail = [True] if last_is_fwd and n > 1 else []
    fwd = np.concatenate([[True], middle, tail]).astype(bool)

    # Gaps between consecutive packets, with some zero gaps (same-microsecond packets happen).
    gaps = rng.integers(0, 200_000, size=n - 1)
    gaps[rng.random(n - 1) < 0.1] = 0
    t = np.concatenate([[0], np.cumsum(gaps)]).astype(np.int64)

    length = np.zeros(n, dtype=np.int64)
    fwd_idx = np.flatnonzero(fwd)
    n_data = round(data_share * n_fwd)
    data_idx = rng.choice(fwd_idx, size=n_data, replace=False)
    length[data_idx] = rng.integers(1, 1461, size=n_data)
    bwd_idx = np.flatnonzero(~fwd)
    length[bwd_idx] = rng.integers(0, 1461, size=bwd_idx.size)

    ack = rng.random(n) < 0.8
    psh = rng.random(n) < 0.4
    return Packets(t=t, fwd=fwd, length=length, ack=ack, psh=psh)


def edit(packets: Packets, p: int, d: int, k: int, q: int) -> Packets:
    """Apply the attacker knobs to the packets, in the order padding -> delay -> extra packets.

    Delay: the attacker waits ``d`` extra microseconds before each forward packet after the
    first. The responder reacts to the attacker, so every packet from the i-th forward packet
    (0-based) up to the next forward packet moves by ``i*d``; the responder's packets keep their
    offset from the attacker packet they follow. Each forward gap therefore grows by exactly
    ``d`` and the flow lasts ``(n_fwd - 1)*d`` longer.
    """
    fwd = packets.fwd
    length = packets.length.copy()
    # Padding: only forward packets that already carry payload grow.
    length[fwd & (length > 0)] += p

    # Delay: forward packets seen so far, minus the first one, is how many delays have built up.
    shifts = (np.cumsum(fwd) - 1) * d
    t = packets.t + shifts

    ack, psh = packets.ack, packets.psh
    if k > 0:
        # Extra packets go after the last forward packet, one mean forward gap apart.
        ft = t[fwd]
        gap = (ft[-1] - ft[0]) / (ft.size - 1) if ft.size > 1 else NO_GAP_DEFAULT
        start = ft[-1]
        extra_t = start + gap * np.arange(1, k + 1)
        # Times stay float here so the mean gap is reproduced without rounding error.
        t = np.concatenate([t.astype(np.float64), extra_t])
        fwd = np.concatenate([fwd, np.ones(k, dtype=bool)])
        length = np.concatenate([length, np.full(k, q, dtype=np.int64)])
        ack = np.concatenate([ack, np.ones(k, dtype=bool)])
        psh = np.concatenate([psh, np.ones(k, dtype=bool)])
        order = np.argsort(t, kind="stable")
        t, fwd, length, ack, psh = t[order], fwd[order], length[order], ack[order], psh[order]
    return Packets(t=t, fwd=fwd, length=length, ack=ack, psh=psh)


def _stats(v: np.ndarray) -> tuple[float, float, float, float, float]:
    """(total, mean, max, min, sample std) with the extractor's empty / single-value rules."""
    if v.size == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    std = float(np.std(v, ddof=1)) if v.size > 1 else 0.0
    return float(v.sum()), float(v.mean()), float(v.max()), float(v.min()), std


def _flow_features(pk: Packets) -> dict[str, float]:
    t = pk.t.astype(np.float64)
    fwd = pk.fwd
    lf, lb, la = pk.length[fwd], pk.length[~fwd], pk.length
    nf, nb = float(lf.size), float(lb.size)
    bf, fmean, fmax, fmin, fstd = _stats(lf.astype(np.float64))
    bb, bmean, bmax, bmin, bstd = _stats(lb.astype(np.float64))
    _, amean, amax, amin, astd = _stats(la.astype(np.float64))
    dur = float(t[-1] - t[0])
    fiat = np.diff(t[fwd])
    fiat_total, fiat_mean, fiat_max, fiat_min, fiat_std = _stats(fiat)
    _, flow_iat_mean, flow_iat_max, flow_iat_min, _ = _stats(np.diff(t))

    def rate(count: float) -> float:
        return count / dur * 1e6 if dur > 0 else 0.0

    return {
        "total_fwd_packet": nf,
        "total_bwd_packets": nb,
        "total_length_of_fwd_packet": bf,
        "total_length_of_bwd_packet": bb,
        "fwd_act_data_pkts": float((lf > 0).sum()),
        "fwd_packet_length_max": fmax,
        "fwd_packet_length_mean": fmean,
        "fwd_packet_length_min": fmin,
        "fwd_packet_length_std": fstd,
        "fwd_segment_size_avg": fmean,
        "bwd_packet_length_max": bmax,
        "bwd_packet_length_mean": bmean,
        "bwd_packet_length_min": bmin,
        "bwd_packet_length_std": bstd,
        "bwd_segment_size_avg": bmean,
        "packet_length_max": amax,
        "packet_length_mean": amean,
        "packet_length_min": amin,
        "packet_length_std": astd,
        "packet_length_variance": astd**2,
        "average_packet_size": amean,
        "flow_duration": dur,
        "flow_bytes_s": rate(bf + bb),
        "flow_packets_s": rate(nf + nb),
        "fwd_packets_s": rate(nf),
        "bwd_packets_s": rate(nb),
        "flow_iat_mean": flow_iat_mean,
        "flow_iat_max": flow_iat_max,
        "flow_iat_min": flow_iat_min,
        "fwd_iat_total": fiat_total,
        "fwd_iat_mean": fiat_mean,
        "fwd_iat_max": fiat_max,
        "fwd_iat_min": fiat_min,
        "fwd_iat_std": fiat_std,
        "down_up_ratio": nb / nf,
        "fwd_header_length": HEADER * nf,
        "fwd_seg_size_min": float(HEADER),
        "ack_flag_count": float(pk.ack.sum()),
        "psh_flag_count": float(pk.psh.sum()),
        "fwd_psh_flags": float((pk.psh & fwd).sum()),
    }


def extract(packets: Packets | list[Packets], features: list[str]) -> np.ndarray:
    """Feature matrix (n_flows, len(features)) in ``features`` order; unknown features are 0."""
    flows = [packets] if isinstance(packets, Packets) else packets
    out = np.zeros((len(flows), len(features)))
    for i, pk in enumerate(flows):
        row = _flow_features(pk)
        out[i] = [row.get(f, 0.0) for f in features]
    return out
