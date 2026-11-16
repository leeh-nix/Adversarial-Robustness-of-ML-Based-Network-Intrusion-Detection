import math

import numpy as np
import pytest
import torch

from idsbase.evasion.actions import APPROXIMATED, FIXED, RECOMPUTED, FlowMapper
from idsbase.evasion.budget import Budget

NAMES = [
    "total_fwd_packet",
    "fwd_act_data_pkts",
    "total_length_of_fwd_packet",
    "fwd_packet_length_max",
    "flow_duration",
    "fwd_iat_total",
]


def rows(*specs):
    """Each spec: (nf, na, bytes, fmax, duration, iat_mean); stored as fwd_iat_total."""
    a = np.array(specs, dtype=np.float64)
    a[:, 5] *= np.maximum(a[:, 0] - 1, 0)
    return a


def budget(X, eps):
    return Budget(X, NAMES, eps)


# nf=8, na=1, bf=353, dur=162984 (the brief's hand-computed row), plus awkward real-data shapes
HAND = rows((8, 1, 353, 300, 162984, 20000))
EDGE = rows(
    (8, 1, 353, 300, 162984, 20000),
    (1, 0, 0, 0, 0, 0),  # PortScan-like: one packet, no payload
    (3, 0, 0, 0, 10, 5),  # no payload, near-zero duration
    (5, 5, 5000, 24820, 3_000_000, 1000),  # oversized packet already
    (4, 2, 800, 600, 119_999_999, 4000),  # at the duration cap
    (6, 6, 900, 150, 130_000_000, 0),  # past the cap, zero gap
    (2, 2, 40, 20, 500, 100),
)


def random_actions(rng, n, scale=1.0):
    a = rng.random((n, 4)) * np.array([2000, 3e7, 400, 3000]) * scale
    a[:, 3] = np.maximum(a[:, 3], 1.0)
    return torch.from_numpy(a)


def test_bounds_match_spec_formulas():
    # eps=0.5: bytes limit 0.5*max(353, 512) = 256; time limit 0.5*162984 = 81492; packets 4.
    u = budget(HAND, 0.5).upper()[0]
    assert u[0].item() == pytest.approx(256.0)  # p: 256 bytes / 1 data packet (< 1160 headroom)
    assert u[1].item() == pytest.approx(81492 / 7)  # d: spread over nf-1 = 7 gaps
    assert u[2].item() == pytest.approx(4.0)  # k: min(ceil(0.5*8)=4, 81492/20000=4.07)
    assert u[3].item() == 1460.0
    b = budget(HAND, 0.5)
    # exactly at the box corner for p alone is feasible; just beyond is not
    assert b.violation(torch.tensor([[256.0, 0, 0, 1]], dtype=torch.float64)).item() <= 0
    assert b.violation(torch.tensor([[257.0, 0, 0, 1]], dtype=torch.float64)).item() > 0
    assert b.violation(torch.tensor([[0.0, 81492 / 7, 0, 1]], dtype=torch.float64)).item() <= 1e-12
    assert b.violation(torch.tensor([[0.0, 0, 5, 1]], dtype=torch.float64)).item() > 0


def test_overhead_matches_action_mapping():
    # The time formula must agree with FlowMapper: duration grows by (nf-1)*d + k*g.
    feats = sorted(RECOMPUTED + FIXED + APPROXIMATED)
    ix = {f: i for i, f in enumerate(feats)}
    x = np.zeros((2, len(feats)))
    for r, (nf, na, bf, dur, iat) in enumerate([(8, 8, 800, 162984, 20000), (1, 1, 100, 0, 0)]):
        x[r, ix["total_fwd_packet"]] = nf
        x[r, ix["fwd_act_data_pkts"]] = na
        x[r, ix["total_length_of_fwd_packet"]] = bf
        x[r, ix["flow_duration"]] = dur
        x[r, ix["fwd_iat_mean"]] = iat
        x[r, ix["fwd_iat_total"]] = iat * (nf - 1)
        x[r, ix["fwd_packet_length_max"]] = bf / nf
        x[r, ix["fwd_packet_length_min"]] = bf / nf
        x[r, ix["fwd_packet_length_mean"]] = bf / nf
        x[r, ix["fwd_seg_size_min"]] = 32
    a = np.array([[3.0, 500.0, 4.0, 100.0], [3.0, 500.0, 4.0, 100.0]])
    new = FlowMapper(feats).apply_np(x, a)
    b = Budget(x, feats, math.inf)
    add_t = b.overhead(torch.from_numpy(a))["add_time_us"].numpy()
    got = new[:, ix["flow_duration"]] - x[:, ix["flow_duration"]]
    np.testing.assert_allclose(add_t, got)


def test_project_is_idempotent_and_feasible():
    rng = np.random.default_rng(0)
    for eps in (0.1, 0.5, 2.0, math.inf):
        b = budget(EDGE, eps)
        a = random_actions(rng, len(EDGE))
        pa = b.project(a)
        assert (b.violation(pa) <= 1e-9).all()
        assert torch.equal(b.project(pa), pa)
        assert (pa >= torch.tensor([0, 0, 0, 1.0], dtype=torch.float64)).all()
        assert (pa <= b.upper()).all()


def test_project_leaves_feasible_points_alone():
    b = budget(EDGE, 0.5)
    a = torch.tensor([[1.0, 100.0, 1.0, 50.0]] * len(EDGE), dtype=torch.float64)
    a = b.project(a)  # now feasible
    assert torch.equal(b.project(a), a)
    zero = torch.zeros(len(EDGE), 4, dtype=torch.float64)
    zero[:, 3] = 1.0
    assert torch.equal(b.project(zero), zero)


def test_round_feasible_is_integer_and_feasible():
    rng = np.random.default_rng(1)
    for eps in (0.1, 0.5, 2.0, math.inf):
        b = budget(EDGE, eps)
        for scale in (0.01, 1.0):
            a = random_actions(rng, len(EDGE), scale)
            r = b.round_feasible(a)
            assert torch.equal(r, torch.round(r))
            assert (b.violation(r) <= 0).all()
            assert (r[:, 3] >= 1).all() and (r[:, 3] <= 1460).all()
        # a candidate sitting exactly on the continuous boundary stays feasible once floored
        edge = b.project(b.upper())
        assert (b.violation(b.round_feasible(edge)) <= 0).all()


def _t(*a):
    return torch.tensor([list(a)], dtype=torch.float64)


def test_time_only_violation_leaves_padding_unchanged():
    # HAND at eps 0.5: bytes 100*1 + 4*1 = 104 <= 256 fine; time 7*d + 4*(20000+d) far too big.
    b = budget(HAND, 0.5)
    a = _t(100.0, 11000.0, 4.0, 1.0)
    pa = b.project(a)
    assert pa[0, 0].item() == 100.0 and pa[0, 3].item() == 1.0  # p and q untouched
    assert pa[0, 1].item() < 11000.0 and pa[0, 2].item() < 4.0  # only d and k shrink
    # d and k shrink by one common factor
    assert pa[0, 1].item() / 11000.0 == pytest.approx(pa[0, 2].item() / 4.0)
    assert b.violation(pa).item() <= 0
    # and the time limit is reached (to bisection precision), so no delay is wasted
    assert b.overhead(pa)["add_time_us"].item() == pytest.approx(81492, rel=1e-6)


def test_byte_only_violation_leaves_delay_and_packets_unchanged():
    # time 7*100 + 1*(20000+100) = 20800 <= 81492 fine; bytes 256 + 1460 > 256.
    b = budget(HAND, 0.5)
    a = _t(256.0, 100.0, 1.0, 1460.0)
    pa = b.project(a)
    assert pa[0, 1].item() == 100.0 and pa[0, 2].item() == 1.0  # d and k untouched
    assert pa[0, 0].item() < 256.0 and pa[0, 3].item() < 1460.0
    assert b.violation(pa).item() <= 0
    assert b.overhead(pa)["add_bytes"].item() == pytest.approx(256, rel=1e-6)


def test_byte_overrun_from_extra_packets_shrinks_q_not_k():
    # No payload, nf 40, eps 0.1: bytes 0.1*64*40 = 256, packets ceil(4) = 4, time is ample.
    X = rows((40, 0, 0, 0, 10_000_000, 1000))
    b = budget(X, 0.1)
    pa = b.project(_t(0.0, 0.0, 4.0, 1460.0))  # 4 * 1460 bytes, far over 256
    assert b.violation(pa).item() <= 0 and pa[0, 2].item() == 4.0
    assert pa[0, 3].item() == pytest.approx(64.0, rel=1e-6)  # 4 packets of 64 bytes = 256


def _common_shrink(b, a):
    """The previous projection: one common factor on p, d, k and q-1 (reference only)."""
    a = torch.maximum(torch.minimum(a, b.upper()), torch.tensor([0, 0, 0, 1.0]).double())

    def scaled(s):
        out = a * s[:, None]
        out[:, 3] = 1.0 + (a[:, 3] - 1.0) * s
        return out

    lo, hi = torch.zeros(len(a)).double(), torch.ones(len(a)).double()
    for _ in range(30):
        mid = (lo + hi) / 2
        ok = b.violation(scaled(mid)) <= 0
        lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
    bad = b.violation(a) > 0
    return torch.where(bad[:, None], scaled(lo), a)


def test_projection_keeps_more_than_a_common_shrink_on_corners():
    # Every knob at its box maximum: the corners sign-PGD drives iterates into.
    rng = np.random.default_rng(3)
    specs = [
        (int(nf), int(na), float(bf), float(fm), float(dur), float(iat))
        for nf, na, bf, fm, dur, iat in zip(
            rng.integers(1, 60, 400),
            rng.integers(0, 60, 400),
            rng.random(400) * 50_000,
            rng.random(400) * 1500,
            np.exp(rng.random(400) * 17),
            np.exp(rng.random(400) * 13),
            strict=True,
        )
    ]
    X = np.vstack([EDGE, rows(*specs)])
    X[:, 1] = np.minimum(X[:, 1], X[:, 0])
    for eps in (0.1, 0.5, 2.0, math.inf):
        b = budget(X, eps)
        corner = b.upper()
        new, old = b.project(corner), _common_shrink(b, corner)
        assert (b.violation(new) <= 0).all()
        tol = 1e-9 * (1 + corner)
        # Time is fixed with d and k alone, so they always keep at least the common share.
        assert (new[:, 1:3] >= old[:, 1:3] - tol[:, 1:3]).all()
        # Padding (and q) can only lose to the common shrink where bytes bind and the new
        # projection kept more extra packets, which then use bytes the padding cannot have.
        less_p = (new[:, [0, 3]] < old[:, [0, 3]] - tol[:, [0, 3]]).any(axis=1)
        traded = (new[:, 2] > old[:, 2]) & (b.overhead(new)["add_bytes"] >= b.byte_lim * (1 - 1e-6))
        assert (~less_p | traded).all()


def test_zero_payload_flow_uses_byte_floor():
    # no payload, nf=3: byte budget = eps*64*3 = 96 at eps=0.5; padding is useless (p bound 0)
    X = rows((3, 0, 0, 0, 1_000_000, 1000))
    b = budget(X, 0.5)
    assert b.upper()[0, 0].item() == 0.0
    ok = torch.tensor([[0.0, 0, 1, 96.0]], dtype=torch.float64)
    bad = torch.tensor([[0.0, 0, 1, 97.0]], dtype=torch.float64)
    assert b.violation(ok).item() <= 0
    assert b.violation(bad).item() > 0
    assert b.overhead(ok)["add_bytes"].item() == 96.0


def test_flow_at_duration_cap_gets_zero_time_budget():
    X = rows((4, 4, 800, 200, 119_999_999, 4000), (4, 4, 800, 200, 130_000_000, 4000))
    u = budget(X, 2.0).upper()
    assert (u[:, 1] == 0).all()  # no delay
    assert (u[:, 2] == 0).all()  # an extra packet adds time, so none either
    assert torch.isfinite(u).all() and (u >= 0).all()
    b = budget(X, 2.0)
    pa = b.project(torch.tensor([[10.0, 500.0, 3.0, 100.0]] * 2, dtype=torch.float64))
    assert (pa[:, 1:3] == 0).all()
    assert (b.violation(pa) <= 0).all()


def test_oversized_packet_gets_zero_padding_not_negative():
    X = rows((5, 5, 5000, 24820, 3_000_000, 1000))
    u = budget(X, 2.0).upper()
    assert u[0, 0].item() == 0.0
    assert torch.isfinite(u).all() and (u >= 0).all()


def test_infinite_eps_keeps_physical_limits():
    b = budget(EDGE, math.inf)
    u = b.upper()
    assert torch.isfinite(u).all() and (u >= 0).all()
    # padding limited by the 1460 cap: row 0 has fmax 300 -> 1160
    assert u[0, 0].item() == pytest.approx(1160.0)
    # delay limited by the duration cap: (cap - 162984) / 7 on row 0
    assert u[0, 1].item() == pytest.approx((119_999_999 - 162984) / 7)
    assert b.violation(torch.tensor([[1161.0, 0, 0, 1]] * len(EDGE), dtype=torch.float64))[0] > 0
    over = torch.tensor([[0.0, 2e7, 0, 1]], dtype=torch.float64)  # 7 * 2e7 = 1.4e8 > cap
    assert budget(HAND, math.inf).violation(over).item() > 0
    # no eps limit on bytes: a huge extra payload is fine
    big = torch.tensor([[0.0, 0, 1, 1460.0]], dtype=torch.float64)
    assert budget(HAND, math.inf).violation(big).item() <= 0


def test_budget_monotone_in_eps():
    u1, u2, u3 = (budget(EDGE, e).upper() for e in (0.1, 0.5, 2.0))
    assert (u1 <= u2).all() and (u2 <= u3).all()


def test_finite_nonnegative_on_all_edge_cases():
    for eps in (0.1, 0.5, 2.0, math.inf):
        u = budget(EDGE, eps).upper()
        assert torch.isfinite(u).all() and (u >= 0).all()


def _full_rows(specs, feats):
    """Consistent full-width rows for FlowMapper: (nf, na, bytes, duration, iat_total)."""
    ix = {f: i for i, f in enumerate(feats)}
    x = np.zeros((len(specs), len(feats)))
    for r, (nf, na, bf, dur, tot) in enumerate(specs):
        x[r, ix["total_fwd_packet"]] = nf
        x[r, ix["fwd_act_data_pkts"]] = na
        x[r, ix["total_length_of_fwd_packet"]] = bf
        x[r, ix["flow_duration"]] = dur
        x[r, ix["fwd_iat_total"]] = tot
        x[r, ix["fwd_iat_mean"]] = tot / (nf - 1) if nf > 1 else 0
        for n in ("max", "min", "mean"):
            x[r, ix[f"fwd_packet_length_{n}"]] = bf / nf
        x[r, ix["fwd_seg_size_min"]] = 32
    return x, ix


def test_gap_uses_iat_total_not_iat_mean():
    # inconsistent row: fwd_iat_mean says 1, but total/(nf-1) = 20000 is what the mapper uses
    feats = [
        "total_fwd_packet",
        "fwd_act_data_pkts",
        "total_length_of_fwd_packet",
        "fwd_packet_length_max",
        "flow_duration",
        "fwd_iat_total",
        "fwd_iat_mean",
    ]
    X = np.array([[8, 1, 353, 300, 162984, 140000, 1.0]])
    b = Budget(X, feats, 0.5)
    assert b.g0.item() == pytest.approx(20000.0)
    assert b.upper()[0, 2].item() == pytest.approx(4.0)  # 81492 / 20000 = 4.07, packets cap 4


def test_feasible_actions_never_exceed_duration_cap_through_mapper():
    feats = sorted(RECOMPUTED + FIXED + APPROXIMATED)
    cap = 119_999_999
    specs = [
        (4, 4, 800, cap - 5000, 9000.0),  # 5000 us of room
        (4, 4, 800, cap - 1, 9000.7),
        (4, 4, 800, cap, 9000.0),
        (1, 1, 100, cap - 1500, 0.0),  # single packet: default gap
        (3, 3, 300, cap - 777_777, 123456.789),
        (50, 50, 5000, 100_000_000, 99_999_999.5),
        (7, 7, 700, 1_000_000, 333_333.3),
    ]
    x, ix = _full_rows(specs, feats)
    mapper = FlowMapper(feats)
    rng = np.random.default_rng(5)
    for eps in (0.1, 0.5, 2.0, math.inf):
        b = Budget(x, feats, eps)
        cands = [b.upper(), random_actions(rng, len(specs)), random_actions(rng, len(specs), 1e-3)]
        for a in cands:
            r = b.round_feasible(a)
            assert (b.violation(r) <= 0).all()
            new = mapper.apply_np(x, r.numpy())
            assert (new[:, ix["flow_duration"]] <= cap).all()
            added = new[:, ix["flow_duration"]] - x[:, ix["flow_duration"]]
            np.testing.assert_allclose(added, b.overhead(r)["add_time_us"].numpy(), rtol=1e-9)
