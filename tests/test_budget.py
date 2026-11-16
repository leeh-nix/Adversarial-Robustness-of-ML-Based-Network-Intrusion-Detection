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
    "fwd_iat_mean",
]


def rows(*specs):
    """Each spec: (nf, na, bytes, fmax, duration, iat_mean)."""
    return np.array(specs, dtype=np.float64)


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
