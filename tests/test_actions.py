import numpy as np
import pytest
import torch
from flowsim import edit, extract, simulate

from idsbase.config import Paths
from idsbase.evasion.actions import (
    APPROXIMATED,
    FIXED,
    KNOBS,
    RECOMPUTED,
    UP_ONLY,
    FlowMapper,
    flow_violations,
)

FEATS = sorted(RECOMPUTED + FIXED + APPROXIMATED)
IX = {f: i for i, f in enumerate(FEATS)}


def _cols(names) -> list[int]:
    return [IX[n] for n in names]


def _random_packets(rng, n, last_is_fwd=True):
    """Mixed flows: tiny ones (1 forward packet, no reply), no-payload scans, long sessions."""
    flows = []
    for i in range(n):
        kind = i % 4
        if kind == 0:  # single forward packet, nothing back (PortScan-like)
            nf, nb, share = 1, 0, float(rng.integers(0, 2))
        elif kind == 1:  # handshake-sized, no payload at all
            nf, nb, share = int(rng.integers(2, 4)), int(rng.integers(0, 3)), 0.0
        elif kind == 2:  # every forward packet carries payload
            nf, nb, share = int(rng.integers(2, 30)), int(rng.integers(0, 30)), 1.0
        else:  # some forward packets carry payload
            nf, nb, share = int(rng.integers(2, 60)), int(rng.integers(1, 60)), rng.random()
        if not last_is_fwd and nf == 1:
            nb = max(nb, 1)
        flows.append(simulate(rng, nf, nb, share, last_is_fwd=last_is_fwd))
    return flows


@pytest.fixture
def flows() -> np.ndarray:
    rng = np.random.default_rng(0)
    return extract(_random_packets(rng, 64), FEATS)


def test_partition_is_complete():
    assert len(RECOMPUTED) == 30 and len(FIXED) == 20 and len(APPROXIMATED) == 26
    assert len(set(RECOMPUTED + FIXED + APPROXIMATED)) == 76 and set(UP_ONLY) <= set(RECOMPUTED)
    assert len(UP_ONLY) == 12
    assert KNOBS == ("p", "d", "k", "q")


def test_zero_actions_return_input_bitwise(flows):
    for variant in ("hold", "stretch"):
        out = FlowMapper(FEATS, variant=variant).apply_np(flows, np.zeros((64, 4)))
        assert np.array_equal(out, flows)


def test_zero_actions_bitwise_in_any_column_order(flows):
    # The mapper looks features up by name, so a shuffled column order must work too.
    perm = np.random.default_rng(1).permutation(len(FEATS))
    names = [FEATS[i] for i in perm]
    out = FlowMapper(names).apply_np(flows[:, perm], np.zeros((64, 4)))
    assert np.array_equal(out, flows[:, perm])


@pytest.mark.parametrize(
    "p,d,k,q",
    [(40, 0, 0, 1), (0, 5000, 0, 1), (0, 0, 3, 200), (17, 250, 2, 1460), (0, 0, 1, 1)],
)
def test_matches_packet_level_oracle(p, d, k, q):
    rng = np.random.default_rng(p + d + k + q)
    packets = _random_packets(rng, 200)
    x = extract(packets, FEATS)
    oracle = extract([edit(pk, p, d, k, q) for pk in packets], FEATS)
    a = np.tile([p, d, k, q], (200, 1)).astype(np.float64)
    mapped = FlowMapper(FEATS).apply_np(x, a)
    idx = _cols(RECOMPUTED)
    np.testing.assert_allclose(mapped[:, idx], oracle[:, idx], rtol=1e-9, atol=1e-6)


@pytest.mark.parametrize("p,d", [(40, 0), (0, 5000), (17, 250)])
def test_padding_and_delay_exact_when_last_packet_is_backward(p, d):
    # Without extra packets the mapping does not need the last packet to be forward.
    rng = np.random.default_rng(7)
    packets = _random_packets(rng, 200, last_is_fwd=False)
    x = extract(packets, FEATS)
    oracle = extract([edit(pk, p, d, 0, 1) for pk in packets], FEATS)
    mapped = FlowMapper(FEATS).apply_np(x, np.tile([p, d, 0, 1], (200, 1)).astype(np.float64))
    idx = _cols(RECOMPUTED)
    np.testing.assert_allclose(mapped[:, idx], oracle[:, idx], rtol=1e-9, atol=1e-6)


def _random_actions(rng, n, scale=1.0):
    return np.column_stack(
        [
            rng.integers(0, int(1000 * scale) + 1, n),
            rng.integers(0, int(1e6 * scale) + 1, n),
            rng.integers(0, int(20 * scale) + 1, n),
            rng.integers(1, 1461, n),
        ]
    ).astype(np.float64)


def _violations(X: np.ndarray) -> dict[str, int]:
    """Rules broken by any row, with how many rows break them."""
    return {r: int(v.sum()) for r, v in flow_violations(X, FEATS).items() if v.any()}


def test_simulated_inputs_obey_every_rule(flows):
    assert not _violations(flows)
    # fwd_iat_max <= flow_iat_max is deliberately not a rule: a forward gap that spans reply
    # packets is longer than every single flow gap, and the simulated flows do have such rows.
    assert (flows[:, IX["fwd_iat_max"]] > flows[:, IX["flow_iat_max"]]).any()
    assert "fwd_iat_max_le_flow_iat_max" not in flow_violations(flows, FEATS)


def test_outputs_break_no_rule(flows):
    rng = np.random.default_rng(2)
    for variant in ("hold", "stretch"):
        mapper = FlowMapper(FEATS, variant=variant)
        for scale in (0.01, 1.0, 50.0):  # small, in-range and very large actions
            out = mapper.apply_np(flows, _random_actions(rng, 64, scale))
            bad = _violations(out)
            assert not bad, (variant, scale, bad)


def test_flow_violations_catches_broken_rows(flows):
    broken = flows.copy()
    broken[0, IX["fwd_packet_length_mean"]] += 5.0
    broken[1, IX["flow_iat_max"]] = 2 * broken[1, IX["flow_duration"]] + 10.0
    broken[2, IX["total_fwd_packet"]] = -1.0
    broken[3, IX["fwd_iat_max"]] = 2 * broken[3, IX["flow_duration"]] + 10.0
    v = flow_violations(broken, FEATS)
    assert v["fwd_packet_length_mean"][0]
    assert v["flow_iat_max_le_flow_duration"][1]
    assert v["nonnegative"][2]
    assert v["fwd_iat_max_le_flow_duration"][3]


def test_single_forward_packet_delay_is_noop():
    rng = np.random.default_rng(3)
    x = extract([simulate(rng, 1, 0, 1.0) for _ in range(8)], FEATS)
    for variant in ("hold", "stretch"):
        out = FlowMapper(FEATS, variant=variant).apply_np(x, np.tile([0, 1e5, 0, 1], (8, 1)))
        assert np.array_equal(out, x)


def test_no_payload_padding_is_noop_and_finite():
    rng = np.random.default_rng(4)
    sizes = rng.integers(1, 6, 8)
    x = extract([simulate(rng, int(n), 2, 0.0, last_is_fwd=False) for n in sizes], FEATS)
    out = FlowMapper(FEATS).apply_np(x, np.tile([500, 0, 0, 1], (8, 1)))
    assert np.isfinite(out).all()
    assert np.array_equal(out, x)


def test_never_shrinks_up_only_features(flows):
    rng = np.random.default_rng(5)
    idx = _cols(UP_ONLY)
    for scale in (0.01, 1.0, 50.0):
        out = FlowMapper(FEATS).apply_np(flows, _random_actions(rng, 64, scale))
        assert (out[:, idx] >= flows[:, idx]).all()


def test_fixed_features_untouched(flows):
    rng = np.random.default_rng(6)
    out = FlowMapper(FEATS).apply_np(flows, _random_actions(rng, 64))
    idx = _cols(FIXED)
    assert np.array_equal(out[:, idx], flows[:, idx])
    # In the hold variant everything approximated is held too, except the flow_iat_max clamp.
    held = _cols([f for f in APPROXIMATED if f != "flow_iat_max"])
    assert np.array_equal(out[:, held], flows[:, held])


def test_gradients_finite_and_nonzero(flows):
    x = torch.tensor(flows, dtype=torch.float64)
    a = torch.tensor([5.0, 100.0, 0.5, 300.0], dtype=torch.float64).repeat(64, 1)
    a.requires_grad_(True)
    out = FlowMapper(FEATS).apply(x, a)
    assert out.dtype == torch.float64
    out.sum().backward()
    assert torch.isfinite(a.grad).all()
    assert (a.grad.abs().sum(0) > 0).all()  # every knob moves something


def test_stretch_differs_from_hold_only_in_named_features(flows):
    rng = np.random.default_rng(8)
    a = _random_actions(rng, 64)
    hold = FlowMapper(FEATS, variant="hold").apply_np(flows, a)
    stretch = FlowMapper(FEATS, variant="stretch").apply_np(flows, a)
    named = {"flow_iat_max", "bwd_iat_max", "bwd_iat_total", "bwd_iat_mean"}
    differ = {FEATS[j] for j in np.flatnonzero((hold != stretch).any(0))}
    assert differ and differ <= named
    nb = flows[:, IX["total_bwd_packets"]]
    nf = flows[:, IX["total_fwd_packet"]]
    rows = (nb > 1) & (nf > 1) & (a[:, 1] > 0)
    tot = stretch[rows, IX["bwd_iat_total"]] - flows[rows, IX["bwd_iat_total"]]
    np.testing.assert_allclose(tot, (nf[rows] - 1) * a[rows, 1])
    np.testing.assert_allclose(
        stretch[rows, IX["bwd_iat_mean"]], stretch[rows, IX["bwd_iat_total"]] / (nb[rows] - 1)
    )


@pytest.mark.parametrize("variant", ["hold", "stretch"])
@pytest.mark.parametrize("action", [(0, 5e6, 0, 1), (0, 0, 20, 1), (0, 5e6, 20, 1460)])
def test_clamp_keeps_flow_iat_max_above_mean(flows, variant, action):
    # Large delays or many extra packets raise flow_iat_mean; the held (or stretched)
    # flow_iat_max is clamped up to it, and that clamp must actually bite on some rows.
    mapper = FlowMapper(FEATS, variant=variant)
    out = mapper.apply_np(flows, np.tile(action, (64, 1)).astype(np.float64))
    fim, mean = out[:, IX["flow_iat_max"]], out[:, IX["flow_iat_mean"]]
    assert (fim >= mean).all()
    unclamped = flows[:, IX["flow_iat_max"]]
    if variant == "stretch":
        unclamped = unclamped + np.where(flows[:, IX["total_fwd_packet"]] > 1, action[1], 0.0)
    assert (fim == mean)[fim > unclamped].all()
    if variant == "hold" or action[2] > 0:
        # (A pure delay under stretch never needs the clamp: flow_iat_max grows by d while
        # flow_iat_mean grows by less than d.)
        assert (fim > unclamped).any()
    # Every other row keeps its (held or stretched) value exactly.
    np.testing.assert_array_equal(fim[fim <= unclamped], unclamped[fim <= unclamped])


@pytest.mark.skipif(
    not Paths.default().processed("corrected").exists(), reason="needs prepared data"
)
def test_real_attack_rows_stay_valid():
    import pyarrow.parquet as pq

    table = pq.read_table(Paths.default().processed("corrected"), columns=[*FEATS, "y_binary"])
    df = table.to_pandas()
    attacks = df[df["y_binary"] == 1]
    rows = attacks.sample(n=5000, random_state=0)[FEATS].to_numpy(dtype=np.float64)
    assert not _violations(rows)  # the real inputs obey every rule
    rng = np.random.default_rng(9)
    for variant in ("hold", "stretch"):
        mapper = FlowMapper(FEATS, variant=variant)
        assert np.array_equal(mapper.apply_np(rows, np.zeros((5000, 4))), rows)
        out = mapper.apply_np(rows, _random_actions(rng, 5000))
        assert np.isfinite(out).all()
        bad = _violations(out)
        assert not bad, (variant, bad)
