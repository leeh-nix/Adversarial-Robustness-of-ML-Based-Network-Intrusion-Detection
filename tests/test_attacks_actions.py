import numpy as np
import pytest
import torch
from flowsim import Packets, extract

from idsbase.evasion import attacks
from idsbase.evasion.actions import APPROXIMATED, FIXED, RECOMPUTED, FlowMapper, flow_violations
from idsbase.evasion.attacks import PGDConfig, pgd_actions, search_actions
from idsbase.evasion.budget import Budget
from idsbase.evasion.data import eligible_sample, load_target

CFG = PGDConfig(steps=20, restarts=3)
FEATURES = sorted(RECOMPUTED + FIXED + APPROXIMATED)
ZERO = np.array([0.0, 0.0, 0.0, 1.0])  # the "no action" row: no edits, q at its lower bound


@pytest.fixture(scope="module")
def setup(evasion_tmp):
    """Tiny trained MLP plus validation attack flows it flags (dos_hulk, ddos, portscan).

    The portscan rows have a single forward packet, the case where a fractional k makes the
    mapped rates explode, so every test here also exercises that hazard.
    """
    t = load_target(evasion_tmp, "mlp", 0)
    X = eligible_sample(evasion_tmp, "val", 12, 0, [t]).X
    assert len(X) >= 10
    assert (X[:, t.features.index("total_fwd_packet")] == 1).any()
    return t.model, FlowMapper(t.features), X, t.features


def scores(mlp, mapper, X, A):
    return mlp.predict_scores(mapper.apply_np(X, A))


def pgd(setup, eps, seed=0, init=None, cfg=CFG):
    mlp, mapper, X, feats = setup
    return pgd_actions(mlp, mapper, X, Budget(X, feats, eps), cfg, seed, init)


def search(setup, eps, queries=60, seed=1, init=None, score=None):
    mlp, mapper, X, feats = setup
    score = mlp.predict_scores if score is None else score
    return search_actions(score, mapper, X, Budget(X, feats, eps), queries, seed, init)


def assert_integer_feasible(A, X, feats, eps):
    assert A.shape == (len(X), 4) and A.dtype == np.float64
    assert np.array_equal(A, np.round(A))
    assert (A[:, :3] >= 0).all() and (A[:, 3] >= 1).all() and (A[:, 3] <= 1460).all()
    assert (Budget(X, feats, eps).violation(torch.from_numpy(A)) <= 0).all()


def test_pgd_actions_are_integer_and_feasible(setup):
    _, mapper, X, feats = setup
    for eps in (0.1, 2.0):
        A = pgd(setup, eps)
        assert_integer_feasible(A, X, feats, eps)
        # The edited flows are still consistent flows, not just low-scoring vectors.
        bad = flow_violations(mapper.apply_np(X, A), feats)
        assert not any(v.any() for v in bad.values()), [k for k, v in bad.items() if v.any()]
    assert (A[:, :3] > 0).any()  # the attack actually does something at eps = 2


def test_pgd_actions_never_score_worse_than_no_action(setup):
    mlp, mapper, X, _ = setup
    A = pgd(setup, 0.5)
    s, s0 = scores(mlp, mapper, X, A), mlp.predict_scores(X)
    assert (s <= s0).all()
    assert s.mean() < s0.mean()
    # Without extra packets q has no effect, so it is reported at its lower bound 1.
    assert (A[A[:, 2] == 0, 3] == 1).all()


def test_scored_vector_comes_from_rounded_actions(setup, monkeypatch):
    """The returned actions' raw row is one the attack scored, and the best one it scored."""
    _, mapper, X, _ = setup
    n = len(X)
    seen_rows, seen_logits = [], []
    real = attacks._logits

    def recording(model, R):
        out = real(model, R)
        assert len(R) % n == 0  # candidates come in whole copies of the batch
        seen_rows.append(R.reshape(-1, n, R.shape[1]))
        seen_logits.append(out.reshape(-1, n))
        return out

    monkeypatch.setattr(attacks, "_logits", recording)
    A = pgd(setup, 2.0)
    monkeypatch.undo()
    rows = np.concatenate(seen_rows)  # (candidates, n, d)
    logits = np.concatenate(seen_logits)  # (candidates, n)
    final = mapper.apply_np(X, A)
    for i in range(n):
        hit = (rows[:, i, :] == final[i]).all(axis=1)
        assert hit.any(), f"row {i}: final vector was never scored"
        assert logits[hit, i].min() == logits[:, i].min()


def test_pgd_judges_each_iterate_with_single_knobs_zeroed(setup, monkeypatch):
    """Near a corner the best whole-number answer may drop one knob entirely, so every iterate
    is also judged with k (and q), d and p zeroed in turn (zeroed before projecting, so the
    other knobs get the whole of the limit the dropped one used), each rounded and feasible."""
    _, _, X, feats = setup
    stacks = []
    real = attacks._score_candidates

    def recording(score, mapper, Xs, C):
        stacks.append(C.copy())
        return real(score, mapper, Xs, C)

    monkeypatch.setattr(attacks, "_score_candidates", recording)
    pgd(setup, 2.0)
    monkeypatch.undo()
    per_step = [C for C in stacks if len(C) == 5]
    assert len(per_step) == CFG.restarts * (CFG.steps + 1)
    b = Budget(X, feats, 2.0)
    for C in per_step:
        floor, no_k, no_d, no_p = C[0], C[2], C[3], C[4]
        for got in (no_k, no_d, no_p):
            assert np.array_equal(got, np.round(got))
            assert (b.violation(torch.from_numpy(got)) <= 0).all()
        assert (no_k[:, 2] == 0).all() and (no_k[:, 3] == 1).all()
        assert (no_d[:, 1] == 0).all() and (no_p[:, 0] == 0).all()
        # Dropping a knob frees its share of the limits it shared with the others.
        assert (no_k[:, :2] >= floor[:, :2]).all()  # no k: more room for d (time), p (bytes)
        assert (no_d[:, 2] >= floor[:, 2]).all()  # no d: more time for extra packets
        assert (no_p[:, 1:3] == floor[:, 1:3]).all()  # no p: time step unchanged
        assert (no_p[:, 3][no_p[:, 2] > 0] >= floor[:, 3][no_p[:, 2] > 0]).all()


def _capped_flow():
    """A flow already at the size cap (1460-byte packets) and past the duration cap."""
    t = np.array([0, 60_000_000, 120_000_000], dtype=np.int64)
    fwd = np.array([True, True, True])
    return Packets(t=t, fwd=fwd, length=np.array([1460, 1460, 1460]), ack=fwd, psh=fwd)


def test_zero_budget_returns_zero_actions(setup):
    mlp, mapper, X, feats = setup
    capped = extract(_capped_flow(), feats)
    assert feats == FEATURES
    for rows in (capped, X):
        b = Budget(rows, feats, 1e-9)
        assert (np.floor(b.upper().numpy()[:, :3]) == 0).all()
        A = pgd_actions(mlp, mapper, rows, b, CFG, 0)
        np.testing.assert_array_equal(A, np.tile(ZERO, (len(rows), 1)))
        A = search_actions(mlp.predict_scores, mapper, rows, b, 20, 0)
        np.testing.assert_array_equal(A, np.tile(ZERO, (len(rows), 1)))
    # Physical caps bind even with an unlimited budget: nothing can be added to that flow.
    A = pgd_actions(mlp, mapper, capped, Budget(capped, feats, float("inf")), CFG, 0)
    np.testing.assert_array_equal(A, ZERO[None, :])


def test_search_actions_feasible_and_never_worse_than_init(setup):
    mlp, mapper, X, feats = setup
    init = pgd(setup, 0.5)
    out = search(setup, 0.5, init=init)
    assert_integer_feasible(out, X, feats, 0.5)
    assert (scores(mlp, mapper, X, out) <= scores(mlp, mapper, X, init)).all()
    plain = search(setup, 0.5)
    assert_integer_feasible(plain, X, feats, 0.5)
    assert (scores(mlp, mapper, X, plain) <= mlp.predict_scores(X)).all()
    assert scores(mlp, mapper, X, plain).mean() < mlp.predict_scores(X).mean()
    assert np.array_equal(plain, search(setup, 0.5))  # deterministic for a seed


def test_search_respects_query_budget(setup):
    mlp, _, X, _ = setup
    init = pgd(setup, 0.5)
    for queries, use_init in ((1, False), (2, True), (7, True), (45, False), (45, True)):
        calls = []

        def counting(R, calls=calls):
            calls.append(len(R))
            return mlp.predict_scores(R)

        search(setup, 0.5, queries=queries, score=counting, init=init if use_init else None)
        # every scored row is one query for one flow; the budget is used, never exceeded
        assert sum(calls) == queries * len(X)


def test_pgd_step_halves_at_half_and_three_quarters():
    cfg = PGDConfig(steps=100, step_frac=0.1)
    got = [attacks._step_size(cfg, t) for t in (0, 49, 50, 74, 75, 99)]
    assert got == pytest.approx([0.1, 0.1, 0.05, 0.05, 0.025, 0.025])


def test_random_draws_never_all_off_when_a_knob_can_act(setup):
    _, _, X, feats = setup
    lo, hi = attacks._integer_box(Budget(X, feats, 2.0))
    hi[0, :3] = 0  # a row where nothing can act stays at the zero action
    live = (hi[:, :3] > lo[:, :3]).any(axis=1)
    assert live[1:].all()
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = attacks._random_actions(rng, lo, hi)
        assert ((a[:, :3] != 0).any(axis=1) == live).all()
        assert (a[:, :3][hi[:, :3] == 0] == 0).all()  # knobs without range are never drawn
        assert (a[a[:, 2] == 0, 3] == 1).all()  # q stays at 1 unless extra packets are on
        assert ((a >= lo) & (a <= hi)).all()


def test_search_spends_queries_on_new_points(setup):
    """One-packet flows: k is the only usable knob, so a search that re-scored no-op moves or
    draws shrunk back to zero would score the unmodified flow many times, not just once."""
    mlp, mapper, X, feats = setup
    one = X[X[:, feats.index("total_fwd_packet")] == 1]
    assert len(one) >= 3
    seen = []

    def recording(R):
        seen.append(R.copy())
        return mlp.predict_scores(R)

    queries = 60
    search_actions(recording, mapper, one, Budget(one, feats, 2.0), queries, 0)
    rows = np.concatenate(seen).reshape(-1, len(one), len(feats))  # every call is whole copies
    assert rows.shape[0] == queries
    for i in range(len(one)):
        assert (rows[:, i] == one[i]).all(axis=1).sum() == 1  # the zero action, once


def test_search_stacks_phase1_candidates_into_few_calls(setup, monkeypatch):
    mlp, _, X, _ = setup
    n = len(X)
    queries = 45
    n_random = round(0.6 * queries)

    def run_counting():
        calls = []

        def counting(R):
            calls.append(len(R))
            return mlp.predict_scores(R)

        search(setup, 0.5, queries=queries, score=counting)
        return calls

    calls = run_counting()
    assert sum(calls) == queries * n
    # zero action, one stacked phase-1 call, then one call per phase-2 move
    assert len(calls) == 2 + (queries - n_random)
    # with a small memory guard the stacking splits, but never exceeds the guard
    monkeypatch.setattr(attacks, "SEARCH_BATCH_ROWS", 4 * n)
    calls = run_counting()
    assert sum(calls) == queries * n and max(calls) <= 4 * n
    assert len(calls) == 1 + -(-(n_random - 1) // 4) + (queries - n_random)


def test_larger_eps_never_scores_worse(setup):
    mlp, mapper, X, _ = setup
    small = pgd(setup, 0.1)
    large = pgd(setup, 2.0, init=small)
    s_small, s_large = scores(mlp, mapper, X, small), scores(mlp, mapper, X, large)
    assert (s_large <= s_small).all()
    assert (s_large < s_small).any()  # the larger budget really buys something
    assert (s_small <= mlp.predict_scores(X)).all()
    found = search(setup, 2.0, init=small)
    assert (scores(mlp, mapper, X, found) <= s_small).all()


def test_pgd_actions_at_least_as_strong_as_search(setup):
    """White-box PGD must not lose to the score-only search on the same rows and budget."""
    mlp, mapper, X, _ = setup
    for eps in (0.1, 2.0):
        s_pgd = scores(mlp, mapper, X, pgd(setup, eps))
        s_search = scores(mlp, mapper, X, search(setup, eps, queries=200))
        assert s_pgd.mean() <= s_search.mean() + 0.01, (eps, s_pgd.mean(), s_search.mean())


def test_pgd_actions_is_deterministic_for_a_seed(setup):
    assert np.array_equal(pgd(setup, 0.5, seed=3), pgd(setup, 0.5, seed=3))


def test_pgd_actions_restores_model_state(evasion_tmp, setup):
    _, mapper, X, feats = setup
    mlp = load_target(evasion_tmp, "mlp", 0).model  # own copy: the shared one stays untouched
    mlp.network.train()
    params = list(mlp.network.parameters())
    params[0].requires_grad_(False)
    flags = [p.requires_grad for p in params]
    pgd_actions(mlp, mapper, X, Budget(X, feats, 0.5), CFG, 0)
    assert mlp.network.training
    assert [p.requires_grad for p in params] == flags
    assert all(p.grad is None for p in params)
