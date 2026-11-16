# Project 2: Constraint-Aware Evasion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure evasion of the Project 1 binary detectors under three attack rungs (unconstrained, mask-only, action-space) and report the gap.

**Architecture:** A new subpackage `idsbase.evasion`. `actions.py` maps (flow, attacker knobs) to a consistent 76-feature vector in differentiable PyTorch; `budget.py` bounds the knobs; `attacks.py` holds the gradient and score-based attacks; `data.py` loads models, thresholds and flow samples; `run.py` orchestrates stages and writes per-flow records; `report.py` builds tables, figures and `results/EVASION.md`.

**Tech Stack:** Python 3.12, uv, PyTorch (CPU), NumPy, pandas, scikit-learn, xgboost, matplotlib, pytest, ruff. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-11-16-project2-constraint-aware-evasion-design.md` — read it first; section numbers below refer to it.

## Global Constraints

- Corrected dataset, binary main-split models only: `results/runs/corrected_binary_main_{mlp,xgb,rf}__seed{0,1,2}/`. Never retrain or modify a Project 1 model.
- No new dependencies (no ART). CPU only. ruff clean, line length 100. Do not run `ruff format` on `docs/`.
- Reuse `Paths`, `load_split`, `training._load_arrays`, `MLPModel`, `XGBModel`, `RFModel`, `file_sha256`, `_git`; do not copy them.
- One PyTorch implementation of the action mapping; the NumPy entry point wraps it. All mapping maths in float64.
- Zero actions return the input vector exactly (bitwise), for every feature.
- Success is judged only by the target model's `predict_scores` on raw features against the threshold.
- Nothing is selected on test flows. Attack settings come from validation flows on seed-0 models.
- Outputs are written atomically (`.tmp` dir then rename) and runs resume without `--overwrite`, as in `training.run_experiment`.
- Budget constants (spec 5.3): ε ∈ {0.1, 0.5, 2.0}; byte floor `64·n_fwd`; time floor `1000` µs; padded size cap `1460`; duration cap `119_999_999` µs; default gap `1000` µs when `n_fwd = 1`; `q ∈ [1, 1460]`.
- Durations and inter-arrival times are microseconds. All standard deviations are **sample** std (ddof = 1).
- Code comments explain the why in plain language; the owner is new to this area.

## Review Focus

1. **Flows with one forward packet (`n_fwd = 1`):** delay must be a no-op and no division by `n_fwd − 1` may produce NaN/inf. Test in Task 2.
2. **Flows with no payload (`fwd_act_data_pkts = 0`, e.g. PortScan):** padding is a no-op; byte budget uses the floor; outputs stay finite. Tests in Tasks 2 and 3.
3. **Flows already at the duration cap or with `fwd_packet_length_max > 1460`:** time knobs are forced to zero rather than producing a negative bound; padding cap must not shrink anything. Test in Task 3.
4. **Fractional knobs during optimisation, integer knobs at scoring:** rounding must never leave the budget, and the scored vector must come from the rounded knobs. Tests in Tasks 3 and 6.
5. **A model seed that does not detect a sampled flow:** it is excluded from that seed's denominator and counted, never reported as an evasion. Test in Task 7.

---

### Task 1: Housekeeping and shared plumbing

**Files:**
- Modify: `docs/superpowers/specs/2026-11-12-project1-ml-ids-baseline-design.md` (line 65 area), `docs/superpowers/plans/2026-11-12-project1-ml-ids-baseline.md` (transform description), `.gitignore`, `tests/test_manifest.py`, `tests/test_training.py`, `src/idsbase/eval/aggregate.py`, `src/idsbase/eval/insights.py`, `src/idsbase/config.py`, `src/idsbase/models/preprocess.py`
- Test: `tests/test_preprocess.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `idsbase.eval.aggregate.thresholds(val: pd.DataFrame) -> dict[str, float]` (public rename of `_thresholds`, keys `"maxf1"`, `"fpr001"`); `Paths.evasion -> Path` (`<root>/results/evasion`); `LogStandardiser.inverse_transform(Z: np.ndarray) -> np.ndarray`.

- [ ] **Step 1:** In both Project 1 docs replace the per-column log-transform description with: signed-log1p (`sign(x)·log1p(|x|)`) on every column, then standardise with train mean/std. Add `run_all.log` to `.gitignore`. Run `uv run ruff format tests/test_manifest.py tests/test_training.py`.
- [ ] **Step 2: Write failing tests**

```python
# tests/test_preprocess.py
def test_inverse_transform_round_trips():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 1e4, (200, 5)), np.zeros((200, 1))], axis=1)
    t = LogStandardiser().fit(X)
    np.testing.assert_allclose(t.inverse_transform(t.transform(X)), X, rtol=1e-9, atol=1e-6)

# tests/test_config.py
def test_paths_evasion(tmp_path):
    assert Paths(tmp_path).evasion == tmp_path / "results" / "evasion"
```

- [ ] **Step 3:** Run `uv run pytest tests/test_preprocess.py tests/test_config.py -q`; expect 2 failures.
- [ ] **Step 4:** Implement `inverse_transform` (undo standardise, then `sign(z)·expm1(|z|)`), `Paths.evasion`, and rename `_thresholds` → `thresholds` updating every caller (`aggregate.py`, `insights.py`).
- [ ] **Step 5:** `uv run pytest -q` all pass; `uv run ruff check src tests scripts && uv run ruff format --check src tests scripts` clean.
- [ ] **Step 6:** Commit `chore: Project 1 leftovers and shared plumbing for evasion`.

---

### Task 2: Action-to-feature mapping

**Files:**
- Create: `src/idsbase/evasion/__init__.py`, `src/idsbase/evasion/actions.py`, `tests/flowsim.py`
- Test: `tests/test_actions.py`

**Interfaces:**
- Produces:
  - `KNOBS = ("p", "d", "k", "q")`; `RECOMPUTED`, `FIXED`, `APPROXIMATED`, `UP_ONLY`: tuples of feature names exactly as listed in spec 5.4 and section 6 (30 / 20 / 26 / 12 names; the 20 fixed include `bwd_psh_flags`).
  - `class FlowMapper: __init__(self, features: list[str], variant: Literal["hold", "stretch"] = "hold")`; `apply(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor` (`x` (n, F) float64 raw features, `a` (n, 4) float64 in `KNOBS` order, differentiable in `a`); `apply_np(self, X: np.ndarray, A: np.ndarray) -> np.ndarray`.
  - `flow_violations(X: np.ndarray, features: list[str], rtol: float = 1e-3, atol: float = 1e-6) -> dict[str, np.ndarray]`: one boolean array per named rule (every equality in spec 5.4 and every inequality in the "Ordering clamps" paragraph), `True` where the row breaks it.
  - `tests/flowsim.py`: `simulate(rng, n_fwd, n_bwd, data_share, last_is_fwd=True) -> Packets`; `edit(packets, p, d, k, q) -> Packets`; `extract(packets, features) -> np.ndarray` (reference extractor for the 30 recomputed features plus the inputs they need; other features set to 0).

**Decisions the implementer needs:**
- Formulas: spec 5.4, applied in the order padding → delay → extra packets. Forward sum of squares `SS = (nf−1)·std² + nf·mean²`; forward-IAT sum of squares uses the same form over the `nf−1` gaps.
- Exactness at zero: compute `out = x + f(state(a)) − f(state(0))` for recomputed features so that `a = 0` gives `x` bitwise. Fixed and held features are passed through untouched.
- Guard every division: `nf − 1 = 0` → delay contributes 0 and `g = 1000`; `nb = 0` → backward-dependent identities are skipped; `duration = 0` cannot occur after the guard `duration ≥ 1`.
- Pooled all-packet sample std from the two directions: `((nf−1)·sf² + (nb−1)·sb² + nf·(mf−μ)² + nb·(mb−μ)²) / (nf+nb−1)`, terms with a count of 0 or 1 contributing no within-group variance.
- `min` features: forward `min += p` only when `na == nf`; with extra packets, `min = min(min, q)` when `na == nf`. Use `torch.where`, never Python branching on tensors.
- Extra packets assume the flow's last packet is a forward packet (then `duration += k·g` is exact). Record this as a limit in the module docstring; Task 8 lists it in the report.
- `stretch` adds, on top of `hold`: `flow_iat_max += d`, `bwd_iat_max += d`, and when `nb > 1` `bwd_iat_total += (nf−1)·d` with `bwd_iat_mean = bwd_iat_total/(nb−1)`.
- Ordering clamp in both variants: `flow_iat_max = max(flow_iat_max, new fwd_iat_max, new flow_iat_mean)`.

- [ ] **Step 1: Write `tests/flowsim.py`** — a packet-level simulator: each packet has time (µs, integer), direction, payload length; forward non-data packets have length 0; first packet is forward. `edit` pads every forward data packet by `p`, shifts every packet after the i-th forward packet by `i·d` cumulatively, then appends `k` forward packets of payload `q`, each one mean-forward-gap after the previous (gap `1000` if only one forward packet).
- [ ] **Step 2: Write failing tests**

```python
FEATS = sorted(RECOMPUTED + FIXED + APPROXIMATED)

def test_partition_is_complete():
    assert len(RECOMPUTED) == 30 and len(FIXED) == 20 and len(APPROXIMATED) == 26
    assert len(set(RECOMPUTED + FIXED + APPROXIMATED)) == 76 and set(UP_ONLY) <= set(RECOMPUTED)
    assert len(UP_ONLY) == 12

def test_zero_actions_return_input_bitwise(flows):          # flows: (64, 76) from flowsim
    out = FlowMapper(FEATS).apply_np(flows, np.zeros((64, 4)))
    assert np.array_equal(out, flows)

@pytest.mark.parametrize("p,d,k,q", [(40, 0, 0, 1), (0, 5000, 0, 1), (0, 0, 3, 200), (17, 250, 2, 1460)])
def test_matches_packet_level_oracle(p, d, k, q):
    # build 200 simulated flows, edit packets, re-extract; compare recomputed features
    np.testing.assert_allclose(mapped[:, idx], oracle[:, idx], rtol=1e-9, atol=1e-6)

def test_outputs_break_no_rule(flows):                       # random actions incl. large ones
    assert not any(v.any() for v in flow_violations(out, FEATS).values())

def test_single_forward_packet_delay_is_noop():              # Review Focus 1
def test_no_payload_padding_is_noop_and_finite():            # Review Focus 2
def test_never_shrinks_up_only_features(flows):              # out[:, UP_ONLY] >= flows[:, UP_ONLY]
def test_fixed_features_untouched(flows):
def test_gradients_finite_and_nonzero():                     # d(out)/d(a) via autograd, a = (5., 100., 0.5, 300.)
def test_stretch_differs_from_hold_only_in_named_features(flows):
def test_hold_clamps_flow_iat_max():                         # large d: flow_iat_max >= fwd_iat_max

@pytest.mark.skipif(not Paths.default().processed("corrected").exists(), reason="needs prepared data")
def test_real_attack_rows_stay_valid():                      # 5,000 corrected attack rows, random in-range actions
```

- [ ] **Step 3:** `uv run pytest tests/test_actions.py -q`; expect import failure.
- [ ] **Step 4:** Implement `actions.py`.
- [ ] **Step 5:** `uv run pytest tests/test_actions.py -q` all pass (the real-data test runs on this machine); ruff clean.
- [ ] **Step 6:** Commit `feat: differentiable action-to-feature mapping for evasion`.

---

### Task 3: Budgets

**Files:**
- Create: `src/idsbase/evasion/budget.py`
- Test: `tests/test_budget.py`

**Interfaces:**
- Consumes: `FlowMapper` feature order (names only).
- Produces:
  - `@dataclass(frozen=True) class BudgetConfig: byte_floor_per_packet: int = 64; time_floor_us: int = 1000; mss: int = 1460; max_duration_us: int = 119_999_999; default_gap_us: int = 1000`.
  - `class Budget: __init__(self, X: np.ndarray, features: list[str], eps: float, cfg: BudgetConfig = BudgetConfig())` (`eps = math.inf` means only the physical limits apply); `upper(self) -> torch.Tensor` (n, 4) per-knob box upper bounds, lower bounds are `(0, 0, 0, 1)`; `violation(self, a: torch.Tensor) -> torch.Tensor` (n,) max relative excess over the three ε limits and the two physical limits, `≤ 0` when feasible; `project(self, a: torch.Tensor) -> torch.Tensor`; `round_feasible(self, a: torch.Tensor) -> torch.Tensor`; `overhead(self, a) -> dict[str, torch.Tensor]` with keys `add_bytes`, `add_time_us`, `add_packets`.

**Decisions:**
- Limits are exactly spec 5.3. Added time is `(nf−1)·d + k·g` with `g = fwd_iat_mean + d` (or `default_gap_us` when `nf = 1`).
- `project`: clip to the box, then for rows still violating, bisect a scale `s ∈ [0, 1]` applied to `p, d, k` (and `q` shrunk toward 1) until `violation ≤ 0`; 30 bisection steps. No gradient through `project`.
- `round_feasible`: floor `p, d, k`, floor `q` and clamp to `[1, mss]`, then re-check; any row still violating is scaled down again and re-floored. Result is integer-valued and always feasible.
- A negative bound (flow already past a cap) becomes 0.

- [ ] **Step 1: Write failing tests**

```python
def test_bounds_match_spec_formulas():        # hand-computed row: nf=8, na=1, bf=353, dur=162984, eps=0.5
def test_project_is_idempotent_and_feasible():  # violation(project(a)) <= 1e-9; project(project(a)) == project(a)
def test_project_leaves_feasible_points_alone():
def test_round_feasible_is_integer_and_feasible():          # Review Focus 4
def test_zero_payload_flow_uses_byte_floor():               # Review Focus 2: k*q budget = eps*64*nf
def test_flow_at_duration_cap_gets_zero_time_budget():      # Review Focus 3
def test_oversized_packet_gets_zero_padding_not_negative(): # fwd_packet_length_max=24820 -> p upper 0
def test_infinite_eps_keeps_physical_limits():
def test_budget_monotone_in_eps():            # upper(0.1) <= upper(0.5) <= upper(2.0) elementwise
```

- [ ] **Step 2:** Run; expect failures. **Step 3:** Implement. **Step 4:** `uv run pytest tests/test_budget.py -q` pass; ruff clean.
- [ ] **Step 5:** Commit `feat: evasion budgets with projection and integer rounding`.

---

### Task 4: Targets and flow samples

**Files:**
- Create: `src/idsbase/evasion/data.py`
- Test: `tests/test_evasion_data.py`

**Interfaces:**
- Consumes: `aggregate.thresholds`, `Paths`, `load_split`, `training._load_arrays`, `models.build_model`.
- Produces:
  - `ATTACK_CLASSES = ("dos_hulk", "dos_goldeneye", "dos_slowloris", "dos_slowhttptest", "ddos", "portscan", "ftp_patator", "ssh_patator", "bot")`.
  - `@dataclass class Target: name: str; seed: int; model: Model; thresholds: dict[str, float]; features: list[str]; run_dir: Path` with `score(self, X: np.ndarray) -> np.ndarray`.
  - `load_target(paths: Paths, model: str, seed: int) -> Target` (run `corrected_binary_main_<model>__seed<seed>`; raises `FileNotFoundError` naming the run if absent; raises `ValueError` if a threshold is NaN).
  - `@dataclass class FlowSample: row_id: np.ndarray; cls: np.ndarray; X: np.ndarray` (raw float64, target feature order).
  - `eligible_sample(paths: Paths, split: Literal["val", "test"], per_class: int, sample_seed: int, targets: list[Target]) -> FlowSample`: rows of `ATTACK_CLASSES` in that split scored `≥ fpr001` threshold by **every** target given (the three seed-0 models); up to `per_class` per class, all if fewer, chosen with `np.random.default_rng(sample_seed)`, returned sorted by `row_id`.
  - `subsample(sample: FlowSample, per_class: int, sample_seed: int) -> FlowSample`.
  - `train_box(paths: Paths, features: list[str]) -> tuple[np.ndarray, np.ndarray]`: per-feature min and max over corrected main-split training rows.

- [ ] **Step 1: Write failing tests** using the existing `prepared_tmp` fixture pattern from `tests/conftest.py` (extend `_write_prepared` or add a fixture that also trains three tiny `corrected_binary_main_*__seed0` runs with `run_experiment`):

```python
def test_load_target_scores_match_stored_predictions(evasion_tmp):
def test_load_target_missing_run_names_it(tmp_paths):
def test_eligible_sample_only_detected_attack_classes(evasion_tmp):
def test_eligible_sample_is_deterministic_and_capped(evasion_tmp):
def test_subsample_is_subset(evasion_tmp):
def test_train_box_uses_training_rows_only(evasion_tmp):
```

- [ ] **Step 2:** Run; expect failures. **Step 3:** Implement. **Step 4:** tests pass; ruff clean.
- [ ] **Step 5:** Commit `feat: evasion targets, thresholds and eligible flow samples`.

---

### Task 5: Feature-space attacks (rungs R0 and R1)

**Files:**
- Create: `src/idsbase/evasion/attacks.py`
- Test: `tests/test_attacks_features.py`

**Interfaces:**
- Consumes: `MLPModel` (`network`, `transformer`), `LogStandardiser.inverse_transform`, `UP_ONLY`, `RECOMPUTED`.
- Produces:
  - `@dataclass(frozen=True) class PGDConfig: steps: int = 100; restarts: int = 5; step_frac: float = 0.1` (step size = `step_frac · radius` in the attacked space).
  - `feature_rung(features: list[str], rung: Literal["r0", "r1"]) -> tuple[np.ndarray, np.ndarray]`: boolean masks `(free, up_only)`; R0 = all free, none up-only; R1 = free on `RECOMPUTED`, up-only on `UP_ONLY`.
  - `pgd_features(mlp: MLPModel, X: np.ndarray, rho: float, free: np.ndarray, up_only: np.ndarray, box: tuple[np.ndarray, np.ndarray], cfg: PGDConfig, seed: int, init: np.ndarray | None = None) -> np.ndarray`: raw-space adversarial rows. `init` is an earlier result for the same rows at a smaller radius; it is used as one more starting point and as a candidate, so a larger radius can never return a worse row.
  - `random_search_features(score: Callable[[np.ndarray], np.ndarray], transformer: LogStandardiser, X, rho, free, up_only, box, queries: int, seed: int, init: np.ndarray | None = None) -> np.ndarray`.

**Decisions:**
- PGD runs in the MLP input space `z = transformer.transform(x)`, L∞ ball of radius `rho` around `z0`, minimising the network's logit. Sign-gradient steps. Restart 0 starts at `z0`, later restarts start uniformly inside the ball. Keep, per row, the iterate with the lowest logit over all steps and restarts.
- Up-only is enforced in `z` space as `z ≥ z0` (the transform is monotone per feature). Non-free features are reset to `z0` after every step.
- Back to raw: `inverse_transform`, clip to `box`, no rounding; non-free features copied from `X` exactly.
- `random_search_features`: `queries` candidates per row in batches, each a corner-biased draw in the allowed ball (each free coordinate is `−rho`, `0` or `+rho` with equal probability, up-only coordinates `0` or `+rho`); keep the lowest-scoring candidate; `init` (e.g. the transferred PGD result) counts as candidate 0. Returns `X` itself for a row if nothing scores lower.

- [ ] **Step 1: Write failing tests** on a small MLP fitted on synthetic separable data (use the `binary_data` fixture and `SMALL_MLP` from the Project 1 tests):

```python
def test_r0_lowers_scores_and_stays_in_ball():       # mean score drops; |z_adv - z0|_inf <= rho + 1e-9
def test_r1_changes_only_recomputed_features():
def test_r1_up_only_never_decreases():
def test_result_is_clipped_to_box():
def test_larger_rho_never_scores_worse():            # per-row score(rho=2.0, init=result at 0.1) <= score(rho=0.1)
def test_pgd_is_deterministic_for_a_seed():
def test_random_search_never_worse_than_init():
```

- [ ] **Step 2:** Run; expect failures. **Step 3:** Implement. **Step 4:** tests pass; ruff clean.
- [ ] **Step 5:** Commit `feat: feature-space evasion attacks (unconstrained and mask-only)`.

---

### Task 6: Action-space attacks (rung R2)

**Files:**
- Modify: `src/idsbase/evasion/attacks.py`
- Test: `tests/test_attacks_actions.py`

**Interfaces:**
- Consumes: `FlowMapper.apply`, `Budget` (`upper`, `project`, `round_feasible`), `PGDConfig`.
- Produces:
  - `pgd_actions(mlp: MLPModel, mapper: FlowMapper, X: np.ndarray, budget: Budget, cfg: PGDConfig, seed: int, init: np.ndarray | None = None) -> np.ndarray`: integer-valued, feasible actions (n, 4). `init` (actions found at a smaller ε, feasible under the larger one) is an extra starting point and candidate.
  - `search_actions(score: Callable[[np.ndarray], np.ndarray], mapper: FlowMapper, X: np.ndarray, budget: Budget, queries: int, seed: int, init: np.ndarray | None = None) -> np.ndarray`: integer-valued, feasible actions.

**Decisions:**
- `pgd_actions`: optimise `u ∈ [0, 1]⁴` with `a = lower + u · (upper − lower)`, so knobs with very different scales take comparable steps; the loss is the MLP logit of `transform(mapper.apply(x, project(a)))`, where the transform is applied in torch with the fitted mean/std (float64, cast to float32 for the network). Sign-gradient steps of `step_frac`, restarts as in Task 5 (restart 0 from `u = 0`). After each restart, `round_feasible` the best iterate and **re-score the rounded actions**; keep the rounded action with the lowest score. A row where no rounded candidate beats the original returns zeros.
- `search_actions`: `queries` total score calls per row. Phase 1 (60 %): random candidates — each knob independently 0 with probability ½, else log-uniform up to its bound — projected and rounded. Phase 2 (40 %): coordinate refinement around the incumbent (halve / double / step one knob at a time), projected and rounded. `init` counts as the first candidate. Batch all rows per query round so the model is called on large arrays.

- [ ] **Step 1: Write failing tests** (tiny MLP as in Task 5; flows from `tests/flowsim.py` so the mapping is exercised on consistent rows):

```python
def test_pgd_actions_are_integer_and_feasible():             # Review Focus 4
def test_pgd_actions_never_score_worse_than_no_action():
def test_scored_vector_comes_from_rounded_actions():         # score(apply_np(X, A)) equals reported best
def test_zero_budget_returns_zero_actions():                 # eps tiny on a flow at both caps
def test_search_actions_feasible_and_never_worse_than_init():
def test_search_respects_query_budget():                     # counting wrapper: calls per row <= queries
def test_larger_eps_never_scores_worse():                    # eps 2.0 with init = result at eps 0.1
```

- [ ] **Step 2:** Run; expect failures. **Step 3:** Implement. **Step 4:** tests pass; ruff clean.
- [ ] **Step 5:** Commit `feat: action-space evasion attacks (gradient and score-based)`.

---

### Task 7: Experiment runner

**Files:**
- Create: `src/idsbase/evasion/run.py`, `scripts/evade.py`, `configs/evasion/default.yaml`, `configs/evasion/smoke.yaml`
- Test: `tests/test_evasion_run.py`

**Interfaces:**
- Consumes: everything from Tasks 2–6.
- Produces:
  - `@dataclass class EvasionConfig` loaded by `load_evasion_config(path: Path) -> EvasionConfig` with fields: `name`, `seeds: [0, 1, 2]`, `per_class: 1000`, `search_per_class: 300`, `tune_per_class: 200`, `sample_seed: 0`, `eps: [0.1, 0.5, 2.0]`, `rho: [0.1, 0.5, 2.0]`, `variants: ["hold", "stretch"]`, `stretch_seeds: [0, 1, 2]`, `queries: 2000`, `pgd: {steps, restarts, step_frac}`, `budget: {…BudgetConfig fields}`. `smoke.yaml`: `per_class 20`, `search_per_class 10`, `tune_per_class 10`, `queries 50`, `seeds [0]`, `pgd.steps 10`, `pgd.restarts 2`.
  - `run_tune(cfg, paths) -> dict` → writes `results/evasion/<name>/tuning.json`.
  - `run_final(cfg, paths, overwrite=False) -> Path` → writes `results/evasion/<name>/records.parquet` and `meta.json`.
  - CLI: `uv run python scripts/evade.py --config configs/evasion/default.yaml --stage {tune,final,all} [--overwrite]`.
  - Record columns (one row per flow × target × seed × rung × method × budget × variant): `row_id, cls, model, seed, rung ("r0","r1","r2"), method ("pgd","transfer","search"), budget_kind ("rho","eps","rho_bridge"), budget, variant ("hold","stretch","na"), sample ("full","search"), p, d, k, q, score_before, score_after, thr_fpr001, thr_maxf1, detected_fpr001, detected_maxf1, evaded_fpr001, evaded_maxf1, add_bytes, add_time_us, add_packets, linf, l2`. `linf`/`l2` are measured in the seed's MLP input space. `evaded_*` is `detected_* and score_after < thr_*`.

**Decisions:**
- **Samples:** `eligible_sample("test", per_class, …)` against the three seed-0 targets is the full sample; `subsample(…, search_per_class, …)` is the search sample; `eligible_sample("val", tune_per_class, …)` is the tuning sample.
- **Tune stage (seed-0 models, validation flows, `hold`, all classes pooled):**
  1. Run MLP `pgd_actions` at ε = 2.0 with `cfg.pgd`, then with steps and restarts doubled. If pooled evasion rises by more than 0.02, the doubled setting is recorded as chosen. Same test for `pgd_features` R0 at ρ = 0.5.
  2. Strength check: MLP `pgd_actions` at ε = ∞ must reach at least the ε = 2.0 evasion rate; record both, and record `strength_ok`.
  3. Record gradient vs score-based R2 evasion on the MLP at each ε; `mlp_r2_headline` is whichever is higher at ε = 2.0.
  `tuning.json` holds the chosen `PGDConfig` values and every number above. The final stage refuses to start without it and uses its PGD settings.
- **Final stage, per seed `s`:** load the three targets for seed `s`; a flow a target does not detect at `fpr001` still gets a record with `detected_fpr001 = False` and is never attacked for that target.
  - R0, R1 on the MLP (`pgd`, full sample) for each ρ; the same adversarial rows scored on XGBoost and RF (`transfer`, full sample); `random_search_features` on XGBoost and RF with `init` = the transferred rows (`search`, search sample).
  - R2 for each ε and variant: MLP `pgd_actions` (`pgd`, full); those actions applied and scored on XGBoost and RF (`transfer`, full); `search_actions` on each of the three targets with `init` = the MLP actions (`search`, search sample).
  - Bridge: for each ε, `rho_bridge` = median `linf` of that seed's MLP R2 `pgd`/`hold` records; rerun R0 and R1 at that radius on the MLP plus transfer (`budget_kind = "rho_bridge"`, `budget = ε`, and the radius stored in a `rho_used` column).
  - `stretch` runs only for seeds in `stretch_seeds`.
- **Monotone by construction:** budgets run in ascending order (ρ, then ε, then ε = ∞ in tuning) and each attack receives the previous budget's result as `init`.
- Add `results/evasion/` to `.gitignore` (per-flow records stay local, like `results/runs/`).
- **Resume:** work is checkpointed per seed to `results/evasion/<name>/parts/seed<s>.parquet`; finished seeds are skipped unless `--overwrite`; `records.parquet` is the concatenation, written atomically.
- `meta.json`: git commit and dirty flag, config, `tuning.json` contents, sha256 of each target's model directory listing, sample sizes per class, and per seed × model the number of sampled flows not detected.

- [ ] **Step 1: Write failing tests** on the tiny trained runs from Task 4's fixture with `smoke.yaml`-like settings:

```python
def test_final_refuses_without_tuning(evasion_tmp):
def test_tune_writes_chosen_settings(evasion_tmp):
def test_records_have_expected_columns_and_cells(evasion_tmp):   # every rung/method/target combination present
def test_evaded_implies_detected_and_below_threshold(evasion_tmp):
def test_undetected_flow_is_counted_not_attacked(evasion_tmp):   # Review Focus 5: monkeypatch a threshold above one flow's score
def test_r2_records_are_valid_flows(evasion_tmp):                # flow_violations on re-applied actions: none
def test_transfer_rows_reuse_mlp_actions(evasion_tmp):
def test_resume_skips_finished_seed_and_overwrite_redoes(evasion_tmp):
def test_search_rows_only_on_search_sample(evasion_tmp):
```

- [ ] **Step 2:** Run; expect failures. **Step 3:** Implement. **Step 4:** tests pass; ruff clean.
- [ ] **Step 5:** Smoke on real data: `uv run python scripts/evade.py --config configs/evasion/smoke.yaml --stage all`; expect `results/evasion/smoke/records.parquet` and no rule violations reported. Note the wall time in the commit body.
- [ ] **Step 6:** Commit `feat: evasion experiment runner with tuning and resume`.

---

### Task 8: Tables, figures and EVASION.md

**Files:**
- Create: `src/idsbase/evasion/report.py`, `scripts/evasion_report.py`
- Modify: `README.md`
- Test: `tests/test_evasion_report.py`

**Interfaces:**
- Consumes: `records.parquet`, `meta.json`, `tuning.json`; `eval.aggregate.mean_std`; the style helpers in `eval.insights` (`_style`, `_save`, `SERIES`, `MODEL_COLOR`, `MODEL_NAME`) — promote the ones used to public names rather than copying.
- Produces:
  - `evasion_rates(records: pd.DataFrame, threshold: str = "fpr001") -> pd.DataFrame`: per `model, cls, rung, method, budget_kind, budget, variant`: per-seed rate = evaded / detected, then `mean`, `std` (ddof = 1), `n_detected` (mean over seeds), `n_seeds`. Also a pooled `cls = "all"` row computed from pooled counts.
  - `build_evasion_report(paths: Paths, name: str) -> None` writing `results/tables/evasion_*.{csv,md}`, `results/figures/evasion/*.png`, `results/EVASION.md`.
  - CLI: `uv run python scripts/evasion_report.py --name default`.

**Decisions:**
- Tables: `evasion_headline` (pooled, per model × rung × method × budget, `hold`, fpr001); `evasion_by_class` (R2 best method per model, ε = 2.0); `evasion_bridge` (per ε: median `linf`/`l2` of R2 and R0/R1 evasion at `rho_bridge`); `evasion_variants` (`hold` vs `stretch`, with a `differs` flag when the means differ by more than the summed stds and more than 0.01); `evasion_overhead` (median `add_bytes`, `add_time_us`, `add_packets` and share of successes with each knob non-zero); `evasion_maxf1` (labelled lower bound); `evasion_strength` (from `tuning.json`).
- "Best method" for a model's R2 headline is the higher of `pgd`/`transfer` and `search`, stated per cell; `search` numbers carry their smaller sample size.
- Figures: (1) evasion rate vs budget, one panel per model, one line per rung, error bars = std; (2) class × model heatmap of R2 evasion at ε = 2.0; (3) knob usage stacked by class; (4) bridge chart: R0, R1, R2 at matched perturbation size.
- `EVASION.md` sections: how it was produced; the headline table and a two-sentence reading of it generated from the numbers (no hard-coded conclusions); how to read each figure; **Limits** (uniform actions; last-packet-forward assumption for extra packets; the 26 approximated features and the `hold`/`stretch` comparison; ignored responder ACKs, bulk, subflow and active/idle effects; feature-level only, to be tested at packet level; score-based numbers on a subsample). If any `differs` flag is set, the report opens with a warning line.
- README: add the two commands and where outputs land.

- [ ] **Step 1: Write failing tests** on a hand-built records frame (two models, two seeds, known counts):

```python
def test_rate_is_evaded_over_detected_per_seed():      # e.g. seed0 3/10, seed1 5/10 -> mean 0.4, std 0.1414
def test_undetected_rows_leave_the_denominator():
def test_pooled_row_uses_pooled_counts():
def test_variant_differs_flag():
def test_build_report_writes_all_outputs(tmp_path):    # files exist; EVASION.md contains "## Limits"
def test_report_warns_when_variants_differ(tmp_path):
def test_report_handles_missing_stretch_seeds(tmp_path):   # stretch on seed 0 only -> std shown as n/a, no crash
```

- [ ] **Step 2:** Run; expect failures. **Step 3:** Implement. **Step 4:** tests pass; ruff clean.
- [ ] **Step 5:** `uv run python scripts/evasion_report.py --name smoke`; open each figure and fix overlaps or unreadable labels.
- [ ] **Step 6:** Commit `feat: evasion tables, figures and EVASION.md`.

---

### Task 9: Full run and results (run by the controller, not a subagent)

- [ ] **Step 1:** `uv run pytest -q` and ruff clean on the branch.
- [ ] **Step 2:** `uv run python scripts/evade.py --config configs/evasion/default.yaml --stage tune`; read `tuning.json`. If `strength_ok` is false, stop and investigate before any final run.
- [ ] **Step 3:** Time one seed of the final stage. If the projected total exceeds about 4 hours, apply the spec's cut order (queries 2,000 → 500; `stretch_seeds: [0]`; `search_per_class` 300 → 100) in the config and record the cut in the commit message.
- [ ] **Step 4:** Run the final stage in the background with output logged; resume with the same command if interrupted.
- [ ] **Step 5:** `uv run python scripts/evasion_report.py --name default`; check that no R2 record violates a flow rule, that evasion is monotone in ε and ρ for every model, and read every figure.
- [ ] **Step 6:** Commit `results/tables/evasion_*`, `results/figures/evasion/`, `results/EVASION.md` (not `results/evasion/`, which is git-ignored).
