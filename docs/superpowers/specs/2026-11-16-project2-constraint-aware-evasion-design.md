# Project 2: constraint-aware evasion of the CICIDS2017 detectors — design

Date: 2026-11-16. Builds on Project 1 (`2026-11-12-project1-ml-ids-baseline-design.md`).

## 1. Intent

Measure how often an attacker can make a *detected* attack flow look benign to the Project 1
detectors, twice: with the textbook attack that edits any feature freely, and with an attack
restricted to what a real sender can do. **The gap between those two evasion rates is the
result.** It backs the research-proposal claim and the interview answer to: *why is a
gradient-based evasion attack on an XGBoost IDS unrealistic, and what is actually mutable in a
CICIDS2017 flow?*

The owner is new to this area, so every number must be defensible and every assumption written
down. Code comments and the generated report explain the why in plain language.

## 2. Goals, non-goals, anti-goals

**Goals**
1. A function that turns (original flow, attacker actions) into a new, internally consistent
   76-feature vector.
2. Three rungs of attack on the same flows: unconstrained, mask-only, action-space.
3. Evasion rate per model, attack family, rung and budget, as mean ± std over seeds 0–2.
4. A saved record of the winning actions per flow, so a later project can replay them as packets.
5. `results/EVASION.md` with tables, figures and a plain-language reading guide.

**Non-goals (later projects)**
- Packet-level work: Scapy, pcaps, re-extraction with CICFlowMeter (the "option 2 / option 3" follow-ups).
- Defences, including adversarial training (Project 3).
- The original CICIDS2017 release, the multiclass models, the held-out-DoS models.
- New dependencies for attacks (no ART); GPU.

**Anti-goals: these make the project a failure even if the code runs**
- A constrained attack so weak that low evasion could be blamed on the attack rather than the
  constraints. Section 7 lists the checks that guard against this.
- Any action-space output that breaks a feature identity in section 5.4.
- Selecting anything (thresholds, attack settings) on the flows the results are reported on.
- Retraining or modifying any Project 1 model.

## 3. Constraints

- Same repo and package (`idsbase`), Python 3.12, uv, CPU only, config-driven scripts, pytest
  TDD, ruff, line length 100. Follow Project 1's patterns (atomic output dirs, provenance in a
  meta file, resume without `--overwrite`).
- Reuse, do not copy: `Paths`, `load_split`, `training._load_arrays`, `MLPModel`, `XGBModel`,
  the RF model class, `eval.aggregate._thresholds` (promote it to a public name).
- Inputs already on disk: `data/processed/corrected.parquet`, `data/splits/corrected/main`,
  and `results/runs/corrected_binary_main_{mlp,xgb,rf}__seed{0,1,2}/`.
- The full experiment should finish in a few hours on the owner's 14-thread CPU.

## 4. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Attack the 76 features, repair to a valid flow after each step | Simple, but repair fights the attack; weak attacks make the result arguable |
| B | Off-the-shelf ART attacks, repair at the end | Least code, but ART cannot keep features mutually consistent; constrained numbers come out artificially low |
| **C** | **Attack the attacker's actions; a function maps actions to features** | **Chosen by the owner.** Valid by construction, strongest valid attack, and the actions are packet edits a later project can replay. Cost: some features can only be approximated from per-flow summaries |

## 5. The action model

### 5.1 Threat model

- **Goal:** a flow the detector flags (score ≥ threshold) is changed so its score falls below
  the threshold, while remaining the same attack.
- **Knowledge:** the feature set and extractor are known. The MLP is attacked white-box
  (gradients). XGBoost and Random Forest are attacked (a) by transfer from the MLP and
  (b) score-based: the attacker may query the model's score, limited to a query budget.
- **Capability:** the attacker controls only the packets it sends (the *forward* direction),
  and can only **add**: padding bytes, delay, extra packets. Nothing can shrink or be removed.
  The responder's packets are not controlled.

### 5.2 Actions (the knobs)

| Knob | Meaning | Range |
|---|---|---|
| `p` | payload bytes added to every forward packet that already carries payload | integer ≥ 0 |
| `d` | microseconds added to every gap between consecutive forward packets | integer ≥ 0 |
| `k` | extra forward data packets appended after the last forward packet | integer ≥ 0 |
| `q` | payload size in bytes of each extra packet | integer, 1 … 1460 |

Uniform actions (same `p` on every data packet, same `d` on every gap) are a stated limit:
with only per-flow summaries, non-uniform edits cannot be mapped to features exactly.

### 5.3 Budget

A budget level ε ∈ {0.1, 0.5, 2.0} bounds the overhead the attacker accepts, per flow:

- bytes: `n_data·p + k·q ≤ ε · max(fwd_bytes, 64·n_fwd)`
- time: added duration `≤ ε · max(flow_duration, 1000 µs)`
- packets: `k ≤ ceil(ε · n_fwd)`

Always-on physical limits, independent of ε:
- padded packet size: `fwd_packet_length_max + p ≤ max(fwd_packet_length_max, 1460)`
- new `flow_duration ≤ 119,999,999 µs` (the extractor's 120 s flow timeout; beyond it the flow splits)

The floors (`64·n_fwd`, `1000 µs`) exist because PortScan flows have zero payload and near-zero
duration; they are this design's call, not the owner's, and are config values.

### 5.4 Mapping actions to features

Notation: `nf, nb` = forward/backward packet counts; `bf, bb` = forward/backward payload bytes;
`na` = `fwd_act_data_pkts`; `g = fwd_iat_mean` after delay.

These identities were verified on every corrected attack test row (match rate 1.000) and are the
contract the mapping must preserve (enforced by tests):

- `fwd_packet_length_mean = bf/nf`; same for backward; `fwd/bwd_segment_size_avg` equal those means
- `packet_length_mean = average_packet_size = (bf+bb)/(nf+nb)`
- `packet_length_variance = packet_length_std²`; `packet_length_std` is the **sample** std of
  all packets, exactly recoverable from the two directions' counts, means and sample stds
- `packet_length_max/min` = max/min over the two directions
- `flow_bytes_s = (bf+bb)/duration·10⁶`; `flow_packets_s`, `fwd_packets_s`, `bwd_packets_s` likewise
- `flow_iat_mean = duration/(nf+nb−1)`; `fwd_iat_mean = fwd_iat_total/(nf−1)`
- `down_up_ratio = nb/nf`

**How each action moves the forward summaries (exact):**

- *Padding `p`*: forward packets without payload have length 0, so all of `bf` and all of the
  forward sum of squares sit in the `na` data packets. New `bf = bf + na·p`; new sum of squares
  `= SS + 2p·bf + na·p²` where `SS = (nf−1)·std² + nf·mean²`. `max += p`. `min += p` only if
  `na = nf`, else unchanged. If `na = 0`, padding has no effect.
- *Delay `d`*: `fwd_iat_total += (nf−1)·d`; `fwd_iat_mean, max, min += d`; `fwd_iat_std`
  unchanged. `flow_duration += (nf−1)·d`. If `nf = 1`, delay has no effect. The delay is inserted just
  before each forward packet after the first; reply packets keep their offset from the forward
  packet they follow.
- *Extra packets `k, q`*: appended after the last forward packet, each one gap `g` after the
  previous. `nf += k`, `na += k`, `bf += k·q`, `SS += k·q²`, forward `max = max(max, q)`,
  `min = min(min, q)` (when `na < nf` the minimum is already 0, so this changes nothing). `fwd_iat_total += k·g`, mean unchanged,
  `fwd_iat_std` recomputed exactly from sums, `flow_duration += k·g`. If `nf = 1` (no gap
  exists), `g = 1000 µs`. `fwd_header_length += k·fwd_seg_size_min`; `ack_flag_count += k`,
  `psh_flag_count += k`, `fwd_psh_flags += k`.
- Order of application: padding, then delay, then extra packets.

Everything listed in the identities is then recomputed from the new `nf, bf, SS, duration`.

**Feature classes (all 76):**

- **Recomputed exactly (30):** `total_fwd_packet`, `total_length_of_fwd_packet`,
  `fwd_act_data_pkts`, `fwd_packet_length_{max,mean,min,std}`, `fwd_segment_size_avg`,
  `packet_length_{max,mean,min,std,variance}`, `average_packet_size`, `flow_duration`,
  `flow_bytes_s`, `flow_packets_s`, `fwd_packets_s`, `bwd_packets_s`, `flow_iat_mean`,
  `fwd_iat_{total,mean,max,min,std}`, `down_up_ratio`, `fwd_header_length`, `ack_flag_count`,
  `psh_flag_count`, `fwd_psh_flags`.
- **Fixed, unaffected by the actions (19):** `bwd_packet_length_{max,mean,min,std}`,
  `bwd_segment_size_avg`, `total_bwd_packets`, `total_length_of_bwd_packet`,
  `bwd_header_length`, `fwd_init_win_bytes`, `bwd_init_win_bytes`, `fwd_seg_size_min`,
  `syn_flag_count`, `fin_flag_count`, `rst_flag_count`, `urg_flag_count`, `cwr_flag_count`,
  `ece_flag_count`, `fwd_urg_flags`, `bwd_urg_flags`.
- **Fixed, with `bwd_psh_flags` (1)** — responder-side, unaffected.
- **Approximated (26):** cannot be derived from per-flow summaries:
  `flow_iat_{max,min,std}`, `bwd_iat_{total,mean,max,min,std}`, `active_{max,mean,min,std}`,
  `idle_{max,mean,min,std}`, the six bulk features, the four `subflow_*` features.

**Rule for the approximated features — two variants, both reported:**

- `hold` (headline): every approximated feature keeps its original value, except for the
  ordering clamps below.
- `stretch` (sensitivity): timing features that plausibly lengthen do so: `flow_iat_max += d`,
  and, when `nb > 1` (a backward gap exists), `bwd_iat_total += (nf−1)·d` with `bwd_iat_mean`
  recomputed and `bwd_iat_max += d`.
  Everything else in the class is held.

**Ordering clamps (both variants).** Holding a feature must never create an impossible flow, so
after the mapping: `flow_iat_max = max(flow_iat_max, new flow_iat_mean)`. The
tests assert these inequalities on every output, alongside the equalities above:
`min ≤ mean ≤ max` within each of the forward-length, all-packet-length, forward-IAT and
flow-IAT groups; `flow_iat_max ≤ flow_duration`; `fwd_iat_max ≤ flow_duration`; `fwd_iat_total ≤ flow_duration`;
all counts, sizes and durations ≥ 0. An output that fails any of them is a bug, not an evasion. (An earlier draft also required
`fwd_iat_max ≤ flow_iat_max`. That is not a property of real flows: one forward gap usually spans
several reply packets, and about half of the real attack rows have `fwd_iat_max > flow_iat_max`.
It was removed during implementation.)

If headline conclusions differ between the two variants, the report says so prominently. The
ignored side effects (responder ACKs for extra packets, bulk and subflow changes, active/idle
changes) are listed in the report as limits that the packet-level follow-up will test.

**Implementation requirements**
- One implementation in PyTorch, differentiable in `p, d, k, q` (treated as continuous during
  optimisation), with a NumPy wrapper. No second NumPy implementation.
- Zero actions must return the original vector **exactly** (compute as original + delta, or
  assert and pass through). This holds for every feature, including approximated ones.
- Vectorised over flows.

## 6. The three rungs

All rungs attack the same flows and report evasion at the same thresholds.

- **R0 — unconstrained (the textbook number).** PGD on the MLP in its input space (after
  `LogStandardiser`), L∞ radius ρ ∈ {0.1, 0.5, 2.0} standardised units, every feature free.
- **R1 — mask-only.** As R0, but only the 30 "recomputed" features may change. No consistency
  between features. This is what much of the literature calls "constraint-aware". Direction rule:
  - *up-only* (may not go below the original): `total_fwd_packet`,
    `total_length_of_fwd_packet`, `fwd_act_data_pkts`, `fwd_packet_length_max`,
    `packet_length_max`, `flow_duration`, `fwd_iat_total`, `fwd_iat_max`, `fwd_header_length`,
    `ack_flag_count`, `psh_flag_count`, `fwd_psh_flags`;
  - *free in both directions*: the remaining 18 (means, mins, stds, variance, rates, ratios),
    because adding packets can move them either way.
- **Turning R0/R1 results back into raw features:** invert the transform, then clip each feature
  to its training-set `[min, max]` (the standard box constraint). No rounding. R0 and R1 are
  allowed to be inconsistent flows; that is the point of the comparison.
- **R2 — action-space (this project's contribution).** Search over `(p, d, k, q)` within budget ε;
  features come from the section 5 mapping.
  - MLP: projected gradient descent on the knobs with random restarts, then round to integers.
  - XGBoost / RF: (a) transfer of the MLP's R2 result; (b) score-based search directly on the
    target: random sampling of the budget box followed by coordinate refinement, under a fixed
    query budget per flow.
  - The same score-based search is also run on the MLP, as a strength check on the gradient attack.

For the trees, R0/R1 are measured by transfer from the MLP, plus a score-based random search in
the same L∞ ball with the same query budget as R2(b).

**Success is always judged the same way:** apply the final integer actions (R2) or the final
feature vector (R0/R1) in raw feature space, call the target model's own `predict_scores`, and
compare with the threshold. Attack-internal losses never count.

**Bridging R0/R1 to R2.** They use different budgets (ρ vs ε). The report includes, for each ε,
the median L∞ and L2 size (MLP input space) of R2's successful and attempted perturbations, and
R0/R1 evasion at ρ equal to that median L∞. That gives one like-for-like row per ε.

## 7. Experiment design

- **Flows:** corrected main-split **test** rows from DoS Hulk, DoS GoldenEye, DoS slowloris,
  DoS Slowhttptest, DDoS, PortScan, FTP-Patator, SSH-Patator and Bot. Web attacks, Infiltration
  and Heartbleed are excluded (under 30 test rows each).
- **Eligibility:** detected by all three seed-0 models at the FPR ≤ 0.001 threshold (nearly all
  are). Sample up to 1,000 eligible flows per class with a fixed seed; use all if fewer.
- **Thresholds:** from each run's own validation predictions, as in Project 1. Attacks target
  the FPR ≤ 0.001 threshold (primary). Max-F1 results are read off the same final scores, with
  their own denominator (flows detected at max-F1), and labelled a lower bound because the
  attack was not aimed at that threshold.
- **Tuning sample:** up to 200 eligible flows per class from the corrected main-split
  **validation** rows, drawn with the same rule. Checks that compare evasion rates (section 7,
  check 3) pool all classes, since some classes have few validation rows.
- **Score-based search sample:** score-based attacks (R2(b) and the tree R0/R1 random search)
  run on a fixed 300-per-class subsample of the test sample; gradient and transfer attacks run
  on the full sample. The report states which sample each number uses.
- **If runtime exceeds a few hours, cut in this order:** queries per flow 2,000 → 500; `stretch`
  on seed 0 only; score-based subsample 300 → 100 per class. Mean ± std over seeds 0–2 is
  mandatory for the `hold` gradient and transfer results and for score-based R2 on XGBoost.
- **Seeds:** attacks are developed and their settings fixed on seed-0 models using eligible
  **validation** flows only. Final numbers use the test sample on model seeds 0, 1, 2 and are
  reported as mean ± std. A flow not detected by a given seed's model is excluded from that
  seed's denominator; the count is reported.
- **Metrics:** evasion rate (share of attacked flows scoring below threshold), per model ×
  class × rung × budget × approximation variant; median overhead actually used by successful
  evasions (bytes, time, packets); which knob did the work (share of successes with each knob
  non-zero).
- **Attack-strength checks (guard the first anti-goal):**
  1. With an effectively unlimited budget, R2 on the MLP must not be weaker than its ε = 2.0 result.
  2. On the MLP, gradient R2 and score-based R2 are both reported; the stronger defines the headline.
  3. PGD step count and restarts are doubled once on validation flows; if evasion rises by more
     than 2 points, the larger setting is used.
  4. Evasion is monotone non-decreasing in ε and ρ (tested).

## 8. Outputs

- `results/evasion/<run-name>/`: per-flow parquet with `row_id`, class, model seed, rung,
  budget, variant, `p, d, k, q` (R2), score before and after, success, overhead; plus a meta
  file with provenance (git commit, config, model run hashes).
- `results/tables/evasion_*.csv|md`, `results/figures/evasion/*.png`, `results/EVASION.md`.
- Figures (reusing the Project 1 insight style): evasion rate vs budget per model with one line
  per rung; per-class heatmap of R2 evasion; knob usage; R0 vs R1 vs R2 at matched perturbation
  size. The owner has not specified figures; these are the design's call.
- README section on how to run it.

## 9. Housekeeping carried over from Project 1 (first task)

- Fix the doc drift: the Project 1 spec (line 65) and plan still describe a per-column log
  transform; the code applies signed-log1p to every column.
- Format `tests/test_manifest.py` and `tests/test_training.py`.
- Add `run_all.log` to `.gitignore`.

## 10. Left to the builder

Module and file layout inside `src/idsbase/evasion/`, config schema, PGD step sizes and restart
counts (within the checks of section 7), the query budget (default 2,000 per flow unless
runtime forces less), exact figure layout, and how runs are parallelised.

## 11. Calls made by the designer, not the owner

Owner decided: feature-level constraints now with packet-level later, attack only, approach C.
Everything else here is the designer's proposal: corrected data only; binary models; the nine
classes; eligibility and sampling; the four knobs and uniform actions; budget levels and floors;
the `hold`/`stretch` rule and ordering clamps; the three rungs, R1's direction rule, the
box-clip inverse and the bridging table; sample sizes and the runtime cut order; no ART; figures.
