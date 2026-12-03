# Adversarial Robustness of ML-Based Network Intrusion Detection

How easily can a real attacker slip past a machine-learning intrusion detector? Textbook
adversarial attacks say "almost always". This project measures how much of that survives when
the attacker can only change their own traffic in ways that actually exist on a network:
padding packets, delaying them and adding extra ones.

The detectors are XGBoost, Random Forest and an MLP, trained on CICIDS2017 and on its 2022
corrected release. Everything is seeded, tested and regenerated from saved runs.

## Key results

**Textbook attacks greatly overstate the threat to tree models; the neural network stays
vulnerable.** Share of detected attack flows that evade the detector, at the largest attack
budget (alert threshold set for at most 0.1% false alarms, mean of 3 model seeds):

| Detector | R0: edit any feature (textbook) | R1: edit attacker-side features only | R2: realistic attacker |
|---|---|---|---|
| XGBoost | 100.0% | 26.6% | **2.6%** |
| Random Forest | 22.7% | 0.4% | **0.5%** |
| MLP | 99.9% | 99.8% | **68.8%** |

![Evasion at matched perturbation size](results/figures/evasion/04_bridge_matched_size.png)

R0/R1 and R2 budgets use different units, so the figure compares them at the *same* perturbation
size: the textbook attacker gets exactly as much room as the realistic one actually used. The
realistic attacker still evades far less often. Full report:
[results/EVASION.md](results/EVASION.md).

**Baseline findings** (Project 1, [results/REPORT.md](results/REPORT.md)):

- **Binary detection looks near-perfect:** PR-AUC ≥ 0.9996 for every model on both releases.
- **Corrected labels matter for naming the attack:** multiclass macro-F1 rises 7–10 points
  (XGBoost 0.86 → 0.95, Random Forest 0.87 → 0.93, MLP 0.51 → 0.61).
- **The MLP fails silently when the feature extractor changes:** trained on the original release
  and tested on the corrected one, PR-AUC drops to 0.10 (below the 0.165 chance level), while
  the trees keep 0.98.
- **Unseen attack families are mostly missed:** with all DoS attacks held out of training, at
  most 3% are caught at the max-F1 threshold. A looser threshold (0.1% false alarms) catches up
  to 85% (XGBoost, corrected release).

Seven explanatory figures, with how to read each, are in [results/INSIGHTS.md](results/INSIGHTS.md).

## The realistic attacker

A flow detector sees 76 summary numbers per connection, computed by CICFlowMeter. An attacker
controls only the packets they send (the *forward* direction), and every number must stay
consistent with every other. So instead of editing features, the attack chooses four actions:

| Knob | Meaning |
|---|---|
| `p` | padding bytes added to each forward data packet |
| `d` | delay added to each forward gap (microseconds) |
| `k` | number of extra forward packets |
| `q` | payload size of each extra packet (1–1460 bytes) |

A mapper recomputes the 30 features these actions determine exactly and holds the 20 they cannot
touch. The 26 it can only approximate are held in the headline and stretched in a sensitivity
check. Budgets ε ∈ {0.1, 0.5, 2.0} cap the added bytes and time at that multiple of the
flow's own size and duration, and the added packets at that share of its packet count. Physical
limits apply (a packet payload of at most 1460 bytes, flow timeout). Every adversarial flow is
checked against consistency rules before it is scored.

Three attack methods run on every model: a gradient attack (PGD) on the MLP, transfer of the MLP's
result to the trees, and a black-box, score-only random search (2,000 queries per flow). Attack
settings were tuned on validation flows only; nothing was chosen on test data.

## Repository layout

```
src/idsbase/            the package
  data/, models/, eval/   Project 1: loading, cleaning, splits, training, evaluation
  evasion/                Project 2: action mapper, budgets, attacks, runner, report
scripts/                command-line entry points (prepare, run_all, evade, reports)
configs/                experiment, model and evasion configs (YAML)
tests/                  pytest suite, including a packet-level flow simulator as an oracle
results/                committed reports, tables (csv + md) and figures
docs/                   design specs, plans and data notes
```

## Reproduce

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest -q          # 300+ tests, a few minutes
```

### Data

Raw CSVs go under `data/raw/` (git-ignored). Two sources:

1. **Original** CICIDS2017 "MachineLearningCSV" from the Canadian Institute for Cybersecurity:
   https://cicresearch.ca/CICDataset/CIC-IDS-2017/ (short sign-up form, then download
   `MachineLearningCSV.zip`, about 235 MB). Extract so the eight CSVs sit in
   `data/raw/original/MachineLearningCVE/`.
2. **Corrected** release (Liu et al., IEEE CNS 2022):
   https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip
   (328 MB, no form). Extract so the five CSVs (`monday.csv` … `friday.csv`) sit in
   `data/raw/corrected/`.

`scripts/download.py` fetches and unzips a URL and writes `manifest.json` (SHA-256 of every CSV,
checked before preparing and recorded in every run):

```
uv run python scripts/download.py --dataset corrected --url <zip url>
uv run python scripts/download.py --dataset original      # files placed by hand: writes/verifies the manifest
```

### Project 1: train and evaluate the detectors

```
# clean, label, deduplicate, write Parquet + splits (about 2 min each)
uv run python scripts/prepare.py --dataset original
uv run python scripts/prepare.py --dataset corrected
uv run python scripts/prepare.py --dataset corrected_attempted_benign

# 21 experiments x seeds 0,1,2 = 63 runs, cross-evaluation, report (about 11 h on a laptop CPU)
uv run python scripts/run_all.py
uv run python scripts/run_all.py --smoke     # quick end-to-end check on a small sample (about 1 min)
uv run python scripts/insights.py            # the 7 insight figures
```

`run_all.py` skips finished runs, so an interrupted run resumes by starting it again. Seed 0 runs
the hyper-parameter grid (chosen on validation); seeds 1 and 2 reuse its choice.

### Project 2: attack the detectors

Needs the Project 1 corrected binary models in `results/runs/`.

```
uv run python scripts/evade.py --config configs/evasion/smoke.yaml --stage all     # small check
uv run python scripts/evade.py --config configs/evasion/default.yaml --stage tune  # settings, validation flows
uv run python scripts/evade.py --config configs/evasion/default.yaml --stage final # about 1 h per seed on CPU
uv run python scripts/evasion_report.py --name default                            # tables, figures, EVASION.md
```

The final stage saves each seed as it finishes and resumes from the last finished seed. It
refuses to run on stale tuning or a failed attack-strength check.

## Rigour

- **Leakage guards, enforced in code and asserted at runtime:** disjoint train/validation/test
  rows; IP addresses, ports, timestamps and label metadata never used as inputs; the MLP's scaling
  fitted on training rows only; the held-out attack family absent from training and validation.
- **Deduplication before splitting**, so the same flow cannot sit in both training and test.
- **Thresholds and attack settings chosen on validation data only**; the test set is scored once.
- **Three model seeds** for every result, reported as mean ± std; differences within seed noise
  are labelled as such.
- **Attack-strength checks:** doubling the attack's iterations moves MLP evasion by about one
  point (66% → 68%), while removing the budget raises it as it should (67% → 75%). The low
  realistic rates come from the constraints, not from a weak search.

## Limitations

The attack works at the feature level through a model of the flow extractor; the evasive flows
have not yet been rebuilt as real packets and re-extracted. Actions are uniform across a flow's
packets, so a packet-by-packet attacker could do better. CICIDS2017 is a 2017 lab network with
scripted attacks. The full list is in [results/EVASION.md](results/EVASION.md#limits).

## License

Code: [MIT](LICENSE). The datasets are not included and remain under their providers' terms.

## Data credits

- I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, "Toward Generating a New Intrusion Detection
  Dataset and Intrusion Traffic Characterization", ICISSP 2018 (CICIDS2017).
- L. Liu, G. Engelen, T. Lynar, D. Essam and W. Joosen, "Error Prevalence in NIDS datasets: A Case
  Study on CIC-IDS-2017 and CSE-CIC-IDS-2018", IEEE CNS 2022 (corrected release).
