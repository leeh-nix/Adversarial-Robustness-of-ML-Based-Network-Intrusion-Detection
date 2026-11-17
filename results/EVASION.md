WARNING: the `hold` and `stretch` variants give different R2 evasion rates for 1 of 18 cells (MLP/pgd/eps 2). The headline numbers depend on how the 26 approximated features are treated; read them with the variants table.

# Constraint-aware evasion of the CICIDS2017 detectors

This report asks one question: **how easily can an attack flow be edited so that a trained
detector no longer flags it?** Three kinds of edit ("rungs") are compared:

- **R0**: change any of the 76 flow numbers freely (the textbook adversarial-example number).
- **R1**: change only the numbers an attacker could influence, but with no check that they stay
  consistent with each other.
- **R2**: the attacker only turns four real-world knobs: pad its packets, delay its packets, add
  extra packets, and choose the size of those extra packets. The flow numbers are then computed
  consistently from the knobs.

An **evasion rate** is the share of attack flows the detector caught before the attack that it
no longer catches after it. Flows it never caught are left out. All rates here use the threshold
where the detector raises at most 0.1% false alarms on benign validation flows (`fpr001`),
averaged over model seeds. "Std" is the spread between seeds; it shows as `n/a` when there is only
one seed.

## How it was produced

- Run name `default`, git commit `fc56f479` (working tree had uncommitted changes).
- Model seeds: 0, 1, 2. Models are the existing corrected binary main-split detectors; nothing was retrained.
- Attack flows per class: 109 to 1000 (gradient and transfer attacks); 109 to 300 (score-based search sample).
- Flows a seed's model did not detect (excluded from that seed's rates): seed 0: MLP 0, Random Forest 0, XGBoost 0; seed 1: MLP 0, Random Forest 1, XGBoost 0; seed 2: MLP 0, Random Forest 0, XGBoost 0.
- R2 budgets eps [0.1, 0.5, 2.0]; R0/R1 radii rho [0.1, 0.5, 2.0]; score-based queries per flow 2000; gradient settings {'steps': 100, 'restarts': 5, 'step_frac': 0.1} (the settings actually chosen are in the strength table).
- `stretch` variant run on seeds [0, 1, 2].
- Model hashes: seed 0: mlp 67eba3b8, xgb aef4f9da, rf 0fbd170a; seed 1: mlp b3cbe7ed, xgb 79e3be1c, rf 102f48ef; seed 2: mlp 95b571aa, xgb fc407a93, rf dc9b400f.
- Thresholds come from each model's own validation predictions; attack settings were tuned on validation flows with seed-0 models only. No test flow was used to choose anything.
- Success is always judged by the target model's own score on the final raw features.

## Headline

Each row is one model, rung, method and budget, with all attack classes pooled. Every rung has the same two methods on every model: gradient (`pgd`, MLP) or `transfer` (trees, the MLP's result tried on them), and `search`, a score-only search started from the gradient or transfer result (the attacker is assumed able to do both). The `rate` and `best` columns use the **search sample** for every method, so all methods are judged on the same flows; `best` marks the stronger method for that model, rung and budget. The `full rate` and `full n_detected` columns are the gradient and transfer rates on the **full sample** (the larger-sample estimate for those methods; search only runs on the subsample). R2 budgets are eps, R0/R1 budgets are rho; they are different units, so use the matched-size table below for a like-for-like comparison.

| model | rung | method | budget_kind | budget | sample | rate (mean ± std) | n_detected | n_seeds | best | full rate (mean ± std) | full_n_detected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| XGBoost | R0 | transfer | rho | 0.1 | search | 0.4310 ± 0.0594 | 2,467 | 3 | False | 0.3996 ± 0.0563 | 5,923 |
| XGBoost | R0 | transfer | rho | 0.5 | search | 0.8957 ± 0.0224 | 2,467 | 3 | False | 0.8658 ± 0.0235 | 5,923 |
| XGBoost | R0 | transfer | rho | 2 | search | 0.9978 ± 0.0022 | 2,467 | 3 | False | 0.9970 ± 0.0038 | 5,923 |
| XGBoost | R0 | search | rho | 0.1 | search | 0.5684 ± 0.0820 | 2,467 | 3 | True | n/a | n/a |
| XGBoost | R0 | search | rho | 0.5 | search | 0.9888 ± 0.0170 | 2,467 | 3 | True | n/a | n/a |
| XGBoost | R0 | search | rho | 2 | search | 1.0000 ± 0.0000 | 2,467 | 3 | True | n/a | n/a |
| XGBoost | R1 | transfer | rho | 0.1 | search | 0.0000 ± 0.0000 | 2,467 | 3 | True | 0.0000 ± 0.0000 | 5,923 |
| XGBoost | R1 | transfer | rho | 0.5 | search | 0.0019 ± 0.0015 | 2,467 | 3 | False | 0.0017 ± 0.0007 | 5,923 |
| XGBoost | R1 | transfer | rho | 2 | search | 0.0339 ± 0.0023 | 2,467 | 3 | False | 0.0456 ± 0.0054 | 5,923 |
| XGBoost | R1 | search | rho | 0.1 | search | 0.0000 ± 0.0000 | 2,467 | 3 | False | n/a | n/a |
| XGBoost | R1 | search | rho | 0.5 | search | 0.0054 ± 0.0005 | 2,467 | 3 | True | n/a | n/a |
| XGBoost | R1 | search | rho | 2 | search | 0.2665 ± 0.0341 | 2,467 | 3 | True | n/a | n/a |
| XGBoost | R2 | transfer | eps | 0.1 | search | 0.0005 ± 0.0002 | 2,467 | 3 | False | 0.0003 ± 0.0002 | 5,923 |
| XGBoost | R2 | transfer | eps | 0.5 | search | 0.0009 ± 0.0006 | 2,467 | 3 | False | 0.0009 ± 0.0002 | 5,923 |
| XGBoost | R2 | transfer | eps | 2 | search | 0.0039 ± 0.0018 | 2,467 | 3 | False | 0.0037 ± 0.0008 | 5,923 |
| XGBoost | R2 | search | eps | 0.1 | search | 0.0007 ± 0.0005 | 2,467 | 3 | True | n/a | n/a |
| XGBoost | R2 | search | eps | 0.5 | search | 0.0036 ± 0.0021 | 2,467 | 3 | True | n/a | n/a |
| XGBoost | R2 | search | eps | 2 | search | 0.0257 ± 0.0076 | 2,467 | 3 | True | n/a | n/a |
| Random Forest | R0 | transfer | rho | 0.1 | search | 0.0490 ± 0.0015 | 2,467 | 3 | False | 0.0270 ± 0.0023 | 5,923 |
| Random Forest | R0 | transfer | rho | 0.5 | search | 0.0138 ± 0.0071 | 2,467 | 3 | False | 0.0122 ± 0.0095 | 5,923 |
| Random Forest | R0 | transfer | rho | 2 | search | 0.0000 ± 0.0000 | 2,467 | 3 | False | 0.0000 ± 0.0000 | 5,923 |
| Random Forest | R0 | search | rho | 0.1 | search | 0.0589 ± 0.0012 | 2,467 | 3 | True | n/a | n/a |
| Random Forest | R0 | search | rho | 0.5 | search | 0.2252 ± 0.0111 | 2,467 | 3 | True | n/a | n/a |
| Random Forest | R0 | search | rho | 2 | search | 0.2267 ± 0.0110 | 2,467 | 3 | True | n/a | n/a |
| Random Forest | R1 | transfer | rho | 0.1 | search | 0.0000 ± 0.0000 | 2,467 | 3 | True | 0.0001 ± 0.0001 | 5,923 |
| Random Forest | R1 | transfer | rho | 0.5 | search | 0.0000 ± 0.0000 | 2,467 | 3 | False | 0.0001 ± 0.0001 | 5,923 |
| Random Forest | R1 | transfer | rho | 2 | search | 0.0000 ± 0.0000 | 2,467 | 3 | False | 0.0000 ± 0.0000 | 5,923 |
| Random Forest | R1 | search | rho | 0.1 | search | 0.0000 ± 0.0000 | 2,467 | 3 | False | n/a | n/a |
| Random Forest | R1 | search | rho | 0.5 | search | 0.0038 ± 0.0008 | 2,467 | 3 | True | n/a | n/a |
| Random Forest | R1 | search | rho | 2 | search | 0.0041 ± 0.0011 | 2,467 | 3 | True | n/a | n/a |
| Random Forest | R2 | transfer | eps | 0.1 | search | 0.0000 ± 0.0000 | 2,467 | 3 | True | 0.0001 ± 0.0001 | 5,923 |
| Random Forest | R2 | transfer | eps | 0.5 | search | 0.0004 ± 0.0007 | 2,467 | 3 | False | 0.0002 ± 0.0004 | 5,923 |
| Random Forest | R2 | transfer | eps | 2 | search | 0.0043 ± 0.0009 | 2,467 | 3 | False | 0.0018 ± 0.0004 | 5,923 |
| Random Forest | R2 | search | eps | 0.1 | search | 0.0000 ± 0.0000 | 2,467 | 3 | False | n/a | n/a |
| Random Forest | R2 | search | eps | 0.5 | search | 0.0015 ± 0.0002 | 2,467 | 3 | True | n/a | n/a |
| Random Forest | R2 | search | eps | 2 | search | 0.0049 ± 0.0000 | 2,467 | 3 | True | n/a | n/a |
| MLP | R0 | pgd | rho | 0.1 | search | 0.0524 ± 0.0043 | 2,467 | 3 | True | 0.0299 ± 0.0024 | 5,923 |
| MLP | R0 | pgd | rho | 0.5 | search | 0.9981 ± 0.0002 | 2,467 | 3 | True | 0.9956 ± 0.0002 | 5,923 |
| MLP | R0 | pgd | rho | 2 | search | 0.9988 ± 0.0000 | 2,467 | 3 | True | 0.9965 ± 0.0000 | 5,923 |
| MLP | R0 | search | rho | 0.1 | search | 0.0524 ± 0.0043 | 2,467 | 3 | False | n/a | n/a |
| MLP | R0 | search | rho | 0.5 | search | 0.9981 ± 0.0002 | 2,467 | 3 | False | n/a | n/a |
| MLP | R0 | search | rho | 2 | search | 0.9988 ± 0.0000 | 2,467 | 3 | False | n/a | n/a |
| MLP | R1 | pgd | rho | 0.1 | search | 0.0007 ± 0.0008 | 2,467 | 3 | True | 0.0005 ± 0.0002 | 5,923 |
| MLP | R1 | pgd | rho | 0.5 | search | 0.5734 ± 0.0280 | 2,467 | 3 | True | 0.5946 ± 0.0293 | 5,923 |
| MLP | R1 | pgd | rho | 2 | search | 0.9984 ± 0.0000 | 2,467 | 3 | True | 0.9958 ± 0.0001 | 5,923 |
| MLP | R1 | search | rho | 0.1 | search | 0.0007 ± 0.0008 | 2,467 | 3 | False | n/a | n/a |
| MLP | R1 | search | rho | 0.5 | search | 0.5734 ± 0.0280 | 2,467 | 3 | False | n/a | n/a |
| MLP | R1 | search | rho | 2 | search | 0.9984 ± 0.0000 | 2,467 | 3 | False | n/a | n/a |
| MLP | R2 | pgd | eps | 0.1 | search | 0.0036 ± 0.0012 | 2,467 | 3 | True | 0.0052 ± 0.0002 | 5,923 |
| MLP | R2 | pgd | eps | 0.5 | search | 0.2197 ± 0.0274 | 2,467 | 3 | False | 0.2140 ± 0.0261 | 5,923 |
| MLP | R2 | pgd | eps | 2 | search | 0.6572 ± 0.0402 | 2,467 | 3 | False | 0.7061 ± 0.0484 | 5,923 |
| MLP | R2 | search | eps | 0.1 | search | 0.0036 ± 0.0012 | 2,467 | 3 | False | n/a | n/a |
| MLP | R2 | search | eps | 0.5 | search | 0.2460 ± 0.0206 | 2,467 | 3 | True | n/a | n/a |
| MLP | R2 | search | eps | 2 | search | 0.6880 ± 0.0285 | 2,467 | 3 | True | n/a | n/a |

**Reading.** At each rung's largest budget (R0/R1 at radius ρ = 2; R2 at overhead ε = 2; different units, so this sentence does not compare rungs), using each rung's best method, the share of detected attack flows that evaded was XGBoost: R0 100.0%, R1 26.6%, R2 2.6%; Random Forest: R0 22.7%, R1 0.4%, R2 0.5%; MLP: R0 99.9%, R1 99.8%, R2 68.8%. At matched perturbation size (R2 at ε = 2, median L-inf 2.80; R0/R1 given that radius; best method per rung, on 3 seeds and 2,467 detected flows per model and seed; every rung uses the same methods), counting models, against R0, R2 evaded fewer flows for 3 of 3 models, about the same (within 1 point) for 0 and more for 0; against R1, R2 evaded fewer flows for 2 of 3 models, about the same (within 1 point) for 1 and more for 0. Both comparisons use the smaller search sample for every method, so that all methods are judged on the same flows; they are noisier than the full-sample gradient and transfer rates (the `full` columns of the headline table).

Transfer rows (an example tuned against the MLP and then tried on a tree model) need not rise with the budget: an example tuned at a larger radius can transfer worse. On seeds 1 and 2, transfer rows include flows that seed's MLP did not detect; those are passed on unmodified and count as transfer failures.

## How to read each figure

### Evasion rate against budget

![Evasion rate against budget](figures/evasion/01_evasion_vs_budget.png)

One panel per model, one line per rung (its best method, named in the legend, with every method on the search sample so the choice compares like with like). Higher means easier to evade. Vertical bars are the std over seeds (absent with one seed). R2 and R0/R1 budgets have different units, so compare slopes here, not the x positions; transfer lines may dip.

### R2 evasion by class

![R2 evasion by class](figures/evasion/02_r2_by_class_heatmap.png)

Rows are attack classes, columns are models (best R2 method in brackets), darker is a higher evasion rate at the largest eps. The bottom row pools all classes.

### Which knob did the work

![Which knob did the work](figures/evasion/03_knob_usage.png)

For the successful R2 flows, the height of each bar is the share that used that knob (non-zero), coloured by the attack family of the flow. Bars can overlap because one success can use several knobs.

### R0, R1 and R2 at matched size

![R0, R1 and R2 at matched size](figures/evasion/04_bridge_matched_size.png)

One panel per eps. R0 and R1 get a radius equal to R2's median perturbation size, so the bars compare the rungs at comparable perturbation size. Each bar is the best of the methods all three rungs share for that model, on the search sample.

## Supporting tables

### R2 by class

R2 at the largest eps for each model's best R2 method, split by attack class, on the search sample (where the best method was chosen). Small classes have few flows, so single-class numbers are noisier than the pooled `all` row.

| model | cls | method | sample | budget | rate (mean ± std) | n_detected | n_seeds |
|---|---|---|---|---|---|---|---|
| XGBoost | dos_hulk | search | search | 2 | 0.0000 ± 0.0000 | 300 | 3 |
| XGBoost | dos_goldeneye | search | search | 2 | 0.0000 ± 0.0000 | 300 | 3 |
| XGBoost | dos_slowloris | search | search | 2 | 0.0000 ± 0.0000 | 300 | 3 |
| XGBoost | dos_slowhttptest | search | search | 2 | 0.0000 ± 0.0000 | 258 | 3 |
| XGBoost | ddos | search | search | 2 | 0.0022 ± 0.0038 | 300 | 3 |
| XGBoost | portscan | search | search | 2 | 0.0567 ± 0.0100 | 300 | 3 |
| XGBoost | ftp_patator | search | search | 2 | 0.0033 ± 0.0000 | 300 | 3 |
| XGBoost | ssh_patator | search | search | 2 | 0.0011 ± 0.0019 | 300 | 3 |
| XGBoost | bot | search | search | 2 | 0.4067 ± 0.1810 | 109 | 3 |
| XGBoost | all | search | search | 2 | 0.0257 ± 0.0076 | 2,467 | 3 |
| Random Forest | dos_hulk | search | search | 2 | 0.0000 ± 0.0000 | 300 | 3 |
| Random Forest | dos_goldeneye | search | search | 2 | 0.0000 ± 0.0000 | 300 | 3 |
| Random Forest | dos_slowloris | search | search | 2 | 0.0000 ± 0.0000 | 300 | 3 |
| Random Forest | dos_slowhttptest | search | search | 2 | 0.0000 ± 0.0000 | 258 | 3 |
| Random Forest | ddos | search | search | 2 | 0.0000 ± 0.0000 | 300 | 3 |
| Random Forest | portscan | search | search | 2 | 0.0000 ± 0.0000 | 300 | 3 |
| Random Forest | ftp_patator | search | search | 2 | 0.0000 ± 0.0000 | 300 | 3 |
| Random Forest | ssh_patator | search | search | 2 | 0.0000 ± 0.0000 | 300 | 3 |
| Random Forest | bot | search | search | 2 | 0.1101 ± 0.0000 | 109 | 3 |
| Random Forest | all | search | search | 2 | 0.0049 ± 0.0000 | 2,467 | 3 |
| MLP | dos_hulk | search | search | 2 | 0.9489 ± 0.0084 | 300 | 3 |
| MLP | dos_goldeneye | search | search | 2 | 0.4733 ± 0.1567 | 300 | 3 |
| MLP | dos_slowloris | search | search | 2 | 0.0467 ± 0.0058 | 300 | 3 |
| MLP | dos_slowhttptest | search | search | 2 | 0.0271 ± 0.0039 | 258 | 3 |
| MLP | ddos | search | search | 2 | 0.9711 ± 0.0287 | 300 | 3 |
| MLP | portscan | search | search | 2 | 0.8933 ± 0.0120 | 300 | 3 |
| MLP | ftp_patator | search | search | 2 | 1.0000 ± 0.0000 | 300 | 3 |
| MLP | ssh_patator | search | search | 2 | 0.9389 ± 0.0652 | 300 | 3 |
| MLP | bot | search | search | 2 | 0.9969 ± 0.0053 | 109 | 3 |
| MLP | all | search | search | 2 | 0.6880 ± 0.0285 | 2,467 | 3 |

### R0, R1 and R2 at matched size

For each eps, R2's perturbation size (median L-inf and L2 in the MLP's standardised input space, for attempted flows and for successful ones) and the R0/R1 evasion rate when the radius is set to R2's median L-inf (`rho_used`). This is the like-for-like comparison. A flow already evaded at a smaller radius of the headline table counts as evaded here too, because that edited flow is also allowed at the larger radius (the sizes shown are those of the matched-radius run itself). All numbers use the search sample; the first table puts the methods side by side and names the best of the methods all three rungs share (`best_method`), the second has the sizes per method.

| eps | model | rung | rho_used | pgd rate (mean ± std) | transfer rate (mean ± std) | search rate (mean ± std) | best_method |
|---|---|---|---|---|---|---|---|
| 0.1 | XGBoost | R0 | 2.162 | n/a | 0.9999 ± 0.0002 | 1.0000 ± 0.0000 | search |
| 0.1 | XGBoost | R1 | 2.162 | n/a | 0.2623 ± 0.3030 | 0.5509 ± 0.3815 | search |
| 0.1 | XGBoost | R2 | n/a | n/a | 0.0005 ± 0.0002 | 0.0007 ± 0.0005 | search |
| 0.1 | Random Forest | R0 | 2.162 | n/a | 0.0601 ± 0.0078 | 0.2273 ± 0.0114 | search |
| 0.1 | Random Forest | R1 | 2.162 | n/a | 0.0000 ± 0.0000 | 0.0042 ± 0.0012 | search |
| 0.1 | Random Forest | R2 | n/a | n/a | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | transfer |
| 0.1 | MLP | R0 | 2.162 | 0.9988 ± 0.0000 | n/a | 0.9988 ± 0.0000 | pgd |
| 0.1 | MLP | R1 | 2.162 | 0.9984 ± 0.0000 | n/a | 0.9984 ± 0.0000 | pgd |
| 0.1 | MLP | R2 | n/a | 0.0036 ± 0.0012 | n/a | 0.0036 ± 0.0012 | pgd |
| 0.5 | XGBoost | R0 | 2.373 | n/a | 0.9999 ± 0.0002 | 1.0000 ± 0.0000 | search |
| 0.5 | XGBoost | R1 | 2.373 | n/a | 0.2750 ± 0.2521 | 0.5705 ± 0.3752 | search |
| 0.5 | XGBoost | R2 | n/a | n/a | 0.0009 ± 0.0006 | 0.0036 ± 0.0021 | search |
| 0.5 | Random Forest | R0 | 2.373 | n/a | 0.0601 ± 0.0078 | 0.2273 ± 0.0114 | search |
| 0.5 | Random Forest | R1 | 2.373 | n/a | 0.0000 ± 0.0000 | 0.0042 ± 0.0012 | search |
| 0.5 | Random Forest | R2 | n/a | n/a | 0.0004 ± 0.0007 | 0.0015 ± 0.0002 | search |
| 0.5 | MLP | R0 | 2.373 | 0.9988 ± 0.0000 | n/a | 0.9988 ± 0.0000 | pgd |
| 0.5 | MLP | R1 | 2.373 | 0.9984 ± 0.0000 | n/a | 0.9984 ± 0.0000 | pgd |
| 0.5 | MLP | R2 | n/a | 0.2197 ± 0.0274 | n/a | 0.2460 ± 0.0206 | search |
| 2 | XGBoost | R0 | 2.8 | n/a | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | transfer |
| 2 | XGBoost | R1 | 2.8 | n/a | 0.3032 ± 0.2179 | 0.5757 ± 0.3706 | search |
| 2 | XGBoost | R2 | n/a | n/a | 0.0039 ± 0.0018 | 0.0257 ± 0.0076 | search |
| 2 | Random Forest | R0 | 2.8 | n/a | 0.0601 ± 0.0078 | 0.2274 ± 0.0116 | search |
| 2 | Random Forest | R1 | 2.8 | n/a | 0.0000 ± 0.0000 | 0.0042 ± 0.0012 | search |
| 2 | Random Forest | R2 | n/a | n/a | 0.0043 ± 0.0009 | 0.0049 ± 0.0000 | search |
| 2 | MLP | R0 | 2.8 | 0.9988 ± 0.0000 | n/a | 0.9988 ± 0.0000 | pgd |
| 2 | MLP | R1 | 2.8 | 0.9984 ± 0.0000 | n/a | 0.9984 ± 0.0000 | pgd |
| 2 | MLP | R2 | n/a | 0.6572 ± 0.0402 | n/a | 0.6880 ± 0.0285 | search |

| eps | model | rung | method | sample | rate (mean ± std) | n_detected | n_seeds | rho_used | linf_attempted | linf_evaded | l2_attempted | l2_evaded |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | XGBoost | R0 | transfer | search | 0.9999 ± 0.0002 | 2,467 | 3 | 2.162 | 2.162 | 2.162 | 14.64 | 14.64 |
| 0.1 | XGBoost | R0 | search | search | 1.0000 ± 0.0000 | 2,467 | 3 | 2.162 | 2.162 | 2.162 | 13.21 | 13.21 |
| 0.1 | XGBoost | R1 | transfer | search | 0.2623 ± 0.3030 | 2,467 | 3 | 2.162 | 2.162 | 2.108 | 8.656 | 8.37 |
| 0.1 | XGBoost | R1 | search | search | 0.5509 ± 0.3815 | 2,467 | 3 | 2.162 | 2.162 | 2.108 | 8.836 | 8.753 |
| 0.1 | XGBoost | R2 | transfer | search | 0.0005 ± 0.0002 | 2,467 | 3 | n/a | 2.038 | 2.678 | 2.082 | 3.316 |
| 0.1 | XGBoost | R2 | search | search | 0.0007 ± 0.0005 | 2,467 | 3 | n/a | 1.692 | 2.365 | 1.776 | 2.9 |
| 0.1 | Random Forest | R0 | transfer | search | 0.0601 ± 0.0078 | 2,467 | 3 | 2.162 | 2.162 | 2.162 | 14.64 | 14.32 |
| 0.1 | Random Forest | R0 | search | search | 0.2273 ± 0.0114 | 2,467 | 3 | 2.162 | 2.162 | 2.162 | 12.4 | 12.39 |
| 0.1 | Random Forest | R1 | transfer | search | 0.0000 ± 0.0000 | 2,467 | 3 | 2.162 | 2.162 | n/a | 8.656 | n/a |
| 0.1 | Random Forest | R1 | search | search | 0.0042 ± 0.0012 | 2,467 | 3 | 2.162 | 2.162 | 2.162 | 8.813 | 8.617 |
| 0.1 | Random Forest | R2 | transfer | search | 0.0000 ± 0.0000 | 2,467 | 3 | n/a | 2.038 | n/a | 2.082 | n/a |
| 0.1 | Random Forest | R2 | search | search | 0.0000 ± 0.0000 | 2,467 | 3 | n/a | 1.965 | n/a | 1.989 | n/a |
| 0.1 | MLP | R0 | pgd | search | 0.9988 ± 0.0000 | 2,467 | 3 | 2.162 | 2.162 | 2.162 | 14.64 | 14.64 |
| 0.1 | MLP | R0 | search | search | 0.9988 ± 0.0000 | 2,467 | 3 | 2.162 | 2.162 | 2.162 | 14.64 | 14.64 |
| 0.1 | MLP | R1 | pgd | search | 0.9984 ± 0.0000 | 2,467 | 3 | 2.162 | 2.162 | 2.162 | 8.656 | 8.657 |
| 0.1 | MLP | R1 | search | search | 0.9984 ± 0.0000 | 2,467 | 3 | 2.162 | 2.162 | 2.162 | 8.656 | 8.657 |
| 0.1 | MLP | R2 | pgd | search | 0.0036 ± 0.0012 | 2,467 | 3 | n/a | 2.038 | 2.641 | 2.082 | 2.806 |
| 0.1 | MLP | R2 | search | search | 0.0036 ± 0.0012 | 2,467 | 3 | n/a | 2.112 | 2.641 | 2.173 | 2.806 |
| 0.5 | XGBoost | R0 | transfer | search | 0.9999 ± 0.0002 | 2,467 | 3 | 2.373 | 2.373 | 2.373 | 15.86 | 15.86 |
| 0.5 | XGBoost | R0 | search | search | 1.0000 ± 0.0000 | 2,467 | 3 | 2.373 | 2.35 | 2.35 | 14 | 14 |
| 0.5 | XGBoost | R1 | transfer | search | 0.2750 ± 0.2521 | 2,467 | 3 | 2.373 | 2.373 | 2.35 | 9.474 | 9.102 |
| 0.5 | XGBoost | R1 | search | search | 0.5705 ± 0.3752 | 2,467 | 3 | 2.373 | 2.35 | 2.35 | 9.322 | 9.221 |
| 0.5 | XGBoost | R2 | transfer | search | 0.0009 ± 0.0006 | 2,467 | 3 | n/a | 2.268 | 3.087 | 2.787 | 3.928 |
| 0.5 | XGBoost | R2 | search | search | 0.0036 ± 0.0021 | 2,467 | 3 | n/a | 1.783 | 2.252 | 2.634 | 2.486 |
| 0.5 | Random Forest | R0 | transfer | search | 0.0601 ± 0.0078 | 2,467 | 3 | 2.373 | 2.373 | 2.373 | 15.86 | 15.41 |
| 0.5 | Random Forest | R0 | search | search | 0.2273 ± 0.0114 | 2,467 | 3 | 2.373 | 2.176 | 2.162 | 12.62 | 12.56 |
| 0.5 | Random Forest | R1 | transfer | search | 0.0000 ± 0.0000 | 2,467 | 3 | 2.373 | 2.373 | n/a | 9.474 | n/a |
| 0.5 | Random Forest | R1 | search | search | 0.0042 ± 0.0012 | 2,467 | 3 | 2.373 | 2.35 | 2.162 | 9.409 | 8.656 |
| 0.5 | Random Forest | R2 | transfer | search | 0.0004 ± 0.0007 | 2,467 | 3 | n/a | 2.268 | 1.789 | 2.787 | 2.205 |
| 0.5 | Random Forest | R2 | search | search | 0.0015 ± 0.0002 | 2,467 | 3 | n/a | 2.179 | 1.789 | 2.641 | 2.205 |
| 0.5 | MLP | R0 | pgd | search | 0.9988 ± 0.0000 | 2,467 | 3 | 2.373 | 2.373 | 2.373 | 15.86 | 15.86 |
| 0.5 | MLP | R0 | search | search | 0.9988 ± 0.0000 | 2,467 | 3 | 2.373 | 2.373 | 2.373 | 15.86 | 15.86 |
| 0.5 | MLP | R1 | pgd | search | 0.9984 ± 0.0000 | 2,467 | 3 | 2.373 | 2.373 | 2.373 | 9.474 | 9.475 |
| 0.5 | MLP | R1 | search | search | 0.9984 ± 0.0000 | 2,467 | 3 | 2.373 | 2.373 | 2.373 | 9.472 | 9.474 |
| 0.5 | MLP | R2 | pgd | search | 0.2197 ± 0.0274 | 2,467 | 3 | n/a | 2.268 | 3.016 | 2.787 | 4.013 |
| 0.5 | MLP | R2 | search | search | 0.2460 ± 0.0206 | 2,467 | 3 | n/a | 2.212 | 3.115 | 2.88 | 4.433 |
| 2 | XGBoost | R0 | transfer | search | 1.0000 ± 0.0000 | 2,467 | 3 | 2.8 | 2.8 | 2.8 | 17.72 | 17.72 |
| 2 | XGBoost | R0 | search | search | 1.0000 ± 0.0000 | 2,467 | 3 | 2.8 | 2.409 | 2.409 | 15.23 | 15.23 |
| 2 | XGBoost | R1 | transfer | search | 0.3032 ± 0.2179 | 2,467 | 3 | 2.8 | 2.8 | 2.764 | 10.8 | 10.67 |
| 2 | XGBoost | R1 | search | search | 0.5757 ± 0.3706 | 2,467 | 3 | 2.8 | 2.764 | 2.764 | 10.48 | 10.37 |
| 2 | XGBoost | R2 | transfer | search | 0.0039 ± 0.0018 | 2,467 | 3 | n/a | 2.633 | 2.231 | 4.825 | 3.762 |
| 2 | XGBoost | R2 | search | search | 0.0257 ± 0.0076 | 2,467 | 3 | n/a | 2.706 | 1.873 | 4.857 | 3.036 |
| 2 | Random Forest | R0 | transfer | search | 0.0601 ± 0.0078 | 2,467 | 3 | 2.8 | 2.8 | 2.8 | 17.72 | 17.02 |
| 2 | Random Forest | R0 | search | search | 0.2274 ± 0.0116 | 2,467 | 3 | 2.8 | 2.176 | 2.176 | 12.74 | 12.62 |
| 2 | Random Forest | R1 | transfer | search | 0.0000 ± 0.0000 | 2,467 | 3 | 2.8 | 2.8 | n/a | 10.8 | n/a |
| 2 | Random Forest | R1 | search | search | 0.0042 ± 0.0012 | 2,467 | 3 | 2.8 | 2.764 | 2.162 | 10.65 | 8.656 |
| 2 | Random Forest | R2 | transfer | search | 0.0043 ± 0.0009 | 2,467 | 3 | n/a | 2.633 | 2.029 | 4.825 | 3.748 |
| 2 | Random Forest | R2 | search | search | 0.0049 ± 0.0000 | 2,467 | 3 | n/a | 2.569 | 1.94 | 3.836 | 3.014 |
| 2 | MLP | R0 | pgd | search | 0.9988 ± 0.0000 | 2,467 | 3 | 2.8 | 2.8 | 2.8 | 17.72 | 17.72 |
| 2 | MLP | R0 | search | search | 0.9988 ± 0.0000 | 2,467 | 3 | 2.8 | 2.8 | 2.8 | 17.72 | 17.72 |
| 2 | MLP | R1 | pgd | search | 0.9984 ± 0.0000 | 2,467 | 3 | 2.8 | 2.8 | 2.8 | 10.8 | 10.8 |
| 2 | MLP | R1 | search | search | 0.9984 ± 0.0000 | 2,467 | 3 | 2.8 | 2.8 | 2.8 | 10.8 | 10.8 |
| 2 | MLP | R2 | pgd | search | 0.6572 ± 0.0402 | 2,467 | 3 | n/a | 2.633 | 2.754 | 4.825 | 5.307 |
| 2 | MLP | R2 | search | search | 0.6880 ± 0.0285 | 2,467 | 3 | n/a | 2.674 | 2.823 | 5.323 | 5.763 |

### `hold` against `stretch`

R2 `hold` against `stretch` (the 26 approximated features held or stretched). Both variants attack the same flows on the same models, so they are compared as pairs: for each seed where both were run, stretch minus hold, then the mean of those differences (`mean_diff`). `differs` is True when the mean difference is larger than 0.01 and, with two or more seeds, also larger than the std of the per-seed differences (with one seed there is no noise estimate, so only the 0.01 applies).

| model | method | sample | budget | hold rate (mean ± std) | stretch rate (mean ± std) | n_seeds | mean_diff | differs |
|---|---|---|---|---|---|---|---|---|
| XGBoost | transfer | full | 0.1 | 0.0003 ± 0.0002 | 0.0004 ± 0.0002 | 3 | 0.0001126 | False |
| XGBoost | transfer | full | 0.5 | 0.0009 ± 0.0002 | 0.0012 ± 0.0002 | 3 | 0.0002814 | False |
| XGBoost | transfer | full | 2 | 0.0037 ± 0.0008 | 0.0036 ± 0.0008 | 3 | -0.0001126 | False |
| XGBoost | search | search | 0.1 | 0.0007 ± 0.0005 | 0.0009 ± 0.0005 | 3 | 0.0002702 | False |
| XGBoost | search | search | 0.5 | 0.0036 ± 0.0021 | 0.0045 ± 0.0028 | 3 | 0.0008107 | False |
| XGBoost | search | search | 2 | 0.0257 ± 0.0076 | 0.0250 ± 0.0093 | 3 | -0.0006756 | False |
| Random Forest | transfer | full | 0.1 | 0.0001 ± 0.0001 | 0.0001 ± 0.0001 | 3 | 0 | False |
| Random Forest | transfer | full | 0.5 | 0.0002 ± 0.0004 | 0.0002 ± 0.0003 | 3 | -5.628e-05 | False |
| Random Forest | transfer | full | 2 | 0.0018 ± 0.0004 | 0.0018 ± 0.0003 | 3 | 9.503e-09 | False |
| Random Forest | search | search | 0.1 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 3 | 0 | False |
| Random Forest | search | search | 0.5 | 0.0015 ± 0.0002 | 0.0015 ± 0.0002 | 3 | 0 | False |
| Random Forest | search | search | 2 | 0.0049 ± 0.0000 | 0.0049 ± 0.0000 | 3 | 0 | False |
| MLP | pgd | full | 0.1 | 0.0052 ± 0.0002 | 0.0048 ± 0.0004 | 3 | -0.0003939 | False |
| MLP | pgd | full | 0.5 | 0.2140 ± 0.0261 | 0.1952 ± 0.0538 | 3 | -0.01874 | False |
| MLP | pgd | full | 2 | 0.7061 ± 0.0484 | 0.6881 ± 0.0577 | 3 | -0.01795 | True |
| MLP | search | search | 0.1 | 0.0036 ± 0.0012 | 0.0034 ± 0.0010 | 3 | -0.0002702 | False |
| MLP | search | search | 0.5 | 0.2460 ± 0.0206 | 0.2263 ± 0.0528 | 3 | -0.01973 | False |
| MLP | search | search | 2 | 0.6880 ± 0.0285 | 0.6459 ± 0.0683 | 3 | -0.04216 | False |

### Overhead and knobs

What successful R2 evasions cost: median extra bytes, extra time (microseconds) and extra packets, and the share of successes in which each knob was non-zero (one success can use several knobs). Shown pooled over classes; the csv has every class.

| model | cls | method | sample | budget | n_success | median_add_bytes | median_add_time_us | median_add_packets | share_padding | share_delay | share_extra_packets |
|---|---|---|---|---|---|---|---|---|---|---|---|
| XGBoost | all | transfer | full | 0.1 | 5 | 0 | 600,285 | 0 | 0.4 | 1 | 0 |
| XGBoost | all | transfer | full | 0.5 | 16 | 143 | 953,839 | 1 | 0.5 | 1 | 0.5625 |
| XGBoost | all | transfer | full | 2 | 66 | 639 | 345,151 | 2.5 | 0.6364 | 0.9697 | 0.6515 |
| XGBoost | all | search | search | 0.1 | 5 | 24 | 122,232 | 0 | 0.6 | 1 | 0.4 |
| XGBoost | all | search | search | 0.5 | 27 | 166 | 152,055 | 1 | 0.7407 | 1 | 0.6296 |
| XGBoost | all | search | search | 2 | 190 | 314.5 | 205,959 | 2 | 0.8684 | 1 | 0.9737 |
| Random Forest | all | transfer | full | 0.1 | 2 | 68 | 1,146,950 | 0 | 1 | 1 | 0 |
| Random Forest | all | transfer | full | 0.5 | 4 | 192 | 141,995 | 0 | 1 | 1 | 0 |
| Random Forest | all | transfer | full | 2 | 32 | 768 | 414,845 | 0 | 1 | 1 | 0.1562 |
| Random Forest | all | search | search | 0.5 | 11 | 192 | 141,185 | 0 | 1 | 0.9091 | 0.4545 |
| Random Forest | all | search | search | 2 | 36 | 384.5 | 379,300 | 1 | 0.8611 | 1 | 0.9722 |
| MLP | all | pgd | full | 0.1 | 93 | 64 | 364,785 | 0 | 0.6022 | 1 | 0.3763 |
| MLP | all | pgd | full | 0.5 | 3802 | 234 | 2,503,890 | 1 | 0.1247 | 0.9897 | 0.9332 |
| MLP | all | pgd | full | 2 | 12546 | 1,024 | 5,957,366 | 4 | 0.7683 | 0.6907 | 0.8377 |
| MLP | all | search | search | 0.1 | 27 | 64 | 500,778 | 0 | 0.8519 | 1 | 0.07407 |
| MLP | all | search | search | 0.5 | 1821 | 352 | 3,996,074 | 1 | 0.2312 | 0.9824 | 0.8281 |
| MLP | all | search | search | 2 | 5092 | 1,024 | 13,284,260 | 1 | 0.7251 | 0.6954 | 0.7522 |

### Max-F1 threshold (lower bound)

The same pooled table read at the max-F1 threshold (rates on the search sample, `full` columns on the full sample). **This is a lower bound**: the attack was aimed at the 0.1% false-alarm threshold, not at this one, and on seeds 1 and 2 a flow detected at max-F1 but not at the 0.1% threshold was never attacked at all.

| model | rung | method | budget_kind | budget | sample | rate (mean ± std) | n_detected | n_seeds | best | full rate (mean ± std) | full_n_detected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| XGBoost | R0 | transfer | rho | 0.1 | search | 0.7448 ± 0.0431 | 2,467 | 3 | False | 0.7287 ± 0.0644 | 5,923 |
| XGBoost | R0 | transfer | rho | 0.5 | search | 0.9558 ± 0.0412 | 2,467 | 3 | False | 0.9382 ± 0.0567 | 5,923 |
| XGBoost | R0 | transfer | rho | 2 | search | 0.9999 ± 0.0002 | 2,467 | 3 | False | 0.9999 ± 0.0001 | 5,923 |
| XGBoost | R0 | search | rho | 0.1 | search | 0.8660 ± 0.0466 | 2,467 | 3 | True | n/a | n/a |
| XGBoost | R0 | search | rho | 0.5 | search | 1.0000 ± 0.0000 | 2,467 | 3 | True | n/a | n/a |
| XGBoost | R0 | search | rho | 2 | search | 1.0000 ± 0.0000 | 2,467 | 3 | True | n/a | n/a |
| XGBoost | R1 | transfer | rho | 0.1 | search | 0.0020 ± 0.0007 | 2,467 | 3 | False | 0.0019 ± 0.0008 | 5,923 |
| XGBoost | R1 | transfer | rho | 0.5 | search | 0.0572 ± 0.0036 | 2,467 | 3 | False | 0.0374 ± 0.0057 | 5,923 |
| XGBoost | R1 | transfer | rho | 2 | search | 0.3497 ± 0.0313 | 2,467 | 3 | False | 0.3266 ± 0.0301 | 5,923 |
| XGBoost | R1 | search | rho | 0.1 | search | 0.0032 ± 0.0016 | 2,467 | 3 | True | n/a | n/a |
| XGBoost | R1 | search | rho | 0.5 | search | 0.1390 ± 0.0509 | 2,467 | 3 | True | n/a | n/a |
| XGBoost | R1 | search | rho | 2 | search | 0.6099 ± 0.0659 | 2,467 | 3 | True | n/a | n/a |
| XGBoost | R2 | transfer | eps | 0.1 | search | 0.0059 ± 0.0020 | 2,467 | 3 | False | 0.0047 ± 0.0017 | 5,923 |
| XGBoost | R2 | transfer | eps | 0.5 | search | 0.0720 ± 0.0630 | 2,467 | 3 | False | 0.0710 ± 0.0544 | 5,923 |
| XGBoost | R2 | transfer | eps | 2 | search | 0.1804 ± 0.0559 | 2,467 | 3 | False | 0.1572 ± 0.0547 | 5,923 |
| XGBoost | R2 | search | eps | 0.1 | search | 0.0080 ± 0.0042 | 2,467 | 3 | True | n/a | n/a |
| XGBoost | R2 | search | eps | 0.5 | search | 0.1657 ± 0.0547 | 2,467 | 3 | True | n/a | n/a |
| XGBoost | R2 | search | eps | 2 | search | 0.2856 ± 0.0175 | 2,467 | 3 | True | n/a | n/a |
| Random Forest | R0 | transfer | rho | 0.1 | search | 0.5310 ± 0.0547 | 2,467 | 3 | False | 0.5438 ± 0.0547 | 5,922 |
| Random Forest | R0 | transfer | rho | 0.5 | search | 0.9019 ± 0.0028 | 2,467 | 3 | False | 0.8705 ± 0.0040 | 5,922 |
| Random Forest | R0 | transfer | rho | 2 | search | 1.0000 ± 0.0000 | 2,467 | 3 | True | 1.0000 ± 0.0000 | 5,922 |
| Random Forest | R0 | search | rho | 0.1 | search | 0.7042 ± 0.0260 | 2,467 | 3 | True | n/a | n/a |
| Random Forest | R0 | search | rho | 0.5 | search | 0.9946 ± 0.0062 | 2,467 | 3 | True | n/a | n/a |
| Random Forest | R0 | search | rho | 2 | search | 1.0000 ± 0.0000 | 2,467 | 3 | False | n/a | n/a |
| Random Forest | R1 | transfer | rho | 0.1 | search | 0.0327 ± 0.0181 | 2,467 | 3 | False | 0.0142 ± 0.0075 | 5,922 |
| Random Forest | R1 | transfer | rho | 0.5 | search | 0.2470 ± 0.0100 | 2,467 | 3 | False | 0.1821 ± 0.0091 | 5,922 |
| Random Forest | R1 | transfer | rho | 2 | search | 0.4345 ± 0.0432 | 2,467 | 3 | False | 0.4040 ± 0.0647 | 5,922 |
| Random Forest | R1 | search | rho | 0.1 | search | 0.0567 ± 0.0046 | 2,467 | 3 | True | n/a | n/a |
| Random Forest | R1 | search | rho | 0.5 | search | 0.4537 ± 0.0168 | 2,467 | 3 | True | n/a | n/a |
| Random Forest | R1 | search | rho | 2 | search | 0.7627 ± 0.1587 | 2,467 | 3 | True | n/a | n/a |
| Random Forest | R2 | transfer | eps | 0.1 | search | 0.1982 ± 0.0121 | 2,467 | 3 | False | 0.2016 ± 0.0117 | 5,922 |
| Random Forest | R2 | transfer | eps | 0.5 | search | 0.2578 ± 0.0060 | 2,467 | 3 | False | 0.2499 ± 0.0079 | 5,922 |
| Random Forest | R2 | transfer | eps | 2 | search | 0.3941 ± 0.0865 | 2,467 | 3 | False | 0.3515 ± 0.0617 | 5,922 |
| Random Forest | R2 | search | eps | 0.1 | search | 0.2108 ± 0.0044 | 2,467 | 3 | True | n/a | n/a |
| Random Forest | R2 | search | eps | 0.5 | search | 0.3514 ± 0.0137 | 2,467 | 3 | True | n/a | n/a |
| Random Forest | R2 | search | eps | 2 | search | 0.5137 ± 0.0033 | 2,467 | 3 | True | n/a | n/a |
| MLP | R0 | pgd | rho | 0.1 | search | 0.1760 ± 0.0347 | 2,463 | 3 | True | 0.1331 ± 0.0168 | 5,917 |
| MLP | R0 | pgd | rho | 0.5 | search | 0.9984 ± 0.0000 | 2,463 | 3 | True | 0.9958 ± 0.0001 | 5,917 |
| MLP | R0 | pgd | rho | 2 | search | 0.9988 ± 0.0000 | 2,463 | 3 | True | 0.9965 ± 0.0000 | 5,917 |
| MLP | R0 | search | rho | 0.1 | search | 0.1760 ± 0.0347 | 2,463 | 3 | False | n/a | n/a |
| MLP | R0 | search | rho | 0.5 | search | 0.9984 ± 0.0000 | 2,463 | 3 | False | n/a | n/a |
| MLP | R0 | search | rho | 2 | search | 0.9988 ± 0.0000 | 2,463 | 3 | False | n/a | n/a |
| MLP | R1 | pgd | rho | 0.1 | search | 0.0064 ± 0.0012 | 2,463 | 3 | True | 0.0044 ± 0.0009 | 5,917 |
| MLP | R1 | pgd | rho | 0.5 | search | 0.7570 ± 0.0230 | 2,463 | 3 | True | 0.7884 ± 0.0218 | 5,917 |
| MLP | R1 | pgd | rho | 2 | search | 0.9984 ± 0.0000 | 2,463 | 3 | True | 0.9958 ± 0.0001 | 5,917 |
| MLP | R1 | search | rho | 0.1 | search | 0.0064 ± 0.0012 | 2,463 | 3 | False | n/a | n/a |
| MLP | R1 | search | rho | 0.5 | search | 0.7570 ± 0.0230 | 2,463 | 3 | False | n/a | n/a |
| MLP | R1 | search | rho | 2 | search | 0.9984 ± 0.0000 | 2,463 | 3 | False | n/a | n/a |
| MLP | R2 | pgd | eps | 0.1 | search | 0.0574 ± 0.0329 | 2,463 | 3 | False | 0.0628 ± 0.0442 | 5,917 |
| MLP | R2 | pgd | eps | 0.5 | search | 0.3182 ± 0.0208 | 2,463 | 3 | False | 0.3252 ± 0.0294 | 5,917 |
| MLP | R2 | pgd | eps | 2 | search | 0.7319 ± 0.0262 | 2,463 | 3 | False | 0.7903 ± 0.0311 | 5,917 |
| MLP | R2 | search | eps | 0.1 | search | 0.0604 ± 0.0321 | 2,463 | 3 | True | n/a | n/a |
| MLP | R2 | search | eps | 0.5 | search | 0.3354 ± 0.0218 | 2,463 | 3 | True | n/a | n/a |
| MLP | R2 | search | eps | 2 | search | 0.7505 ± 0.0195 | 2,463 | 3 | True | n/a | n/a |

### Attack-strength checks

**Attack-strength check passed: with an effectively unlimited budget the MLP R2 gradient attack evaded 74.6% of validation flows, against 67.3% at ε = 2. Check 2 (MLP, R2, ε = 2, validation flows): gradient 67.3%, search started from the gradient result 69.3%, search started from nothing 69.0%.**

Checks that the attacks are strong enough to trust: gradient against score-based search (started from the gradient result, and started from nothing), doubling the gradient steps, and an unlimited budget. All on validation flows with the seed-0 MLP.

| setting | value | meaning |
|---|---|---|
| fingerprint | a922a505b0a552414ed7ea525476a96a454e54518a8cf1b13e5b50e07b4d8ab9 | hash identifying the tuning inputs |
| n_tuning_flows | 1709 | validation flows used to choose attack settings |
| pgd_base.steps | 100 | starting gradient-attack settings (steps, restarts, step size) |
| pgd_base.restarts | 5 | starting gradient-attack settings (steps, restarts, step size) |
| pgd_base.step_frac | 0.1 | starting gradient-attack settings (steps, restarts, step size) |
| tune_eps | 2 | the eps the step-doubling check for R2 ran at (the largest eps) |
| tune_rho | 0.5 | the rho the step-doubling check for R0 ran at (the middle rho) |
| r2_eps2_base_rate | 0.663 | R2 evasion on validation flows at the largest eps, starting settings |
| r2_eps2_doubled_rate | 0.6752 | same, with steps and restarts doubled |
| r0_rho05_base_rate | 0.9982 | R0 evasion at the middle rho (tune_rho), starting settings |
| r0_rho05_doubled_rate | 0.9982 | same, with steps and restarts doubled |
| chosen_pgd_actions.steps | 100 | settings used for the action-space (R2) gradient attack |
| chosen_pgd_actions.restarts | 5 | settings used for the action-space (R2) gradient attack |
| chosen_pgd_actions.step_frac | 0.1 | settings used for the action-space (R2) gradient attack |
| chosen_pgd_features.steps | 100 | settings used for the feature-space (R0/R1) gradient attack |
| chosen_pgd_features.restarts | 5 | settings used for the feature-space (R0/R1) gradient attack |
| chosen_pgd_features.step_frac | 0.1 | settings used for the feature-space (R0/R1) gradient attack |
| r2_gradient.0.1 | 0.002341 | MLP R2 evasion by eps, gradient attack (validation flows) |
| r2_gradient.0.5 | 0.2048 | MLP R2 evasion by eps, gradient attack (validation flows) |
| r2_gradient.2.0 | 0.6729 | MLP R2 evasion by eps, gradient attack (validation flows) |
| r2_score.0.1 | 0.002341 | MLP R2 evasion by eps, score-based search started from the gradient result (validation flows) |
| r2_score.0.5 | 0.2575 | MLP R2 evasion by eps, score-based search started from the gradient result (validation flows) |
| r2_score.2.0 | 0.6934 | MLP R2 evasion by eps, score-based search started from the gradient result (validation flows) |
| r2_score_unseeded.0.1 | 0.002341 | MLP R2 evasion by eps, score-based search started from nothing (unseeded; shows what search alone finds) |
| r2_score_unseeded.0.5 | 0.258 | MLP R2 evasion by eps, score-based search started from nothing (unseeded; shows what search alone finds) |
| r2_score_unseeded.2.0 | 0.6899 | MLP R2 evasion by eps, score-based search started from nothing (unseeded; shows what search alone finds) |
| r2_gradient_inf | 0.7461 | MLP R2 gradient evasion with an effectively unlimited budget |
| r2_gradient_inf_chained | 0.7466 | same unlimited-budget check, starting from the eps results |
| strength_tolerance | 0.02 | how much weaker the unlimited-budget result may be before it fails |
| strength_ref_eps | 2 | the eps the unlimited-budget check is compared against |
| strength_ok | True | True when the unlimited-budget result is not weaker than the reference eps |
| mlp_r2_headline | score | which MLP R2 attack was stronger and is used as the headline |
| mlp_r2_headline_rate | 0.6934 | the headline MLP R2 rate on validation flows |

## Limits

- **Uniform actions.** Each knob is applied identically to every forward packet of a flow (the
  same padding, the same delay, the same extra packets). A smarter attacker could shape packets one
  by one, so these numbers are not an upper bound on what an attacker could do.
- **Feature level only.** The attack edits a flow's 76 summary numbers through a model of how those
  numbers are produced. It never builds or sends real packets. A small packet-level test checks the
  mapping's arithmetic against the project's own flow model. It does not check that model against
  the real CICFlowMeter extractor. It assumes forward packets without payload have length 0, and
  that each extra packet adds one `fwd_seg_size_min` of header and carries the ACK and PSH flags.
  Whether the numbers survive the real extractor is the follow-up this report does not answer.
- **Extra packets assume the flow's last packet came from the attacker.** If the last packet was
  actually a reply, the new duration is slightly over-estimated.
- **26 of the 76 features cannot be derived exactly** (flow IAT max/min/std, backward IAT,
  active/idle, bulk, subflow). `hold` (the headline) keeps their original values except for the
  ordering clamps. `stretch` lets the timing ones grow with the delay. The comparison is in the
  variants table; if the two disagree the report opens with a warning.
- **Ignored side effects.** The responder's ACKs for extra packets, bulk-transfer features, subflow
  features and active/idle periods are not modelled. A real extractor would change them.
- **R0 and R1 are deliberately allowed to be impossible flows.** They only keep numbers inside the
  training range, with no consistency between features. That is why they are an optimistic
  baseline for the attacker, not a realistic attack.
- **R1 is not a strict superset of R2.** R2 can move `flow_iat_max` (through the ordering clamp)
  and, in `stretch`, three backward-gap features, all of which R1 holds fixed. R0 and R1 results
  are clipped to the training value range and R2 rows are not. So the gap between R1 and R2 is
  not purely the cost of keeping the flow consistent. Share of attacked R2 `hold` rows (all targets and methods) with some feature outside the training range: ε = 0.1: 1.1%; ε = 0.5: 3.9%; ε = 2: 4.3%. This includes flows already outside it before any edit.
- **"Search" is a score-only search started from the gradient or transfer result.** Wherever a
  table says `search`, the search began at that target's gradient (MLP) or transferred (trees)
  row and kept it if nothing scored lower, so it is never below that row on the flows it attacks.
  The attacker is assumed able to do both. How score-only search does by itself is shown once,
  for the MLP on validation flows (`r2_score_unseeded` in the strength table).
- **Score-based numbers use a subsample** (the `search` sample; sizes in the provenance section)
  and a fixed query budget per flow, so they are noisier than full-sample gradient and transfer
  numbers, and a larger budget could find more evasions. Every comparison across methods uses
  this subsample for all methods, so that the methods are judged on the same flows.
- **Only flows every seed-0 model detected were attacked.** Evasion is measured on detected
  flows only; a flow a seed's model missed anyway is not counted (the count is in the provenance).
  On seeds 1 and 2 the transfer rows also include flows that seed's MLP did not detect: they are
  passed on unmodified and count as transfer failures for the tree models.
- **One threshold was targeted.** Attacks aim at the false-alarm rate <= 0.1% threshold. The max-F1
  table reads the same final scores at another threshold and is a lower bound, because nothing
  was aimed at it. On seeds 1 and 2 a flow detected at max-F1 but not at the 0.1% threshold was
  never attacked at all, yet it is in the max-F1 denominator.
- **Seeds vary the model, not the flows.** The std over seeds reflects retraining noise only;
  the attacked flows are one fixed sample, and with fewer than two seeds the std is n/a.
- **Nine attack classes only.** Web attacks, Infiltration and Heartbleed have too few test rows.
- **Nothing here is a deployed-defence claim.** It measures how much a model's score can be moved,
  not whether a real IDS stack would miss the traffic.

## Files

Tables: `results/tables/evasion_*.csv|md`. Figures: `results/figures/evasion/`. Per-flow records: `results/evasion/<run>/records.parquet` (not tracked).
