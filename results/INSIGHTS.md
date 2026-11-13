# Insight figures: how to read them

Built by `uv run python scripts/insights.py` from the finished runs in `results/runs/` and the
prepared data. Nothing is retrained. Figures 3–6 use the seed-0 runs and figure 2 averages all three seeds. The numbers
in `REPORT.md` remain the reference results; these figures explain them.

## 1. Cleaning: how many flows survive each step

![Cleaning waterfall](figures/insights/01_cleaning_waterfall.png)

- Removing exact duplicates is by far the biggest step: 512,794 rows in the original and
  380,255 in the corrected release. About a fifth of CICIDS2017 is repeated flows.
- Conflicting duplicates (same features, different labels) are 82,458 rows in the original but
  only 2,731 in the corrected release. That gap is a direct measure of the original's label noise.
- Relabelling the 11,979 Attempted flows as benign, instead of dropping them, keeps slightly more
  rows (82% vs 81%).

## 2. Per-class F1: where each model and version succeeds

![Per-class F1 heatmap](figures/insights/02_per_class_f1_heatmap.png)

- Read across a row to compare models, and across the vertical line to compare versions.
  Faded cells have fewer than 30 test rows, so their F1 can swing on one or two flows.
- On the corrected release both trees reach F1 ≥ 0.98 on every class with enough test rows.
- The biggest real gain from the corrected labels is **bot** (trees 0.59–0.67 → 1.00, on 212 / 110
  test rows). The original web attacks (web_bruteforce 0.71–0.73, web_xss 0.37–0.38) are the
  weakest well-supported classes, consistent with their noisy original labels.
- The MLP is the weakest model on every minority class. Its class weights buy recall at the cost
  of precision (see the per-class tables in `REPORT.md`).

## 3. Binary detection at very low false-alarm rates

![Missed attacks vs false-alarm rate](figures/insights/03_detection_vs_false_alarms.png)

- Both axes are log scales; lower and further left is better. ROC-AUC rounds to 1.0000 for every
  model, so this view shows the differences ROC-AUC hides.
- The dashed lines translate false-alarm rates into alerts per day for 1,000,000 benign flows per
  day: a rate of 0.001 sounds small but is about 1,000 false alerts every day. This is the
  base-rate problem that makes intrusion detection hard in practice.
- On the original data at a false-alarm rate of 0.0001, the trees miss under 1% of attacks and
  the MLP misses about 2.5%. On the corrected data the trees miss far fewer.

## 4. Cross-evaluation: why the MLP collapses on the corrected data

![Cross-evaluation score distributions](figures/insights/04_cross_eval_score_distributions.png)

- Each panel shows the original-trained model's attack scores, split into benign (blue) and attack (orange)
  flows. The x-axis is log10 of the score, so 0 means "certainly an attack".
- On its own test set (left) the MLP pushes attacks to 0 and benign flows far below. On the corrected
  test set (top right) a large share of attacks drops to scores of 10⁻²⁵ and lower, *below* most
  benign flows. The ranking is inverted, which is why its PR-AUC (0.10) is worse than chance (0.165).
- XGBoost (bottom right) keeps most attacks at the top, with only part of them sliding into the
  benign range. Its PR-AUC drops from 1.000 to 0.988.
- The cause is shifted feature definitions between the two extractors; see
  `docs/data-notes.md` ("Training results: notes") for the measured shifts.

## 5. Which features the detector relies on

![Feature importance by direction](figures/insights/05_feature_importance_by_direction.png)

- Total gain is the share of the binary XGBoost model's loss reduction from splits on each feature.
  Colour shows which side of the flow the feature describes.
- Detection is concentrated: the top three features carry 70% of the gain on the original and 87%
  on the corrected release. In both, the top feature is `bwd_packet_length_std`: how much the
  *responder's* packet sizes vary.
- **Why this matters for Project 2:** an attacker directly controls forward (blue) features such as
  their own packet sizes and timing. They control backward (orange) features only indirectly, by
  choosing what to request. A model that leans on responder-side features is harder to evade by
  editing your own packets. A gradient attack on the raw feature vector ignores this and
  freely edits features no attacker can set, which is why such attacks are unrealistic.
- Caveats: gain is from one seed, and correlated features split gain between them, so read the
  ranking, not the exact percentages.

## 6. Held-out DoS: what an unseen attack family looks like

![Held-out DoS score distributions](figures/insights/06_holdout_dos_scores.png)

- DoS was removed from training and validation, so the model has never seen it. Seen attacks (green)
  sit at a score of about 1, benign flows (blue) sit low, and unseen DoS (orange) lands in between.
- The max-F1 threshold (solid line) is tuned on seen attacks and sits near 1, so it misses almost
  all unseen DoS. The looser FPR 0.001 threshold (dashed) catches the part of the DoS mass to its right.
  That's why held-out DoS recall is near 0 at max-F1 but 26% (original) and 85% (corrected) at
  FPR 0.001, averaged over seeds.
- Lesson: a supervised detector recognises the attacks it was trained on. Unseen attacks look
  "unusual" but not "attack-like", and catching them costs false alarms.

## 7. 2-D map of a training sample (t-SNE)

![t-SNE map](figures/insights/07_tsne_map.png)

- Up to 1,500 training flows per class (all rows of smaller classes), after the MLP's signed-log
  and standardise transform, PCA to 30 dimensions and then t-SNE. Benign is capped like every
  other class, so the map heavily under-represents it compared with real traffic.
- Most attack types form their own tight islands, often several per type (DoS especially). This
  is why trees score so high: the classes are separable with a few cuts.
- In the original, the web attacks form a large, compact cluster of their own. In the corrected
  release only a handful of web-attack flows remain, because the authors relabelled most of them
  as benign or Attempted.
- t-SNE keeps local neighbourhoods but not global distances. Read which points sit together,
  not how far apart the islands are.
