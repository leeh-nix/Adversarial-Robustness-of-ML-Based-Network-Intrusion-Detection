# CICIDS2017 baseline: original vs corrected release

## How these results were produced

- Seeds 0, 1, 2; data split seed 42. Tables show mean ± std (sample std, ddof=1) over seeds.
- A difference counts only if |Δ| exceeds both the summed seed stds and 0.001; otherwise it is reported as `within noise`.
- Hyperparameters tuned on seed 0 only (validation set) and reused for the other seeds.
- Thresholds are chosen on the validation set only: max-F1, and the smallest threshold with FPR ≤ 0.001 (`fpr001`). They are then applied to the test set.
- A multiclass class with test support < 30 is flagged `unreliable`.
- Attempted rows: `original` and `corrected` drop them; `corrected_attempted_benign` relabels them as benign.
- Cross-evaluation scores the corrected test set with the original-trained models, using thresholds from the original run's own validation predictions.

## Caveats

- Cross-evaluation scores the corrected re-extraction of the same captured traffic, so it measures label/extraction shift, not generalisation to new traffic.
- The `portscan` class differs between versions in size and composition: the original collapses to about 1.9k distinct flows after deduplication, and the corrected release merges `Infiltration - Portscan` into portscan. Per-class numbers are not comparable to published results.
- Macro-F1 is sensitive to classes flagged `unreliable` (fewer than 30 test rows); compare it with care.
- Attack prevalence differs between versions, which shifts the PR-AUC baseline (the score of a random classifier).
- XGBoost seed variance comes from row and column subsampling (0.8); the other models vary through their own seeded randomness.

## Tables

### Data preparation

| variant | step | rows_in | rows_out | attempted_count | attempted_mode | conflicting_vectors | feature_count | final_class_counts |
|---|---|---|---|---|---|---|---|---|
| original | non_finite | 2830743 | 2827876 |  |  |  |  |  |
| original | attempted | 2827876 | 2827876 |  |  |  |  |  |
| original | conflicting_duplicates | 2827876 | 2745418 |  |  |  |  |  |
| original | exact_duplicates | 2745418 | 2232624 |  |  |  |  |  |
| original | (summary) | 2830743 | 2232624 | 0.0 | drop | 270.0 | 76.0 | benign=1896402; dos_hulk=172712; ddos=128011; dos_goldeneye=10286; ftp_patator=5931; dos_slowloris=5383; dos_slowhttptest=5228; ssh_patator=3219; portscan=1850; web_bruteforce=1470; bot=1412; web_xss=652; infiltration=36; web_sqli=21; heartbleed=11 |
| corrected | non_finite | 2099976 | 2099971 |  |  |  |  |  |
| corrected | attempted | 2099971 | 2087992 |  |  |  |  |  |
| corrected | conflicting_duplicates | 2087992 | 2085261 |  |  |  |  |  |
| corrected | exact_duplicates | 2085261 | 1705006 |  |  |  |  |  |
| corrected | (summary) | 2099976 | 1705006 | 11979.0 | drop | 15.0 | 82.0 | benign=1423130; dos_hulk=158468; ddos=95144; portscan=7694; dos_goldeneye=7567; ftp_patator=3972; dos_slowloris=3454; ssh_patator=2961; dos_slowhttptest=1729; bot=736; web_bruteforce=73; infiltration=36; web_xss=18; web_sqli=13; heartbleed=11 |
| corrected_attempted_benign | non_finite | 2099976 | 2099971 |  |  |  |  |  |
| corrected_attempted_benign | attempted_relabelled | 2099971 | 2099971 |  |  |  |  |  |
| corrected_attempted_benign | conflicting_duplicates | 2099971 | 2097240 |  |  |  |  |  |
| corrected_attempted_benign | exact_duplicates | 2097240 | 1714083 |  |  |  |  |  |
| corrected_attempted_benign | (summary) | 2099976 | 1714083 | 11979.0 | benign | 15.0 | 82.0 | benign=1432207; dos_hulk=158468; ddos=95144; portscan=7694; dos_goldeneye=7567; ftp_patator=3972; dos_slowloris=3454; ssh_patator=2961; dos_slowhttptest=1729; bot=736; web_bruteforce=73; infiltration=36; web_xss=18; web_sqli=13; heartbleed=11 |

[prepare_summary.csv](tables/prepare_summary.csv)

### Binary, main split

| dataset | model | pr_auc | roc_auc | precision_maxf1 | recall_maxf1 | f1_maxf1 | fpr_maxf1 | precision_fpr001 | recall_fpr001 | f1_fpr001 | fpr_fpr001 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| corrected | mlp | 0.9999 ± 0.0000 | 1.0000 ± 0.0000 | 0.9994 ± 0.0001 | 0.9995 ± 0.0000 | 0.9995 ± 0.0000 | 0.0001 ± 0.0000 | 0.9943 ± 0.0001 | 0.9998 ± 0.0000 | 0.9970 ± 0.0001 | 0.0011 ± 0.0000 |
| corrected | rf | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9997 ± 0.0000 | 0.9998 ± 0.0000 | 0.9998 ± 0.0000 | 0.0001 ± 0.0000 | 0.9947 ± 0.0000 | 0.9999 ± 0.0000 | 0.9973 ± 0.0000 | 0.0011 ± 0.0000 |
| corrected | xgb | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9996 ± 0.0001 | 0.9998 ± 0.0000 | 0.9997 ± 0.0001 | 0.0001 ± 0.0000 | 0.9952 ± 0.0003 | 0.9999 ± 0.0000 | 0.9975 ± 0.0001 | 0.0010 ± 0.0001 |
| corrected_attempted_benign | mlp | 0.9999 ± 0.0000 | 1.0000 ± 0.0000 | 0.9995 ± 0.0001 | 0.9992 ± 0.0000 | 0.9993 ± 0.0001 | 0.0001 ± 0.0000 | 0.9950 ± 0.0003 | 0.9996 ± 0.0000 | 0.9973 ± 0.0001 | 0.0010 ± 0.0001 |
| corrected_attempted_benign | rf | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9998 ± 0.0001 | 0.9989 ± 0.0001 | 0.9994 ± 0.0000 | 0.0000 ± 0.0000 | 0.9944 ± 0.0000 | 0.9999 ± 0.0000 | 0.9971 ± 0.0000 | 0.0011 ± 0.0000 |
| corrected_attempted_benign | xgb | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9999 ± 0.0000 | 0.9997 ± 0.0000 | 0.9998 ± 0.0000 | 0.0000 ± 0.0000 | 0.9945 ± 0.0003 | 1.0000 ± 0.0000 | 0.9972 ± 0.0001 | 0.0011 ± 0.0001 |
| original | mlp | 0.9996 ± 0.0000 | 0.9999 ± 0.0000 | 0.9957 ± 0.0004 | 0.9919 ± 0.0006 | 0.9938 ± 0.0002 | 0.0008 ± 0.0001 | 0.9944 ± 0.0002 | 0.9931 ± 0.0003 | 0.9937 ± 0.0001 | 0.0010 ± 0.0000 |
| original | rf | 0.9999 ± 0.0000 | 1.0000 ± 0.0000 | 0.9982 ± 0.0006 | 0.9969 ± 0.0008 | 0.9976 ± 0.0001 | 0.0003 ± 0.0001 | 0.9946 ± 0.0001 | 0.9993 ± 0.0000 | 0.9970 ± 0.0000 | 0.0010 ± 0.0000 |
| original | xgb | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9985 ± 0.0002 | 0.9973 ± 0.0002 | 0.9979 ± 0.0001 | 0.0003 ± 0.0000 | 0.9947 ± 0.0001 | 0.9995 ± 0.0000 | 0.9971 ± 0.0000 | 0.0009 ± 0.0000 |

[binary_main.csv](tables/binary_main.csv)

### Multiclass, main split

| dataset | model | macro_f1 | weighted_f1 |
|---|---|---|---|
| corrected | mlp | 0.6134 ± 0.0166 | 0.9857 ± 0.0032 |
| corrected | rf | 0.9346 ± 0.0001 | 0.9998 ± 0.0000 |
| corrected | xgb | 0.9515 ± 0.0147 | 0.9997 ± 0.0001 |
| original | mlp | 0.5149 ± 0.0301 | 0.9584 ± 0.0074 |
| original | rf | 0.8674 ± 0.0014 | 0.9981 ± 0.0000 |
| original | xgb | 0.8621 ± 0.0091 | 0.9983 ± 0.0002 |

[multiclass_main.csv](tables/multiclass_main.csv)

### Original vs corrected

| task | model | corrected_variant | metric | original | corrected | delta | verdict |
|---|---|---|---|---|---|---|---|
| binary | xgb | corrected | test_pr_auc | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | +0.0000 | within noise |
| binary | xgb | corrected_attempted_benign | test_pr_auc | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | +0.0000 | within noise |
| binary | rf | corrected | test_pr_auc | 0.9999 ± 0.0000 | 1.0000 ± 0.0000 | +0.0000 | within noise |
| binary | rf | corrected_attempted_benign | test_pr_auc | 0.9999 ± 0.0000 | 1.0000 ± 0.0000 | +0.0001 | within noise |
| binary | mlp | corrected | test_pr_auc | 0.9996 ± 0.0000 | 0.9999 ± 0.0000 | +0.0003 | within noise |
| binary | mlp | corrected_attempted_benign | test_pr_auc | 0.9996 ± 0.0000 | 0.9999 ± 0.0000 | +0.0003 | within noise |
| multiclass | xgb | corrected | test_macro_f1 | 0.8621 ± 0.0091 | 0.9515 ± 0.0147 | +0.0894 | higher on corrected |
| multiclass | rf | corrected | test_macro_f1 | 0.8674 ± 0.0014 | 0.9346 ± 0.0001 | +0.0671 | higher on corrected |
| multiclass | mlp | corrected | test_macro_f1 | 0.5149 ± 0.0301 | 0.6134 ± 0.0166 | +0.0985 | higher on corrected |

[comparison.csv](tables/comparison.csv)

### Cross-evaluation

| task | model | metric | original_on_original | original_on_corrected | corrected_on_corrected |
|---|---|---|---|---|---|
| binary | xgb | test_pr_auc | 1.0000 ± 0.0000 | 0.9884 ± 0.0016 | 1.0000 ± 0.0000 |
| binary | rf | test_pr_auc | 0.9999 ± 0.0000 | 0.9844 ± 0.0006 | 1.0000 ± 0.0000 |
| binary | mlp | test_pr_auc | 0.9996 ± 0.0000 | 0.1038 ± 0.0043 | 0.9999 ± 0.0000 |
| multiclass | xgb | test_macro_f1 | 0.8621 ± 0.0091 | 0.6987 ± 0.0597 | 0.9515 ± 0.0147 |
| multiclass | rf | test_macro_f1 | 0.8674 ± 0.0014 | 0.7048 ± 0.0467 | 0.9346 ± 0.0001 |
| multiclass | mlp | test_macro_f1 | 0.5149 ± 0.0301 | 0.1036 ± 0.0176 | 0.6134 ± 0.0166 |

[cross_eval.csv](tables/cross_eval.csv)

### Held-out DoS

| dataset | model | dos_recall_maxf1 | dos_recall_fpr001 | benign_fpr_maxf1 | benign_fpr_fpr001 |
|---|---|---|---|---|---|
| corrected | mlp | 0.0313 ± 0.0035 | 0.2173 ± 0.1560 | 0.0001 ± 0.0000 | 0.0012 ± 0.0000 |
| corrected | rf | 0.0000 ± 0.0001 | 0.4362 ± 0.0350 | 0.0000 ± 0.0000 | 0.0011 ± 0.0000 |
| corrected | xgb | 0.0015 ± 0.0013 | 0.8497 ± 0.1932 | 0.0000 ± 0.0000 | 0.0009 ± 0.0000 |
| original | mlp | 0.0097 ± 0.0012 | 0.0729 ± 0.0863 | 0.0002 ± 0.0000 | 0.0011 ± 0.0000 |
| original | rf | 0.0035 ± 0.0002 | 0.1039 ± 0.0033 | 0.0001 ± 0.0000 | 0.0011 ± 0.0000 |
| original | xgb | 0.0058 ± 0.0003 | 0.2583 ± 0.1316 | 0.0001 ± 0.0001 | 0.0010 ± 0.0001 |

[holdout_dos.csv](tables/holdout_dos.csv)

### Per class: corrected_mlp

| class | precision | recall | f1 | support | unreliable |
|---|---|---|---|---|---|
| benign | 0.9999 | 0.9753 | 0.9875 | 213470 | False |
| dos_hulk | 0.9955 | 0.9995 | 0.9975 | 23770 | False |
| dos_goldeneye | 0.7728 | 0.9533 | 0.8359 | 1135 | False |
| dos_slowloris | 0.7939 | 0.9936 | 0.8816 | 518 | False |
| dos_slowhttptest | 0.6508 | 0.9897 | 0.7848 | 259 | False |
| ddos | 0.9994 | 0.9994 | 0.9994 | 14272 | False |
| portscan | 0.4955 | 0.9873 | 0.6585 | 1154 | False |
| ftp_patator | 0.9152 | 0.9994 | 0.9554 | 596 | False |
| ssh_patator | 0.6335 | 0.9977 | 0.7667 | 444 | False |
| bot | 0.1688 | 0.997 | 0.2887 | 110 | False |
| web_bruteforce | 0.4237 | 0.9091 | 0.5686 | 11 | True |
| web_xss | 0.1287 | 1.0 | 0.2255 | 3 | True |
| web_sqli | 0.0013 | 1.0 | 0.0025 | 2 | True |
| infiltration | 0.0079 | 1.0 | 0.0157 | 5 | True |
| heartbleed | 0.1322 | 1.0 | 0.2328 | 2 | True |

[per_class_corrected_mlp.csv](tables/per_class_corrected_mlp.csv)

### Per class: corrected_rf

| class | precision | recall | f1 | support | unreliable |
|---|---|---|---|---|---|
| benign | 1.0 | 0.9999 | 0.9999 | 213470 | False |
| dos_hulk | 1.0 | 0.9999 | 1.0 | 23770 | False |
| dos_goldeneye | 0.9974 | 0.9974 | 0.9974 | 1135 | False |
| dos_slowloris | 0.9981 | 1.0 | 0.999 | 518 | False |
| dos_slowhttptest | 0.991 | 0.9961 | 0.9936 | 259 | False |
| ddos | 1.0 | 1.0 | 1.0 | 14272 | False |
| portscan | 0.9824 | 0.9983 | 0.9903 | 1154 | False |
| ftp_patator | 1.0 | 0.9983 | 0.9992 | 596 | False |
| ssh_patator | 1.0 | 0.9955 | 0.9977 | 444 | False |
| bot | 1.0 | 1.0 | 1.0 | 110 | False |
| web_bruteforce | 1.0 | 0.9091 | 0.9524 | 11 | True |
| web_xss | 1.0 | 1.0 | 1.0 | 3 | True |
| web_sqli | 0.3333 | 0.5 | 0.4 | 2 | True |
| infiltration | 1.0 | 0.8 | 0.8889 | 5 | True |
| heartbleed | 0.6667 | 1.0 | 0.8 | 2 | True |

[per_class_corrected_rf.csv](tables/per_class_corrected_rf.csv)

### Per class: corrected_xgb

| class | precision | recall | f1 | support | unreliable |
|---|---|---|---|---|---|
| benign | 1.0 | 0.9997 | 0.9998 | 213470 | False |
| dos_hulk | 0.9999 | 0.9999 | 0.9999 | 23770 | False |
| dos_goldeneye | 0.9991 | 0.9971 | 0.9981 | 1135 | False |
| dos_slowloris | 0.9886 | 1.0 | 0.9942 | 518 | False |
| dos_slowhttptest | 0.9688 | 0.9961 | 0.9823 | 259 | False |
| ddos | 1.0 | 1.0 | 1.0 | 14272 | False |
| portscan | 0.9578 | 0.9988 | 0.9778 | 1154 | False |
| ftp_patator | 1.0 | 1.0 | 1.0 | 596 | False |
| ssh_patator | 0.997 | 0.9947 | 0.9959 | 444 | False |
| bot | 0.994 | 1.0 | 0.997 | 110 | False |
| web_bruteforce | 0.9697 | 0.9091 | 0.938 | 11 | True |
| web_xss | 1.0 | 1.0 | 1.0 | 3 | True |
| web_sqli | 0.6111 | 1.0 | 0.7222 | 2 | True |
| infiltration | 0.7798 | 1.0 | 0.8675 | 5 | True |
| heartbleed | 0.6667 | 1.0 | 0.8 | 2 | True |

[per_class_corrected_xgb.csv](tables/per_class_corrected_xgb.csv)

### Per class: original_mlp

| class | precision | recall | f1 | support | unreliable |
|---|---|---|---|---|---|
| benign | 0.9994 | 0.9229 | 0.9596 | 284461 | False |
| dos_hulk | 0.9619 | 0.9839 | 0.9726 | 25907 | False |
| dos_goldeneye | 0.6155 | 0.9857 | 0.7558 | 1543 | False |
| dos_slowloris | 0.734 | 0.9864 | 0.841 | 807 | False |
| dos_slowhttptest | 0.5909 | 0.9796 | 0.7312 | 784 | False |
| ddos | 0.9856 | 0.999 | 0.9923 | 19202 | False |
| portscan | 0.4084 | 0.9747 | 0.5708 | 277 | False |
| ftp_patator | 0.8274 | 0.9974 | 0.8998 | 890 | False |
| ssh_patator | 0.5612 | 0.9137 | 0.693 | 483 | False |
| bot | 0.0297 | 0.9953 | 0.0576 | 212 | False |
| web_bruteforce | 0.0967 | 0.3606 | 0.1502 | 220 | False |
| web_xss | 0.0162 | 0.6531 | 0.0313 | 98 | False |
| web_sqli | 0.0005 | 0.8889 | 0.0009 | 3 | True |
| infiltration | 0.0076 | 0.7333 | 0.0149 | 5 | True |
| heartbleed | 0.0272 | 1.0 | 0.0527 | 2 | True |

[per_class_original_mlp.csv](tables/per_class_original_mlp.csv)

### Per class: original_rf

| class | precision | recall | f1 | support | unreliable |
|---|---|---|---|---|---|
| benign | 0.9998 | 0.9984 | 0.9991 | 284461 | False |
| dos_hulk | 0.9931 | 0.9988 | 0.9959 | 25907 | False |
| dos_goldeneye | 0.9918 | 0.9968 | 0.9943 | 1543 | False |
| dos_slowloris | 0.9889 | 0.9926 | 0.9907 | 807 | False |
| dos_slowhttptest | 0.95 | 0.9936 | 0.9713 | 784 | False |
| ddos | 0.9982 | 0.9997 | 0.9989 | 19202 | False |
| portscan | 0.9746 | 0.9711 | 0.9729 | 277 | False |
| ftp_patator | 0.9922 | 1.0 | 0.9961 | 890 | False |
| ssh_patator | 0.9882 | 0.98 | 0.9841 | 483 | False |
| bot | 0.5329 | 0.9167 | 0.674 | 212 | False |
| web_bruteforce | 0.7252 | 0.7394 | 0.7322 | 220 | False |
| web_xss | 0.3728 | 0.3639 | 0.3683 | 98 | False |
| web_sqli | 0.6667 | 0.6667 | 0.6667 | 3 | True |
| infiltration | 0.75 | 0.6 | 0.6667 | 5 | True |
| heartbleed | 1.0 | 1.0 | 1.0 | 2 | True |

[per_class_original_rf.csv](tables/per_class_original_rf.csv)

### Per class: original_xgb

| class | precision | recall | f1 | support | unreliable |
|---|---|---|---|---|---|
| benign | 0.9999 | 0.9983 | 0.9991 | 284461 | False |
| dos_hulk | 0.9983 | 0.999 | 0.9986 | 25907 | False |
| dos_goldeneye | 0.984 | 0.9981 | 0.991 | 1543 | False |
| dos_slowloris | 0.984 | 0.9934 | 0.9887 | 807 | False |
| dos_slowhttptest | 0.9451 | 0.9949 | 0.9693 | 784 | False |
| ddos | 0.9986 | 0.9997 | 0.9992 | 19202 | False |
| portscan | 0.9319 | 0.9723 | 0.9517 | 277 | False |
| ftp_patator | 0.9922 | 1.0 | 0.9961 | 890 | False |
| ssh_patator | 0.9931 | 0.9945 | 0.9938 | 483 | False |
| bot | 0.4184 | 0.989 | 0.5867 | 212 | False |
| web_bruteforce | 0.6893 | 0.7409 | 0.7139 | 220 | False |
| web_xss | 0.3789 | 0.3878 | 0.3821 | 98 | False |
| web_sqli | 0.5 | 0.8889 | 0.6111 | 3 | True |
| infiltration | 1.0 | 0.6 | 0.75 | 5 | True |
| heartbleed | 1.0 | 1.0 | 1.0 | 2 | True |

[per_class_original_xgb.csv](tables/per_class_original_xgb.csv)

## Figures

![pr_xgb.png](figures/pr_xgb.png)
![pr_rf.png](figures/pr_rf.png)
![pr_mlp.png](figures/pr_mlp.png)
![confusion_original_xgb.png](figures/confusion_original_xgb.png)
![confusion_original_rf.png](figures/confusion_original_rf.png)
![confusion_original_mlp.png](figures/confusion_original_mlp.png)
![confusion_corrected_xgb.png](figures/confusion_corrected_xgb.png)
![confusion_corrected_rf.png](figures/confusion_corrected_rf.png)
![confusion_corrected_mlp.png](figures/confusion_corrected_mlp.png)
![holdout_dos.png](figures/holdout_dos.png)
