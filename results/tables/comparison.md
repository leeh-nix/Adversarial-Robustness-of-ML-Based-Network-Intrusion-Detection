| task | model | corrected_variant | metric | original | corrected | delta | verdict |
|---|---|---|---|---|---|---|---|
| binary | xgb | corrected | test_pr_auc | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | +0.0000 | higher on corrected |
| binary | xgb | corrected_attempted_benign | test_pr_auc | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | +0.0000 | higher on corrected |
| binary | rf | corrected | test_pr_auc | 0.9999 ± 0.0000 | 1.0000 ± 0.0000 | +0.0000 | higher on corrected |
| binary | rf | corrected_attempted_benign | test_pr_auc | 0.9999 ± 0.0000 | 1.0000 ± 0.0000 | +0.0001 | higher on corrected |
| binary | mlp | corrected | test_pr_auc | 0.9996 ± 0.0000 | 0.9999 ± 0.0000 | +0.0003 | higher on corrected |
| binary | mlp | corrected_attempted_benign | test_pr_auc | 0.9996 ± 0.0000 | 0.9999 ± 0.0000 | +0.0003 | higher on corrected |
| multiclass | xgb | corrected | test_macro_f1 | 0.8621 ± 0.0091 | 0.9515 ± 0.0147 | +0.0894 | higher on corrected |
| multiclass | rf | corrected | test_macro_f1 | 0.8674 ± 0.0014 | 0.9346 ± 0.0001 | +0.0671 | higher on corrected |
| multiclass | mlp | corrected | test_macro_f1 | 0.5149 ± 0.0301 | 0.6134 ± 0.0166 | +0.0985 | higher on corrected |
