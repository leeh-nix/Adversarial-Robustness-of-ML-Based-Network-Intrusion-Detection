| task | model | metric | original_on_original | original_on_corrected | corrected_on_corrected |
|---|---|---|---|---|---|
| binary | xgb | test_pr_auc | 1.0000 ± 0.0000 | 0.9884 ± 0.0016 | 1.0000 ± 0.0000 |
| binary | rf | test_pr_auc | 0.9999 ± 0.0000 | 0.9844 ± 0.0006 | 1.0000 ± 0.0000 |
| binary | mlp | test_pr_auc | 0.9996 ± 0.0000 | 0.1038 ± 0.0043 | 0.9999 ± 0.0000 |
| multiclass | xgb | test_macro_f1 | 0.8621 ± 0.0091 | 0.6987 ± 0.0597 | 0.9515 ± 0.0147 |
| multiclass | rf | test_macro_f1 | 0.8674 ± 0.0014 | 0.7048 ± 0.0467 | 0.9346 ± 0.0001 |
| multiclass | mlp | test_macro_f1 | 0.5149 ± 0.0301 | 0.1036 ± 0.0176 | 0.6134 ± 0.0166 |
