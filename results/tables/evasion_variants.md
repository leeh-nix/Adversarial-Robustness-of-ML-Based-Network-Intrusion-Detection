The `sample` column names the flows each row uses.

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
