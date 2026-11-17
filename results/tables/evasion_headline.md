Rates use the search sample for every method; `full` columns: gradient and transfer on the full sample.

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
