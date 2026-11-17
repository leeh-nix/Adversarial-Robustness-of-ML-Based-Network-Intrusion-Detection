Lower bound: attacks were aimed at the fpr001 threshold. Rates use the search sample for every method; `full` columns: gradient and transfer on the full sample.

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
