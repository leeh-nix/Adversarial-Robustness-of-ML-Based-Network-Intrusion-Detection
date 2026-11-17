Validation flows, seed-0 MLP.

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
