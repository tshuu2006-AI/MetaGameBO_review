## Forrester integration smoke test

Normalised simple regret (lower is better), mean ± standard error over (target task × seed) runs. CVaR0.8 = mean of the worst 20% final regrets.

| Method | runs | step 1 | step 5 | CVaR0.8 (final) |
|---|---|---|---|---|
| MALIBO | 3 | 1.742e-01 ± 9.1e-02 | 1.739e-01 ± 9.1e-02 | 3.087e-01 |
| PFN | 3 | **1.489e-01 ± 1.2e-02** | **1.065e-01 ± 5.3e-02** | 1.710e-01 |
| MetaGameBO (original) | 3 | 5.068e-01 ± 2.5e-01 | 1.556e-01 ± 7.8e-02 | 2.541e-01 |
| MetaGameBO (remake) | 3 | 2.943e-01 ± 6.0e-02 | 1.538e-01 ± 7.7e-02 | 2.117e-01 |

Reduced training budgets; these results do not rank algorithm quality.
