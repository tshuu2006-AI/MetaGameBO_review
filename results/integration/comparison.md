## Forrester integration smoke test

Normalised simple regret (lower is better), mean ± standard error over (target task × seed) runs. CVaR0.8 = mean of the worst 20% final regrets.

| Method | runs | step 1 | step 5 | step 10 | step 20 | CVaR0.8 (final) |
|---|---|---|---|---|---|---|
| Random | 3 | 1.410e-01 ± 7.3e-02 | 8.251e-02 ± 4.6e-02 | 3.347e-02 ± 2.7e-02 | 1.434e-02 ± 8.6e-03 | 2.969e-02 |
| GP | 3 | 7.037e-01 ± 2.6e-01 | 1.038e-01 ± 3.6e-02 | 3.203e-04 ± 3.2e-04 | **-2.073e-07 ± 2.0e-07** | 1.095e-08 |
| LFBO | 3 | 7.037e-01 ± 2.6e-01 | 1.038e-01 ± 3.6e-02 | 1.918e-03 ± 1.7e-03 | -1.800e-07 ± 2.2e-07 | 9.291e-08 |
| PFN | 3 | 1.859e-01 ± 1.1e-01 | 1.896e-02 ± 8.8e-03 | 1.896e-02 ± 8.8e-03 | 1.896e-02 ± 8.8e-03 | 2.864e-02 |
| ABLR | 3 | **1.151e-01 ± 7.9e-02** | 1.151e-01 ± 7.9e-02 | 1.151e-01 ± 7.9e-02 | 1.151e-01 ± 7.9e-02 | 2.680e-01 |
| RGPE | 3 | 1.437e-01 ± 1.4e-01 | **5.313e-04 ± 4.9e-04** | **3.251e-07 ± 5.3e-07** | -1.654e-07 ± 1.8e-07 | 3.591e-08 |
| MALIBO | 3 | 1.741e-01 ± 9.1e-02 | 1.736e-01 ± 9.1e-02 | 1.468e-01 ± 8.9e-02 | 2.416e-02 ± 2.3e-02 | 7.065e-02 |
| MetaGameBO (original) | 3 | 1.741e-01 ± 9.1e-02 | 1.313e-01 ± 7.3e-02 | 1.088e-01 ± 7.5e-02 | 7.573e-02 ± 4.4e-02 | 1.548e-01 |
| MetaGameBO (remake) | 3 | 2.942e-01 ± 6.0e-02 | 1.312e-01 ± 7.2e-02 | 2.486e-02 ± 2.3e-02 | 2.427e-02 ± 2.3e-02 | 7.085e-02 |

Reduced training budgets; these results do not rank algorithm quality.
