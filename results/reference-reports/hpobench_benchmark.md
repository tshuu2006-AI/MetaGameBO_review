> REFERENCE RESULTS supplied before the current MALIBO/PFN integration. Algorithm version is not verified; these are not new experiment results.

## hpobench: reference results

Normalised simple regret (lower is better), mean ± standard error over (target task × seed) runs. CVaR0.8 = mean of the worst 20% final regrets.

| Method | runs | step 1 | step 10 | step 50 | step 100 | step 105 | step 200 | step 300 | step 500 | CVaR0.8 (final) |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 40 | 1.719e-04 ± 3.9e-05 | 4.536e-05 ± 1.3e-05 | 2.412e-05 ± 7.0e-06 | 1.500e-05 ± 4.3e-06 | 1.500e-05 ± 4.3e-06 | 1.291e-05 ± 3.8e-06 | 1.121e-05 ± 3.1e-06 | 8.616e-06 ± 2.6e-06 | 4.153e-05 |
| GP | 40 | 1.719e-04 ± 3.9e-05 | 3.883e-05 ± 1.2e-05 | 2.911e-06 ± 1.7e-06 | 4.284e-07 ± 2.0e-07 | 4.283e-07 ± 2.0e-07 | 1.848e-07 ± 9.2e-08 | 6.967e-08 ± 3.2e-08 | 5.601e-08 ± 2.2e-08 | 3.185e-07 |
| LFBO | 40 | 1.719e-04 ± 3.9e-05 | 2.821e-05 ± 9.2e-06 | **1.598e-06 ± 5.2e-07** | 2.213e-07 ± 9.3e-08 | 2.023e-07 ± 9.1e-08 | **8.735e-09 ± 6.1e-09** | 4.367e-09 ± 4.4e-09 | 4.367e-09 ± 4.4e-09 | 2.496e-08 |
| PFN | 40 | 1.719e-04 ± 3.9e-05 | 3.086e-05 ± 9.9e-06 | 1.651e-06 ± 1.2e-06 | 7.236e-07 ± 6.1e-07 | 2.725e-07 ± 2.1e-07 | 1.556e-08 ± 8.8e-09 | 8.868e-09 ± 6.1e-09 | 7.585e-15 ± 7.6e-15 | 4.334e-14 |
| ABLR | 40 | 1.588e-04 ± 3.9e-05 | 5.641e-05 ± 1.5e-05 | 2.323e-05 ± 8.1e-06 | 1.259e-05 ± 4.4e-06 | 1.244e-05 ± 4.4e-06 | 9.769e-06 ± 4.0e-06 | 5.570e-06 ± 1.9e-06 | 4.498e-06 ± 1.5e-06 | 2.323e-05 |
| RGPE | 40 | 1.464e-04 ± 4.2e-05 | 3.502e-05 ± 9.6e-06 | 6.608e-06 ± 3.1e-06 | 1.506e-06 ± 1.1e-06 | 1.016e-06 ± 6.0e-07 | 8.567e-08 ± 3.3e-08 | 7.253e-08 ± 2.6e-08 | 6.112e-08 ± 2.4e-08 | 3.469e-07 |
| MALIBO | 40 | 4.781e-05 ± 1.3e-05 | 3.244e-05 ± 9.2e-06 | 8.146e-06 ± 2.9e-06 | 2.701e-06 ± 9.4e-07 | 2.502e-06 ± 8.3e-07 | 2.100e-07 ± 1.1e-07 | 8.566e-09 ± 6.0e-09 | **0.000e+00 ± 0.0e+00** | 0.000e+00 |
| MetaGameBO (original) | 40 | 5.959e-05 ± 1.7e-05 | **2.685e-05 ± 7.9e-06** | 6.959e-06 ± 2.7e-06 | 2.022e-06 ± 9.8e-07 | 1.530e-06 ± 8.1e-07 | 2.343e-07 ± 2.1e-07 | **4.199e-09 ± 4.2e-09** | 1.615e-11 ± 1.6e-11 | 9.226e-11 |
| MetaGameBO (remake) | 40 | **4.363e-05 ± 1.3e-05** | 2.896e-05 ± 9.7e-06 | 2.053e-06 ± 6.6e-07 | **1.255e-07 ± 5.7e-08** | **1.242e-07 ± 5.7e-08** | 2.185e-08 ± 9.2e-09 | 1.728e-08 ± 8.3e-09 | **0.000e+00 ± 0.0e+00** | 0.000e+00 |

REFERENCE RESULTS supplied before the current MALIBO/PFN integration. Algorithm version is not verified; these are not new experiment results.
