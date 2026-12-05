> REFERENCE RESULTS supplied before the current MALIBO/PFN integration. Algorithm version is not verified; these are not new experiment results.

## nasbench201: reference results

Normalised simple regret (lower is better), mean ± standard error over (target task × seed) runs. CVaR0.8 = mean of the worst 20% final regrets.

| Method | runs | step 1 | step 10 | step 50 | step 100 | step 105 | step 200 | step 300 | step 500 | CVaR0.8 (final) |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 30 | 1.982e-01 ± 5.3e-02 | 5.267e-02 ± 9.2e-03 | 2.261e-02 ± 3.0e-03 | 1.732e-02 ± 2.7e-03 | 1.732e-02 ± 2.7e-03 | 1.333e-02 ± 2.1e-03 | 8.946e-03 ± 1.2e-03 | 7.547e-03 ± 1.0e-03 | 1.630e-02 |
| GP | 30 | 1.982e-01 ± 5.3e-02 | 5.717e-02 ± 9.9e-03 | 2.950e-02 ± 4.6e-03 | 2.112e-02 ± 2.6e-03 | 2.026e-02 ± 2.6e-03 | 1.017e-02 ± 1.8e-03 | 4.365e-03 ± 1.3e-03 | 3.320e-03 ± 8.8e-04 | 1.196e-02 |
| LFBO | 30 | 1.982e-01 ± 5.3e-02 | 4.849e-02 ± 8.5e-03 | **6.003e-03 ± 2.0e-03** | **2.103e-03 ± 8.9e-04** | **2.103e-03 ± 8.9e-04** | 4.311e-04 ± 3.2e-04 | 4.311e-04 ± 3.2e-04 | 1.416e-04 ± 1.4e-04 | 8.494e-04 |
| PFN | 30 | 1.982e-01 ± 5.3e-02 | 3.970e-02 ± 7.2e-03 | 1.373e-02 ± 2.4e-03 | 2.632e-03 ± 1.1e-03 | 2.420e-03 ± 1.1e-03 | **0.000e+00 ± 0.0e+00** | **0.000e+00 ± 0.0e+00** | **0.000e+00 ± 0.0e+00** | 0.000e+00 |
| ABLR | 30 | 1.327e-01 ± 2.2e-02 | 4.059e-02 ± 6.8e-03 | 2.088e-02 ± 2.3e-03 | 1.662e-02 ± 2.0e-03 | 1.590e-02 ± 2.0e-03 | 8.682e-03 ± 1.5e-03 | 6.873e-03 ± 1.6e-03 | 4.825e-03 ± 1.4e-03 | 2.111e-02 |
| RGPE | 30 | 8.999e-02 ± 2.9e-02 | 3.151e-02 ± 1.0e-02 | 7.900e-03 ± 1.9e-03 | 5.069e-03 ± 1.5e-03 | 3.748e-03 ± 9.1e-04 | 1.770e-03 ± 7.0e-04 | 8.534e-04 ± 4.6e-04 | 8.213e-04 ± 4.4e-04 | 4.770e-03 |
| MALIBO | 30 | **3.515e-02 ± 5.6e-03** | **2.441e-02 ± 3.1e-03** | 1.049e-02 ± 2.2e-03 | 2.957e-03 ± 7.4e-04 | 2.330e-03 ± 6.7e-04 | 5.630e-05 ± 3.9e-05 | **0.000e+00 ± 0.0e+00** | **0.000e+00 ± 0.0e+00** | 0.000e+00 |
| MetaGameBO (original) | 30 | 3.228e-01 ± 5.2e-02 | 4.845e-02 ± 5.7e-03 | 1.697e-02 ± 2.4e-03 | 6.708e-03 ± 1.1e-03 | 6.403e-03 ± 1.1e-03 | 1.655e-03 ± 5.3e-04 | 2.815e-05 ± 2.8e-05 | **0.000e+00 ± 0.0e+00** | 0.000e+00 |
| MetaGameBO (remake) | 30 | 2.703e-01 ± 4.7e-02 | 8.141e-02 ± 9.6e-03 | 1.890e-02 ± 2.7e-03 | 4.027e-03 ± 1.0e-03 | 3.757e-03 ± 9.9e-04 | 8.444e-05 ± 4.7e-05 | **0.000e+00 ± 0.0e+00** | **0.000e+00 ± 0.0e+00** | 0.000e+00 |

REFERENCE RESULTS supplied before the current MALIBO/PFN integration. Algorithm version is not verified; these are not new experiment results.
