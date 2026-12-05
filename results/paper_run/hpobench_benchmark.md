## HPOBench benchmark

Normalised simple regret (lower is better), mean ± standard error over (target task × seed) runs. CVaR0.8 = mean of the worst 20% final regrets.

| Method | runs | step 1 | step 10 | step 50 | step 100 | step 200 | step 300 | step 500 | CVaR0.8 (final) |
|---|---|---|---|---|---|---|---|---|---|
| ABLR | 20 | 1.751e-04 ± 5.8e-05 | 5.988e-05 ± 2.4e-05 | 2.877e-05 ± 1.2e-05 | 1.749e-05 ± 8.1e-06 | 1.155e-05 ± 5.4e-06 | 9.274e-06 ± 4.2e-06 | 7.732e-06 ± 3.5e-06 | 4.089e-05 |
| Random | 20 | 2.415e-04 ± 6.5e-05 | 4.989e-05 ± 2.1e-05 | 2.000e-05 ± 8.4e-06 | 1.246e-05 ± 5.3e-06 | 1.147e-05 ± 5.0e-06 | 9.749e-06 ± 3.9e-06 | 9.739e-06 ± 3.9e-06 | 4.378e-05 |
| GP | 20 | 2.415e-04 ± 6.5e-05 | 4.312e-05 ± 1.8e-05 | 4.579e-06 ± 3.3e-06 | 5.878e-07 ± 3.7e-07 | 3.081e-07 ± 1.8e-07 | 1.067e-07 ± 5.3e-08 | 8.966e-08 ± 4.5e-08 | 4.938e-07 |
| LFBO | 20 | 2.415e-04 ± 6.5e-05 | 4.237e-05 ± 1.8e-05 | 2.186e-06 ± 1.7e-06 | 2.490e-07 ± 1.5e-07 | 2.626e-08 ± 1.4e-08 | 1.747e-08 ± 1.2e-08 | 1.747e-08 ± 1.2e-08 | 1.165e-07 |
| RGPE | 20 | 1.609e-04 ± 6.8e-05 | 3.427e-05 ± 1.4e-05 | 4.615e-06 ± 2.6e-06 | 1.579e-06 ± 1.1e-06 | 5.555e-07 ± 4.9e-07 | 2.354e-07 ± 1.7e-07 | 6.435e-08 ± 3.9e-08 | 4.251e-07 |
| PFN | 20 | 6.871e-05 ± 2.7e-05 | 6.797e-05 ± 2.7e-05 | 6.761e-05 ± 2.7e-05 | 6.290e-05 ± 2.5e-05 | 5.745e-05 ± 2.3e-05 | 5.546e-05 ± 2.2e-05 | 4.942e-05 ± 2.0e-05 | 2.297e-04 |
| MALIBO | 20 | **4.937e-05 ± 2.0e-05** | 2.052e-05 ± 9.4e-06 | **1.877e-06 ± 1.2e-06** | **5.395e-08 ± 3.2e-08** | 2.808e-08 ± 2.1e-08 | 8.735e-09 ± 8.7e-09 | 8.735e-09 ± 8.7e-09 | 5.823e-08 |
| MetaGameBO (original) | 20 | 9.025e-05 ± 3.2e-05 | 3.628e-05 ± 1.7e-05 | 4.196e-06 ± 2.2e-06 | 1.815e-06 ± 8.1e-07 | 2.582e-08 ± 1.9e-08 | **0.000e+00 ± 0.0e+00** | **0.000e+00 ± 0.0e+00** | 0.000e+00 |
| MetaGameBO (remake) | 20 | 5.390e-05 ± 2.0e-05 | **1.977e-05 ± 8.9e-06** | 2.376e-06 ± 1.0e-06 | 3.666e-07 ± 1.7e-07 | **1.747e-08 ± 1.2e-08** | 1.710e-08 ± 1.2e-08 | **0.000e+00 ± 0.0e+00** | 0.000e+00 |

Setting: leave-one-task-out over protein, naval, parkinsons, slice; 512 meta points per source task; regret normalised by the min/max of the full table (diverged configurations make the max very large, hence the tiny regrets, as in the paper's figure).
