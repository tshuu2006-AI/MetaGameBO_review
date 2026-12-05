## NASBench201 benchmark

Normalised simple regret (lower is better), mean ± standard error over (target task × seed) runs. CVaR0.8 = mean of the worst 20% final regrets.

| Method | runs | step 1 | CVaR0.8 (final) |
|---|---|---|---|
| Random | 1 | **6.262e-03 ± 0.0e+00** | 6.262e-03 |
| PFN | 1 | 4.822e-02 ± 0.0e+00 | 1.023e-02 |

Setting: leave-one-task-out over cifar10, cifar100, ImageNet16-120; 512 meta cells per source task; cells encoded as 6 operation indices (PFN accepts at most 18 inputs).
