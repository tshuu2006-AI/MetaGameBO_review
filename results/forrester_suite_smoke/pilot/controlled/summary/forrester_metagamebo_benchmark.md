# Forrester: MetaGameBO benchmark

Protocol: controlled. Final classifier weighted BCE; not target BO regret.

| Algorithm | Seeds | Train Avg Loss | Train CVaR0.8 | Held-out Avg Loss | Held-out CVaR0.8 |
|---|---|---|---|---|---|
| MetaGameBO Remake CVaR-KDE | 1/1 | 0.6936 (SE unavailable; n=1) | 0.7858 (SE unavailable; n=1) | 0.6404 (SE unavailable; n=1) | 1.2019 (SE unavailable; n=1) |
| MetaGameBO KL-DRO V1 | 1/1 | 0.6940 (SE unavailable; n=1) | 0.7852 (SE unavailable; n=1) | 0.6401 (SE unavailable; n=1) | 1.1916 (SE unavailable; n=1) |
| MetaGameBO KL-DRO V2 | 1/1 | 0.6940 (SE unavailable; n=1) | 0.7852 (SE unavailable; n=1) | 0.6402 (SE unavailable; n=1) | 1.1916 (SE unavailable; n=1) |
| MetaGameBO KL-DRO V2.1 | 1/1 | 0.6940 (SE unavailable; n=1) | 0.7852 (SE unavailable; n=1) | 0.6402 (SE unavailable; n=1) | 1.1915 (SE unavailable; n=1) |

SE uses sample standard deviation / sqrt(successful seeds). Missing and failed seeds are not substituted.
Only same-protocol results are aggregated. Runtime includes actual cache state; cold and warm local-fit timings are not equivalent.
