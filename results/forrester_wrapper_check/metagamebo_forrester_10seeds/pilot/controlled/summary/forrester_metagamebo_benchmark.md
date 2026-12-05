# Forrester: MetaGameBO benchmark

Protocol: controlled. Final classifier weighted BCE; not target BO regret.

| Algorithm | Seeds | Train Avg Loss | Train CVaR0.8 | Held-out Avg Loss | Held-out CVaR0.8 |
|---|---|---|---|---|---|
| MetaGameBO Remake CVaR-KDE | 1/1 | 0.6648 (SE unavailable; n=1) | 0.7146 (SE unavailable; n=1) | 0.7996 (SE unavailable; n=1) | 0.9076 (SE unavailable; n=1) |
| MetaGameBO KL-DRO V1 | 1/1 | 0.6650 (SE unavailable; n=1) | 0.7142 (SE unavailable; n=1) | 0.7990 (SE unavailable; n=1) | 0.9061 (SE unavailable; n=1) |
| MetaGameBO KL-DRO V2 | 1/1 | 0.6650 (SE unavailable; n=1) | 0.7142 (SE unavailable; n=1) | 0.7990 (SE unavailable; n=1) | 0.9062 (SE unavailable; n=1) |
| MetaGameBO KL-DRO V2.1 | 1/1 | 0.6650 (SE unavailable; n=1) | 0.7142 (SE unavailable; n=1) | 0.7990 (SE unavailable; n=1) | 0.9061 (SE unavailable; n=1) |

SE uses sample standard deviation / sqrt(successful seeds). Missing and failed seeds are not substituted.
Only same-protocol results are aggregated. Runtime includes actual cache state; cold and warm local-fit timings are not equivalent.

