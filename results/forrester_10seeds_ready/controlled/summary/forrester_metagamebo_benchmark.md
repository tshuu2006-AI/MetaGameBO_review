# Forrester: MetaGameBO benchmark

Protocol: controlled. Final classifier weighted BCE; not target BO regret.

| Algorithm | Seeds | Train Avg Loss | Train CVaR0.8 | Held-out Avg Loss | Held-out CVaR0.8 |
|---|---|---|---|---|---|
| MetaGameBO Remake CVaR-KDE | 1/10 | 0.6892 (SE unavailable; n=1) | 0.8119 (SE unavailable; n=1) | 0.6518 (SE unavailable; n=1) | 0.9104 (SE unavailable; n=1) |
| MetaGameBO KL-DRO V1 | 1/10 | 0.7032 (SE unavailable; n=1) | 0.7726 (SE unavailable; n=1) | 0.6668 (SE unavailable; n=1) | 0.9427 (SE unavailable; n=1) |
| MetaGameBO KL-DRO V2 | 1/10 | 0.7026 (SE unavailable; n=1) | 0.7632 (SE unavailable; n=1) | 0.6732 (SE unavailable; n=1) | 0.9493 (SE unavailable; n=1) |
| MetaGameBO KL-DRO V2.1 | 1/10 | 0.7060 (SE unavailable; n=1) | 0.7725 (SE unavailable; n=1) | 0.6714 (SE unavailable; n=1) | 0.9555 (SE unavailable; n=1) |

SE uses sample standard deviation / sqrt(successful seeds). Missing and failed seeds are not substituted.
Only same-protocol results are aggregated. Runtime includes actual cache state; cold and warm local-fit timings are not equivalent.

