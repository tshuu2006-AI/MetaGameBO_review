# Forrester: MetaGameBO benchmark

Protocol: historical. Final classifier weighted BCE; not target BO regret.

| Algorithm | Seeds | Train Avg Loss | Train CVaR0.8 | Held-out Avg Loss | Held-out CVaR0.8 |
|---|---|---|---|---|---|
| MetaGameBO Remake CVaR-KDE | 1/1 | 0.6713 (SE unavailable; n=1) | 0.7138 (SE unavailable; n=1) | 0.8038 (SE unavailable; n=1) | 0.9117 (SE unavailable; n=1) |
| MetaGameBO KL-DRO V1 | 1/1 | 0.6712 (SE unavailable; n=1) | 0.7139 (SE unavailable; n=1) | 0.8040 (SE unavailable; n=1) | 0.9123 (SE unavailable; n=1) |
| MetaGameBO KL-DRO V2 | 1/1 | 0.6712 (SE unavailable; n=1) | 0.7140 (SE unavailable; n=1) | 0.8039 (SE unavailable; n=1) | 0.9126 (SE unavailable; n=1) |
| MetaGameBO KL-DRO V2.1 | 1/1 | 0.6712 (SE unavailable; n=1) | 0.7139 (SE unavailable; n=1) | 0.8040 (SE unavailable; n=1) | 0.9123 (SE unavailable; n=1) |

SE uses sample standard deviation / sqrt(successful seeds). Missing and failed seeds are not substituted.
Only same-protocol results are aggregated. Runtime includes actual cache state; cold and warm local-fit timings are not equivalent.

