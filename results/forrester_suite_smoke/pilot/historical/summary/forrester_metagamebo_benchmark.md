# Forrester: MetaGameBO benchmark

Protocol: historical. Final classifier weighted BCE; not target BO regret.

| Algorithm | Seeds | Train Avg Loss | Train CVaR0.8 | Held-out Avg Loss | Held-out CVaR0.8 |
|---|---|---|---|---|---|
| MetaGameBO Remake CVaR-KDE | 0/1 | — | — | — | — |
| MetaGameBO KL-DRO V1 | 0/1 | — | — | — | — |
| MetaGameBO KL-DRO V2 | 0/1 | — | — | — | — |
| MetaGameBO KL-DRO V2.1 | 0/1 | — | — | — | — |

SE uses sample standard deviation / sqrt(successful seeds). Missing and failed seeds are not substituted.
Only same-protocol results are aggregated. Runtime includes actual cache state; cold and warm local-fit timings are not equivalent.
