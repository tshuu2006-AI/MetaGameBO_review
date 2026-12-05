# Direct comparison versus same-protocol A

Loss columns use all successful seeds; improvement and wins use only compatible paired seeds. Positive improvement means lower proposed loss.

| Algorithm | Avg Loss | CVaR0.8 | Avg Improvement (%) | CVaR Improvement (%) | Win Seeds (Avg / CVaR) |
|---|---|---|---|---|---|
| MetaGameBO Remake CVaR-KDE | 0.6518 (SE unavailable; n=1) | 0.9104 (SE unavailable; n=1) | — | — | — / — |
| MetaGameBO KL-DRO V1 | 0.6668 (SE unavailable; n=1) | 0.9427 (SE unavailable; n=1) | -2.31 | -3.56 | 0/1 / 0/1 |
| MetaGameBO KL-DRO V2 | 0.6732 (SE unavailable; n=1) | 0.9493 (SE unavailable; n=1) | -3.28 | -4.28 | 0/1 / 0/1 |
| MetaGameBO KL-DRO V2.1 | 0.6714 (SE unavailable; n=1) | 0.9555 (SE unavailable; n=1) | -3.01 | -4.95 | 0/1 / 0/1 |

## Paired details

Difference = proposed minus baseline. CI: two-sided Student-t 95%, descriptive (no multiplicity adjustment).

| Algorithm | Metric | Paired seeds | Difference | Improvement (%) | Wins / losses / ties | 95% CI |
|---|---|---|---|---|---|---|
| MetaGameBO KL-DRO V1 | val_avg | 1 | 0.015055421011720749 | -2.309951984307369 | 0 / 1 / 0 | [None, None] |
| MetaGameBO KL-DRO V1 | val_cvar | 1 | 0.03238763238867315 | -3.557677621844459 | 0 / 1 / 0 | [None, None] |
| MetaGameBO KL-DRO V2 | val_avg | 1 | 0.021395825683900527 | -3.2827597418859416 | 0 / 1 / 0 | [None, None] |
| MetaGameBO KL-DRO V2 | val_cvar | 1 | 0.03893889606055512 | -4.277312940677096 | 0 / 1 / 0 | [None, None] |
| MetaGameBO KL-DRO V2.1 | val_avg | 1 | 0.019624911400265455 | -3.011048511735922 | 0 / 1 / 0 | [None, None] |
| MetaGameBO KL-DRO V2.1 | val_cvar | 1 | 0.0451055160484356 | -4.954696383530232 | 0 / 1 / 0 | [None, None] |
