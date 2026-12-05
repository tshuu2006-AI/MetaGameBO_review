> REFERENCE RESULTS supplied before the current MALIBO/PFN integration. Algorithm version is not verified; these are not new experiment results.

## Forrester benchmark (paper Table 1)

Weighted BCE of the classifier on held-out samples of the 200 meta-training tasks (32 points each); mean ± standard error over seeds. Lower is better.

| Method | seeds | Average Loss ↓ | CVaR ↓ |
|---|---|---|---|
| Random | 10 | 0.8325 ± 0.01378 | 1.6132 ± 0.03474 |
| GP | 10 | 2.4916 ± 0.02908 | 4.6918 ± 0.05447 |
| LFBO | 10 | 0.5894 ± 0.01785 | 1.6356 ± 0.08188 |
| PFN | 10 | 0.9441 ± 0.01374 | 2.1988 ± 0.03519 |
| MALIBO | 10 | 0.5189 ± 0.01020 | 0.9985 ± 0.03768 |
| MetaGameBO (original) | 10 | **0.0169 ± 0.00167** | **0.0839 ± 0.00586** |
| MetaGameBO (remake) | 10 | 0.6313 ± 0.00929 | 0.9715 ± 0.02292 |

Relative to MALIBO (negative = lower loss):

- Random: average loss +60.4%, CVaR +61.6%
- GP: average loss +380.2%, CVaR +369.9%
- LFBO: average loss +13.6%, CVaR +63.8%
- PFN: average loss +81.9%, CVaR +120.2%
- MetaGameBO (original): average loss -96.7%, CVaR -91.6%
- MetaGameBO (remake): average loss +21.7%, CVaR -2.7%

Notes:
- Paper: MetaGameBO 0.0183 / 0.0934 (−95.7% average loss vs MALIBO 0.4277 / 0.8195).
- All methods use the LFBO/author labelling of Eq. (3): every good point appears as class 1 (EI weight) and as class 0, so the loss has an irreducible floor > 0.
- MetaGameBO (original) reports the author trainer's own held-out split; the other rows share one split per seed.
- Random, GP, LFBO and PFN are not meta-trained: each task's classifier is fitted on that task's training points only (≈ 25 points).
