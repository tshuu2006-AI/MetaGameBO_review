## Forrester benchmark (paper Table 1)

Weighted BCE of the classifier on held-out samples of the 200 meta-training tasks (32 points each); mean ± standard error over seeds. Lower is better.

| Method | seeds | Average Loss ↓ | CVaR ↓ |
|---|---|---|---|
| MALIBO | 5 | **0.4149 ± 0.00337** | **0.7081 ± 0.00881** |
| PFN | 5 | 0.8963 ± 0.01715 | 1.9822 ± 0.10113 |
| MetaGameBO (original) | 5 | 0.6146 ± 0.04055 | 0.9239 ± 0.04016 |

Relative to MALIBO (negative = lower loss):

- PFN: average loss +116.0%, CVaR +179.9%
- MetaGameBO (original): average loss +48.1%, CVaR +30.5%

Notes:
- Paper: MetaGameBO 0.0183 / 0.0934 (−95.7% average loss vs MALIBO 0.4277 / 0.8195).
- All methods use the LFBO/author labelling of Eq. (3): every good point appears as class 1 (EI weight) and as class 0, so the loss has an irreducible floor > 0.
- MetaGameBO (original) reports the author trainer's own held-out split; the other rows share one split per seed.
- Random, GP, LFBO and PFN are not meta-trained: each task's classifier is fitted on that task's training points only (≈ 25 points).
