# Pre-change audit and evidence limits

Audited the task-weighting module, shared MALIBO training loop and residual
network, utility labels/weights, KDE and k-DPP implementation, model adapter
interfaces, experiment entrypoints, Kaggle pipeline, tests and project reports.
`main.py` is an unused PyCharm sample. No `configs/` folder existed before V2.
The weakness note supplied in Downloads was read during the V1 work; its ideal
KL-DRO claims require the qualifications in the V2 theoretical document.

`C:/Users/Admin/Downloads/results.zip` contains raw historical Forrester Remake
seeds 0 through 9 and a historical report gives 0.6313 +/- 0.00929 average loss,
0.9715 +/- 0.02292 CVaR. The archive's inspected Remake rows do not contain
task_entropy traces or V1 selector configuration tags. No matching V1 archive
supporting 0.7303/1.1039, five collapsed seeds, or four nonfinite HPOBench
errors was identified in the supplied archive. Those remain user-reported
observations; they are not independently verified experimental conclusions.

The previous code has different splits for CVaR and V1: pooled reweighted rows
versus grouped original-observation IDs. This invalidates an unqualified paired
comparison of historical summary values. The controlled runner shares the
grouped split, initialization, budgets and weighted-BCE evaluation across A-I.

Verified numerical regression before correction:

```
n=512; k=204
w = [1000]*10 + [0.001]*502
ordinary elementary-symmetric partition = 0.0
finite marginals = False; marginal sum = NaN
```

This is a demonstrated underflow path, not a proven attribution of unavailable
historical failure traces. The fix preserves the diagonal k-DPP distribution
using log-domain dynamic programming only for numerically degenerate tables.

V1 additionally masks all nonfinite held-out losses with training losses via
`np.where(isfinite(...))`, obscuring the distinction between missing rows and
actual nonfinite predictions. The revised code uses explicit task-row presence
and raises on nonfinite predictions for present validation tasks.

The original model implementation is outside the requested research scope and
was not modified. Smoke results are isolated from historical and main outputs.
