# ESS-Constrained Excess-Loss Annealed KL-DRO V2

## Scope and motivation

The scientific comparison is among task policies inside the same Remake.
No Original implementation, architecture, embeddings, Laplace adaptation,
Thompson sampling, utility definition, or gradient boosting was modified for V2.
This change does not claim improved empirical performance.

For two distinct excess losses, population standardization in V1 produces
approximately (-1,1) even if their absolute difference is tiny. At T=0.25,
the larger weight is approximately 0.999665. For many tasks a large standardized
outlier can similarly dominate. Positive mathematical weights do not ensure
meaningful participation; floating-point softmax can even underflow to zero.

## Scores and baseline estimation

Let d_i=L_i-L_i^local, retaining its sign. A negative excess loss is admissible:
the shared model may outperform a finite-budget local fit. Local validation loss
is an empirical difficulty reference, not an identified aleatoric-noise floor.

For V2, s=max(std_population(d), scale_floor, epsilon),
z_i=(d_i-mean(d))/s, optionally clipped to [-z_clip,z_clip]. With the default
positive scale_floor, insignificant absolute differences remain insignificant.
No normalization uses centered raw/excess scores (centering leaves Gibbs weights
unchanged). Raw-loss mode bypasses local fits entirely.
Explicit `scale_floor=0` with normalization enabled selects V1's std+epsilon
normalizer and its near-zero-variance guard. With no clipping, no mixing,
no adaptive ESS, and the V1 schedule this recovers the historical V1 weights.

For very large finite scores, the implementation rescales before computing
moments to avoid overflow. Nonfinite inputs or overflow in excess subtraction
raise contextual errors; they are not replaced by constants. Standardization and
clipping are policies, not a universal scale-invariant guarantee: scale_floor
deliberately introduces an absolute scale in weighted-BCE units.

Local and meta leader losses use the same held-out observation IDs, labels,
utility weights and per-task mean normalization. For fewer than three original
observations or no validation split, both use training rows for that task.
Local models use the same residual MetaNet and Adam learning rate, deterministic
task seeds and plateau stopping. Fit caps and convergence flags are exported.
Each cached task baseline is keyed by data arrays, task indices, split, seed,
network and training configuration and relevant source hashes. The cache is
reused across policies with matching training settings. Target-test data never
enter these fits. Cache hits avoid refitting; they do not prove convergence.

## Mixed Gibbs weights and ESS

At scheduled temperature T_s, define

q_i(T)=exp(z_i/T)/sum_j exp(z_j/T),
p_i(T)=(1-lambda)q_i(T)+lambda/M.

The executed prediction loss is sum_i stopgrad(p_i) L_i^follower, with no
additional division by M. The sample follower remains the existing k-DPP
estimator, including its existing importance correction and normalization.
Consequently an exact unbiased full-task-loss gradient is not asserted.

For any finite input, lambda>0 guarantees p_i>=lambda/M for the task policy.
ESS(p)=1/sum_i p_i^2 and nESS=ESS/M. ESS does not individually lower-bound
every task's weight; the uniform mixture supplies that separate guarantee.
Neither constraint guarantees nonzero parameter updates for every task, good
task coverage in target space, generalization, or lower regret.

The scheduled cosine is T_s=T_end+(T_start-T_end)(1+cos(pi*t/T_total))/2.
The executed steps end at t=T_total-1, preserving V1's denominator convention.
V2 defaults: T_start=2, T_end=0.75, T_max=100, scale_floor=0.05,
z_clip=3, lambda=0.2, rho=0.5, small-task rho=0.75 for M<=5,
50 bisection iterations, ESS tolerance=1e-6. These are initial settings, not
benchmark-tuned optima. For small collections the larger configured ratio is
used. With adaptive ESS enabled and M>=2, the target is strictly above 1 by
more than the search tolerance, even if the configured ratios are zero.
For M=1 the weight is exactly 1. Equal scores return uniform weights without
temperature search.

## Why bisection is justified

Fix scores z throughout a leader step and let beta=1/T. Write
S2(beta)=sum_i q_i(beta)^2 and r_i=q_i^2/S2. Differentiation gives

d S2/d beta = 2 S2 (E_r[z]-E_q[z]) >= 0.

The inequality follows because r is an additional increasing exponential tilt
of q; equivalently the covariance of z and exp(beta*z) under q is nonnegative
for beta>=0. Thus S2 decreases with T. Uniform mixing gives exactly

sum_i p_i^2=(1-lambda)^2 S2+(2lambda-lambda^2)/M.

Therefore ESS of the **final mixed weights** is nondecreasing with T. It is
constant for identical scores or lambda=1, and strictly increasing otherwise
for distinct finite scores and lambda<1. This argument holds for clipped or
normalized scores only when those scores are frozen during the temperature
search, as implemented. It is not a statement about ESS over training time.

The solver tests T_s first, doubles the upper endpoint until feasible or T_max,
then bisects the feasible bracket. It returns the feasible upper endpoint with
ESS acceptance tolerance and relative temperature tolerance. It approximates
the smallest feasible temperature in [T_s,T_max]; no exact real-arithmetic
minimality is claimed after finite iterations.

If T_max is infeasible, the solver explicitly records
`temperature_max_infeasible_uniform` and returns uniform weights. That fallback
satisfies the participation constraint but is **not** the Gibbs distribution at
the logged T_max. In particular ESS_target=M generally requires infinite
temperature for unequal scores unless lambda=1. This is an expected infeasibility.

## Relationship to KL-DRO and ERM

For fixed T>0 and fixed local baselines, the unnormalized excess-loss objective

J(theta,T)=sup_q {sum_i q_i d_i(theta)-T KL(q||u)}
          =T log[(1/M) sum_i exp(d_i(theta)/T)]

has a unique Gibbs maximizer and envelope gradient sum_i q_i grad L_i.
The scalar value can be computed stably with logsumexp.
For lambda fixed, (1-lambda)J + lambda mean_i L_i has gradient using the
mixed weights p, under these same fixed-temperature, same-loss assumptions.
This is the precise ERM/KL-DRO mixture interpretation.

In actual V2, detached standardized/clipped validation scores select weights
for a training-based follower, and T is itself adapted to ESS. Those departures
do not automatically give the exact gradient of J, a single scalar potential,
the Hessian formula of fixed-temperature logsumexp, or convergence guarantees.
V2 is an alternating optimization procedure with an ESS-constrained Gibbs
task-weighting policy. Stop-gradient implements the specified policy update;
it is not a proof of an envelope theorem for every modified score.

## Numerical audit and shared fixes

The historical Gaussian-KDE routine uses a 1000-point grid clipped to the
observed loss range, not unconstrained root finding. Its empty-set fallback is
already present. Thus the theoretical KDE boundary-spillover argument explains
a distortion but not an observed empty set in this implementation.

A verified independent failure exists in diagonal k-DPP: for n=512, k=204,
10 weights of 1000 and 502 weights of 0.001, the rescaled elementary symmetric
partition underflows to zero; marginals become 0/0. An exact log-domain dynamic
program is now used when the ordinary partition/tables are invalid or subnormal.
It samples the same product-weight distribution. Tests compare ordinary/log
marginals and verify finite marginals summing to k for the failing example.
This fix applies to every compared Remake variant. It does not establish the
cause of historical Kaggle failures without those runs' traces.

Stable BCE-with-logits and softmax are retained. Source inputs, utility/sample
weights, task losses, local validation losses, gradients, parameters and Adam
states are checked for finite values. Gradient norm clipping defaults to 1 in
the controlled runner and is disabled by default for historical reproduction.
Failures report seed, iteration, operation and task/index context when available;
raw JSON preserves the exception and traceback. No nan_to_num or silent seed
replacement is used. Missing validation rows use explicit row-presence masks;
observed nonfinite validation losses raise rather than falling back to training.

## Controlled versus historical protocol

Historical A retains row-level validation splitting and original empirical
top-floor-count CVaR reporting. Historical E retains the V1 grouped-observation
split and signed excess policy with Z-score denominator std+1e-8 and T_end=0.25.
They are not a scientifically controlled paired comparison. Both retain shared
defensive checks and the verified k-DPP correction, so bitwise reproduction of a
previous numerically failing run is not promised.

The controlled runner applies grouped-observation validation splits, the same
model initialization, optimizer, budgets, utility definition, sample mechanism
and gradient clipping to every variant. All leaders read the same validation
rows (with explicit tiny-task training fallback). Local fitting preserves the
global RNG state, so adding baseline estimation does not change initial weights
or the random stream before meta-training. Subsequent follower trajectories can
differ because selected tasks and training dynamics legitimately differ.

Controlled empirical CVaR uses fractional tail mass: sort losses descending,
let k=(1-alpha)M, and average the first floor(k) losses plus the fractional
weight of the next loss, divided by k. Historical CVaR remains separately
available in models.base.cvar; historical metrics are never overwritten.

Forrester's main output is held-out classifier weighted BCE, not target BO
regret. Optional target BO uses independent tasks, matched random initial points,
fixed budgets and the unchanged target adapter. Its regret curves, final and
trajectory-mean regret, warm-start and fixed-budget values are exported separately.
Classifier summaries show successful, failed and incomplete counts, mean and
standard error, with paired differences from A on common successful seeds.
SE is undefined (null) for a single successful seed. Failures are never hidden
by substituting successful seeds.

## Ablations, complexity and hypotheses

See `configs/forrester_kl_dro_v2.json` and the runner's serialized config.json.
A: CVaR-KDE; B: uniform task weighting with k-DPP retained;
C: raw scores, fixed T=2; D: excess scores, fixed T=2;
E: exact V1 task policy; F: stable normalized/clipped scores with T_end=0.75;
G: F+uniform mixture; H: F+ESS; I: F+mixture+ESS.
Policy overrides apply to modular C/D/F/G/H/I; A/B/E are fixed references.

Task scoring costs O(M), ESS evaluation O(M), and adaptive search O(M(B+K))
for B bracket expansions and K bisections, with O(M) working memory. It is
not simply O(M) with a universal unit constant. Local fitting cost is separate
and can dominate, especially for 200 tasks. k-DPP retains its existing sampling
cost; its log fallback requires O(n*k) table space/time, plus marginals.

Hypotheses requiring cloud validation: better task participation; lower
variance from near-equal scores; fewer numerical failures; possibly improved
classifier tail loss and target regret. The ESS constraint can also weaken
useful hard-task emphasis, uniform mixing can dilute rare-task adaptation,
and noisy/misspecified local fits can worsen excess rankings. Better metric
values are not mathematically guaranteed. Historical loss thresholds are
references, not acceptance criteria or tuning targets on target-test tasks.

## Migration and execution limits

Use `kaggle_run.py --benchmarks forrester --forrester-v2` for the new runner.
The old `--task_selector kl_dro` still selects V1; `cvar_kde` remains available.
Resume folders and per-run hashes isolate policies, budgets, pilot settings and
relevant source versions. Atomic training checkpoints save model/Adam state,
sample selector/RNG, torch RNG and logs. They resume at completed gradient steps.
Completed local tasks are cached; an interrupted local fit restarts that one task.
Optional BO resumes at completed targets, not inside a running target.
SIGTERM/SIGINT and soft deadlines request a checkpoint at a safe training boundary;
a hard kill can lose work since the last checkpoint. Exact GPU/CPU cross-device
bitwise replay is not guaranteed. This iteration prioritizes Forrester; legacy
AutoML runners remain separate and should not be presented as V2 controlled
results until they receive an equivalently audited experiment protocol.
