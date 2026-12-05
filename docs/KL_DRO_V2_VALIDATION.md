# Actual validation and modified components

Validation date: 2026-12-02 (user timezone Asia/Bangkok). Local environment: CPU.

Completed checks:

- `python -m unittest discover -s tests -q`: 20 tests passed, 3.164 seconds
  of test execution on the final source revision (Python/import startup excluded).
- Existing `python -m tests.smoke_kl_dro`: passed for V1 and CVaR with k-DPP.
- All nine A-I Forrester pilot variants: completed successfully with one seed,
  eight tasks, 12 points/task, 10 meta steps, 20-step-capped local fits.
- Repeating the identical all-variant pilot: all nine jobs skipped as successful.
- Optional target-BO pilot: B, one target, budget six, completed successfully.
- Kaggle wrapper `--benchmarks forrester --forrester-v2 --dry-run`: completed
  A/E/I through the actual argument parser.
- Compile checks and `git diff --check`: passed.

The 20 tests cover finite/normalized weights, mixture floor, feasible ESS,
infeasible-temperature fallback, uniform/single/two/three/200-task cases,
tiny and extreme differences, signed excess, nonfinite rejection, monotonic ESS,
minimal feasible search temperature, configuration validation, noise-offset
invariance, stopped-weight gradients, V1 policy recovery to floating-point
precision, fractional CVaR, deterministic replay, local baseline cache reuse,
matching completed-result checks, equal initial controlled validation losses,
and k-DPP underflow/log-domain regression. Related assertions share test methods.

Checkpoint replay with the k-DPP follower produced parameters exactly equal to
uninterrupted CPU training. GPU/T4 execution and cross-device checkpoint replay
have not been tested here. No heavy/main Forrester experiment or AutoML suite
was executed locally. Pilot local fits reached their small artificial cap and
are logged as not converged; pilot losses are not scientific comparison results.

## Changed/added source

| Component | Purpose |
|---|---|
| `models/metagamebo_remake/task_weighting.py` | Retained V1; modular V2 normalization, mixture, ESS solver, diagnostics and A-I presets |
| `models/metagamebo_remake/model.py` | Configurable V2/ERM task policy with unchanged sample follower |
| `models/metagamebo_remake/game.py` | Contextual checks for task losses, sample weights, marginals and multiplicative updates |
| `models/metagamebo_remake/kdpp.py` | Verified zero-partition underflow correction using exact log-domain diagonal DP |
| `models/malibo/training.py` | Shared controlled split, baseline caches, finite checks, clipping, diagnostics and resumable gradient steps |
| `models/malibo/runtime.py` | Contextual numerical checks, atomic state, source/data/config fingerprints |
| `models/metrics.py` | Fractional-tail empirical CVaR for controlled reporting; historical CVaR unchanged |
| `experiments/forrester_robust.py` | Remake-only controlled runner, independent A-I policies, raw/paired summaries and optional separate target BO |
| `kaggle_run.py` | Explicit Forrester V2 route, no Original/PFN/data downloads on that route |
| `tests/test_kl_dro_v2.py` | Unit and regression/integration checks |
| `scripts/package_kaggle_v2.py` | Source-only Kaggle ZIP, excluding datasets/environments/weights/results |
| `configs/forrester_kl_dro_v2.json` | Documented pilot/main/ablation reference manifest |
| `README.md`, `docs/KL_DRO_V2_*.md` | Commands, audit, mathematical assumptions, limitations, migration and verification |

Original architecture, embeddings, utility labels, Laplace approximation,
Thompson sampling, gradient boosting and benchmark data definitions were not
changed for V2. No GitHub push or external Kaggle execution was performed.

Remaining empirical work: run the controlled main Forrester comparison on Kaggle,
increase matched seed count, inspect task participation/baseline convergence and
failure rates, then evaluate optional independent-target BO. Select any new
hyperparameters using a separately declared meta-validation procedure, not
target-test regret or the historical summary thresholds.
