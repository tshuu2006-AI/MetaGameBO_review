# Excess-loss task selection

The remake defaults to `kl_dro`. The separately wrapped upstream author implementation
remains the original baseline. `--task_selector cvar_kde` selects the previous KDE
leader in the remake; `GameConfig(task_level="erm")` still disables the leader.

## Kaggle commands (from repository root)

```bash
python kaggle_run.py --dry-run --benchmarks forrester --seeds 1 --task_selector kl_dro
python kaggle_run.py --benchmarks forrester hpobench nasbench201 hpob --seeds 5 --task_selector kl_dro --t_start 2.0 --t_end 0.25 --workers 2 --hours 11 -- --methods "MetaGameBO (remake)"
python kaggle_run.py --benchmarks forrester hpobench nasbench201 hpob --seeds 5 --task_selector cvar_kde --workers 2 --hours 11 -- --methods "MetaGameBO (remake)"
```

Forrester uses a separate classifier evaluation CLI. For AutoML-only invocations,
add `--gpu-workers 1` after `--` to limit GPU concurrency (default: two).

Each seed count means seeds `0..N-1`. Use `--hpob-groups` or the underlying
`--groups` to restrict targets. Heavy runs are intended for cloud execution.
No benchmark data are downloaded by `--dry-run`.

Outputs are under `/kaggle/working/results/kl_dro_T2_0.25_v1/` (or the corresponding
CVaR folder); outside Kaggle they default to `results/<configuration>/`.
Existing JSON successes are skipped. Each AutoML group retains a BO checkpoint
and writes each completed target immediately under `raw/<benchmark>/targets/`,
including its regret curve, training diagnostics and elapsed runtime.
The group retains a checkpoint
after meta-training, after completed targets, and periodically during BO.
Meta-training itself restarts if interrupted before its first checkpoint.
Forrester writes one atomic JSON per seed, with no mid-training resume.
Resume a previous Kaggle output with `--resume /kaggle/input/<dataset>/results`.
Configuration folders prevent mixing selector modes and temperature settings;
after changing other training settings use a fresh `--output` directory.
Mounted benchmark folders in `/kaggle/input` are copied to writable data storage;
missing data retain the existing download fallback.

The task network (the repository's `MetaNet`, a residual classifier equivalent
to ResFFN) and independent local fits automatically use CUDA if available.
The k-DPP follower and target adapter retain CPU execution. The trained network
is returned to CPU for compatibility with existing target adaptation/checkpoints.

KL-DRO splits by original observation ID, keeping duplicated utility rows
together. Each local fit uses the same architecture, Adam learning rate and
weighted BCE as meta-training. Its held-out loss is compared to the current
meta network on the same rows; tiny tasks use training-loss fallback.
The local constants are detached and cached once per meta-training call.
`MetaTrainConfig` exposes `device`, `local_max_iters=2000`,
`local_patience=100`, and `local_tol=1e-6`. A plateau in training loss stops the
fit; reaching the cap is explicitly reported by `local_converged=False`.
These empirical baselines are estimates, not guaranteed irreducible-noise floors.

Weights use population standard deviation and the specified cosine denominator
`total_steps` (the final executed step is `total_steps-1`). All tasks remain in
the KL-DRO leader; k-DPP still samples within each task. No extra task-count
division is applied to the weighted prediction loss. Entropy curves and their
mean over logged steps are stored alongside regret/training curves, device,
baseline values, convergence flags and wall-clock time in per-job JSON.

## Lightweight checks

```bash
python -m tests.smoke_kl_dro
python kaggle_run.py --dry-run --task_selector kl_dro --benchmarks forrester --seeds 1
python kaggle_run.py --dry-run --task_selector cvar_kde
```

The checks cover two-task interior weights, normalization, additive per-task
noise invariance, exact stopped-weight gradients, uniform degenerate weights,
and one-step synthetic training with the k-DPP follower in both selector modes.
