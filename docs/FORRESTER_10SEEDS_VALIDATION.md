# Validation and change log — Forrester 10-seed suite

Date: 2026-12-02, Asia/Bangkok user context. All new local training below is smoke
or regression testing, not a full 10-seed benchmark.

## Verified work

- Historical raw JSON contains seeds 0..9.
- Both supplied V2 archives were inspected, including archived source/configs.
- Four complete controlled seed-0 runs were imported: A, E, I20, I21. Duplicate
  copies were preserved/deduplicated; historical runs lacking sufficient
  configuration metadata were not promoted to controlled results.
- `python -m unittest discover -s tests -q`: 29 tests passed in 4.031 seconds
  of test execution. Existing V1/CVaR smoke also passed.
- Eight native smoke runs (A/E/I20/I21, controlled and historical) completed.
  They use three tasks, 32 observations, three meta steps, two-step local-fit
  caps and a tiny network, and are stored below a separate `pilot/` root.
- Historical seed7/task173 has no validation rows in the full 200x32 split.
  A three-step regression with 200 tasks verified preserving this absence as
  JSON null while retaining historical nanmean/CVaR behavior. It is not a
  2000-step experiment or an imputed validation loss.
- Shared controlled split and initial network fingerprints were checked across
  policies. Incorrect split metadata, incomplete logs and mismatched configs are
  rejected by completed-result validation.
- Historical row masks match the legacy prepare_meta_data mask across all
  primary and optional policies; controlled IDs are disjoint.
- Checkpoint replay and local-cache reuse tests from V2 continue to pass.
- Actual parser/wrapper smoke executed with `--forrester-10seeds --protocol both`.
- Partial imported results generated the requested four-panel PNG/PDF and
  diagnostics. The four-panel PNG was visually inspected: four readable panels,
  correct methods only, and explicit n=1/10 title/legend with no fabricated SE.
- Compile and whitespace checks passed.

## Source changes in this iteration

- `models/malibo/training.py`: adds explicit `split_mode` and extracts existing
  split code into `prepare_episode_data`; algorithmic math/Adam/follower steps
  are unchanged. Old entrypoints keep their previous default behavior.
- `experiments/forrester_suite_config.py`: frozen A/E/I20/I21/C/D settings,
  implementation-default introspection, dataset/split/initialization hashes.
- `experiments/forrester_suite_import.py`: read-only archive inventory and audited
  completed-result migration with original config, source and payload evidence.
- `experiments/forrester_suite_report.py`: strict validation, per-seed/paired
  statistics, historical absence handling, Markdown/CSV and figures.
- `experiments/forrester_10seeds.py`: paired seed-first scheduling, explicit
  protocols, seed subsets/ranges, resume, failure counts, cache migration and
  soft time-budget termination.
- `kaggle_run.py`: explicit `--forrester-10seeds` route. It does not install or
  download Original/PFN or unrelated benchmark data on this route.
- `tests/test_forrester_suite.py`: experiment-level regression checks.
- `scripts/package_forrester_10seeds.py`, `kaggle_forrester_10seeds.ipynb`,
  `configs/forrester_10seeds.json`, README and guide: reproducible deployment and
  documentation of conditions/limitations.

Task-weighting V1/V2/V2.1, architecture, utility labels, k-DPP, multiplicative
updates, optimizer/loss and target adaptation were not changed in this iteration.
The previous verified k-DPP numerical fix remains shared by compared methods;
this is not a byte-for-byte restoration of every historical failing code path.

## Not claimed

No complete new 40-run or 80-run benchmark was executed here. GPU/T4 execution
of the new suite still needs the Kaggle run. The available main dataset has only
one seed per primary controlled variant, so SE/CI are unavailable. V2.1 should
not be declared superior or inferior on ten seeds before those runs finish.

The exact historical split and complete 200-task validation are incompatible
for seed7. This limitation is explicit; controlled is the primary scientific
comparison. Several named historical documents/images were not located; see
the protocol guide for the inventory rather than inferred settings.

Reuse of old source-verified runs reconstructs data/split/initialization evidence
from seed. Original archives did not contain those new hashes. Cross-version
PyTorch/hardware bitwise equivalence is not guaranteed. Imported training
checkpoints are not deserialized or migrated. Cold-fit and cache-hit runtimes
must be interpreted separately.
