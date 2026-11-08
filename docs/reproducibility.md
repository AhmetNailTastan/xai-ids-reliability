# Reproducibility scope

## Available without private inputs

`python scripts/verify_results.py` checks the 18 included aggregate assets against their manifest, verifies CSV row counts, and checks RQ2/RQ3 out-of-sample and RQ4 mask-sensitivity summaries. `python scripts/plot_figures.py` recreates the four included figures from aggregate CSVs. `python scripts/verify_repository.py --quick` checks source syntax, output-free notebook structure, and aggregate assets using only the standard library.

With the pinned dependencies installed, `python scripts/verify_repository.py` also runs pytest, a synthetic SHAP/LIME API check, and figure generation. The synthetic check is not a manuscript estimate. Reports and regenerated figures are stored in ignored directories.

The supplementary file contains Tables S1-S26. Included aggregate CSVs support selected printed-value checks, but they do not independently reconstruct all 26 tables from raw experiments. In particular, configuration records and analyses based on row-level explanations, checkpoint predictions, or bootstrap draws require author-held inputs. Passing the repository checks must not be interpreted as a full S1-S26 experiment replay.

## Requires original inputs

| Stage | Additional inputs |
| --- | --- |
| Fold-safe training (`06`-`08`) | Original CIC-IDS-2017 and Edge-IIoTset files; suitable compute resources. |
| SHAP/LIME and RQ1-RQ3 (`09`) | Training outputs, reference selections, fold preprocessors, and background transforms. |
| RQ4 classical checkpoint replay | Trusted model bundles, reference transforms, importance checkpoints, masking plan, and saved RQ4 checkpoints. |
| RQ4 one-hot-group-valid mask sensitivity | Original Edge-IIoTset raw data, trusted seed-0/fold-0 model and preprocessing assets, fixed RQ4 rankings and checkpoint predictions; the held-out option also needs the original held-out prediction archive. |
| RQ5 and final synthesis | Trained models, clean explanations, locked protocols, and earlier RQ1-RQ5 outputs. |

The focused [Edge-IIoT Decision Tree replays](replay.md) start from the original raw CSV. They check 50 seed/fold classification results or one RQ1 Table 6 cell, not the whole study. The author's second-computer reports recorded 50/50 fold matches and a full 500-reference, ten-repeat RQ1 cell whose observed values and paired bootstrap confidence intervals matched the frozen targets to `1.1102230246251565e-16`. A separate clean clone of commit `ecf30051ef908c3c0e5864c847b373a11eb4b4be` was also checked on that computer on 18 October 2026: the pinned installation, 17 tests, bundled-asset checks, aggregate paper-number audit, and 50-fold raw-data Decision Tree replay passed. These author-held reports do not establish raw-data reproduction of the remaining XAI analyses; neither the raw data nor the newly generated checkpoint tree is included here.

## Interpretation limits

- The numbered notebooks record research steps and cross-cell state, not a clean-kernel, one-command pipeline. Some companion scripts are intended for `%run -i` within a live notebook kernel.
- The original `09` notebook references an RQ4 classical driver definition not saved there. `scripts/rq4_classical_replay.py` independently checks locked classical deletion checkpoints; it does not regenerate SHAP/LIME from raw data.
- The earlier RQ2/RQ3 out-of-sample values in `results/oos_sensitivity/` are descriptive. The new RQ3 analysis in `results/rq3_oos_inference/` excludes the asymmetric seed-0 anchor and resamples the nine complete seed clusters. Its 10,000-draw intervals are conditional on the same 100 reference rows, exploratory, and not adjusted across scopes or estimands. The original all-pair intervals do not apply to the held-out vertices.
- Recomputing the new RQ3 intervals from private pairwise and fold-split checkpoints requires `python scripts/rq3_oos_seed_bootstrap.py --source-root PATH --output EMPTY_DIR`. A public clone can verify the included aggregate results and regenerate Figure 2, but cannot reconstruct the original pairwise arrays or full bootstrap draws.
- Recomputing the post hoc RQ4 mask sensitivity requires `python scripts/rq4_categorical_mask_sensitivity.py --research-root PATH --heldout`. The script reproduces the locked original reference and held-out predictions and intervals before writing new group-valid contrasts. Selecting one encoded category coordinate replaces its entire group, so SHAP/LIME can alter different numbers of columns; this is a policy comparison rather than a matched five-coordinate estimand. A valid one-hot group alone does not make the resulting record a plausible network flow.
- Several historical scripts check source SHA-256 digests. A new retraining run may be methodologically equivalent but byte-different; a mismatch should be documented and versioned, not bypassed.
- Model bundles may contain pickle data. Load only trusted files.
