# Reproducibility scope

## Available without private inputs

`python scripts/verify_results.py` checks the 14 included aggregate assets against their manifest, verifies CSV row counts, and checks RQ2/RQ3 out-of-sample support. `python scripts/plot_figures.py` recreates the four included figures from aggregate CSVs. `python scripts/verify_repository.py --quick` checks source syntax, output-free notebook structure, and aggregate assets using only the standard library.

With the pinned dependencies installed, `python scripts/verify_repository.py` also runs pytest, a synthetic SHAP/LIME API check, and figure generation. The synthetic check is not a manuscript estimate. Reports and regenerated figures are stored in ignored directories.

## Requires original inputs

| Stage | Additional inputs |
| --- | --- |
| Fold-safe training (`06`-`08`) | Original CIC-IDS-2017 and Edge-IIoTset files; suitable compute resources. |
| SHAP/LIME and RQ1-RQ3 (`09`) | Training outputs, reference selections, fold preprocessors, and background transforms. |
| RQ4 classical checkpoint replay | Trusted model bundles, reference transforms, importance checkpoints, masking plan, and saved RQ4 checkpoints. |
| RQ5 and final synthesis | Trained models, clean explanations, locked protocols, and earlier RQ1-RQ5 outputs. |

The focused [Edge-IIoT Decision Tree replays](replay.md) start from the original raw CSV. They check 50 seed/fold classification results or one RQ1 Table 6 cell, not the whole study. The author's second-computer reports recorded 50/50 fold matches and a full 500-reference, ten-repeat RQ1 cell whose observed values and paired bootstrap confidence intervals matched the frozen targets to `1.1102230246251565e-16`. Those laptop reports were inspected separately; neither the raw data nor newly generated checkpoint tree is included here. The curated repository layout has not yet been rerun on that second computer.

## Interpretation limits

- The numbered notebooks record research steps and cross-cell state, not a clean-kernel, one-command pipeline. Some companion scripts are intended for `%run -i` within a live notebook kernel.
- The original `09` notebook references an RQ4 classical driver definition not saved there. `scripts/rq4_classical_replay.py` independently checks locked classical deletion checkpoints; it does not regenerate SHAP/LIME from raw data.
- RQ2/RQ3 out-of-sample values in `results/oos_sensitivity/` are descriptive. Confidence intervals for the separate all-pair estimand must not be applied to them.
- Several historical scripts check source SHA-256 digests. A new retraining run may be methodologically equivalent but byte-different; a mismatch should be documented and versioned, not bypassed.
- Model bundles may contain pickle data. Load only trusted files.
