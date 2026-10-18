# Aggregate results

- `figure_sources/`: five CSV inputs for the four included paper figures.
- `figures/`: four PNG renderings.
- `oos_sensitivity/`: descriptive RQ2/RQ3 out-of-sample checks, an RQ5 coordinate diagnostic, and its source manifest.
- `rq3_oos_inference/`: nine-seed both-held-out RQ3 correlations and conditional intervals, leave-one-seed checks, and the 810 model-vertex values.
- `rq4_mask_sensitivity/`: nine Edge-IIoTset reference-checkpoint k=5 contrasts under the original mean/frequency mask and a post hoc one-hot-group-valid mask, with 500-row and disjoint held-out evaluations.
- `asset_manifest.json`: size and SHA-256 records for these 18 assets.

From the repository root, run `python scripts/verify_results.py` to check bytes, row counts, and out-of-sample support. Run `python scripts/plot_figures.py` to regenerate the figures into ignored `generated_figures/`.

The earlier RQ2/RQ3 out-of-sample values in `oos_sensitivity/` are descriptive. The RQ3 intervals in `rq3_oos_inference/` apply to a different balanced nine-seed held-out analysis, conditional on 100 fixed reference rows. Raw traffic, trained models, pairwise arrays, and row-level attributions are not included.

The RQ4 group-valid mask replaces the entire one-hot category group when a selected coordinate belongs to it. It can therefore replace more than five coordinates and is a masking-policy sensitivity, not a matched five-coordinate estimand or a guarantee of realistic traffic. The original reference-checkpoint result remains the prespecified analysis; the XGB contrast reverses under this alternative intervention. Its replay needs the private raw dataset and checkpoint tree; see `scripts/rq4_categorical_mask_sensitivity.py`.
