# Aggregate results

- `figure_sources/`: five CSV inputs for the four included paper figures.
- `figures/`: four PNG renderings.
- `oos_sensitivity/`: descriptive RQ2/RQ3 out-of-sample checks, an RQ5 coordinate diagnostic, and its source manifest.
- `asset_manifest.json`: size and SHA-256 records for these 14 assets.

From the repository root, run `python scripts/verify_results.py` to check bytes, row counts, and out-of-sample support. Run `python scripts/plot_figures.py` to regenerate the figures into ignored `generated_figures/`.

The RQ2/RQ3 out-of-sample values are descriptive, not new inferential confidence intervals. Raw traffic, trained models, and row-level attribution arrays are not included.
