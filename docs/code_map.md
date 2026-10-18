# Code map

| Stage | Entry points | Required inputs |
| --- | --- | --- |
| Fold-safe training | `notebooks/06_fold_safe_smoke_test.ipynb`, `07_fold_safe_classical_full_rerun.ipynb`, `08_fold_safe_neural_full_rerun.ipynb` | Original datasets; sequential notebook execution. |
| SHAP/LIME and RQ1-RQ3 | `notebooks/09_fold_safe_xai_rerun.ipynb` | Trained checkpoints, fold transforms, and live state from earlier cells. |
| RQ3 both-held-out seed inference | `scripts/rq3_oos_seed_bootstrap.py`; `scripts/plot_rq3_oos_figure.py` | Saved pairwise RQ2 arrays, fold-split preprocessors, performance registry, and previous held-out vertex check to recompute; included aggregate CSVs to replot Figure 2. |
| Destination Port sensitivity | `notebooks/cic_destination_port_ablation.py`, `cic_destination_port_ablation_analysis.py` | Original CIC data and split. |
| RQ4 deletion fidelity | `notebooks/z1_rq4_*.py`, `notebooks/v9_rq4_heldout*.py`; independent classical checkpoint check in `scripts/rq4_classical_replay.py` | Original model, explanations, reference rows, and masking plan. |
| RQ4 categorical-mask sensitivity | `scripts/rq4_categorical_mask_sensitivity.py` | Original Edge-IIoTset data, fitted preprocessing, RQ4 rankings and checkpoints; `--heldout` also requires the original held-out prediction archive. |
| RQ5 adversarial sensitivity | `notebooks/rq5_*.py` | Trained checkpoints, clean explanations, and locked protocol inputs. |
| Final synthesis | `notebooks/final_*.py` | Earlier RQ1-RQ5 outputs. |
| Aggregate results | `scripts/verify_results.py`, `scripts/plot_figures.py` | Included `results/` assets only. |
| Raw-data spot checks | `scripts/edge_dt_real_replay.py`, `scripts/edge_dt_rq1_real_replay.py` | Original Edge-IIoT CSV; see [Real-data replay](replay.md). |

The analysis notebooks and companion scripts preserve the recorded research workflow; they are not a clean-kernel, one-command rerun. In particular, the original `09` notebook references an RQ4 classical driver definition that was not saved in that notebook. The independent `rq4_classical_replay.py` checks locked classical checkpoints but does not recreate SHAP/LIME explanations from raw data. See [Reproducibility scope](reproducibility.md).
