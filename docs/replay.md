# Edge-IIoT Decision Tree real-data replay

These two scripts use the original Edge-IIoTset raw CSV. They do not require the author's trained checkpoints. The data file is not included in this repository.

Expected `ML-EdgeIIoT-dataset.csv`: 82,184,390 bytes, SHA-256 `53101fad091af20bee815860962a5016b802ee45d456a141042f6183094c3c1a`. Place it at `data/ML-EdgeIIoT-dataset.csv` or pass `--raw PATH` to either command. The `data/` directory is ignored by Git except for its README.

From the repository root, with the pinned environment installed:

```bash
python scripts/edge_dt_real_replay.py --fold-limit 1
python scripts/edge_dt_real_replay.py
```

The first command checks one seed/fold. The second retrains all 50 seed/fold combinations and compares recorded classification metrics. It also computes SHAP and LIME for one held-out row as a data-path check. That single explanation is not a paper XAI estimate.

The RQ1 script reproduces one reported cell: Edge-IIoT Decision Tree, model-local instance Spearman under 5% Gaussian noise. Start with a small path/API check, then run the full 500-reference, ten-repeat calculation:

```bash
python scripts/edge_dt_rq1_real_replay.py --rows 3 --repeats 2
python scripts/edge_dt_rq1_real_replay.py
```

The full run generates 5,500 LIME explanations with 32,000 samples each and may take hours. It saves progress in the ignored `revision_runs/edge_dt_rq1_replay_v1/` directory; rerunning the same command resumes from that state. A short run reporting `pilot_passed` does not validate published values. The full run checks the SHAP/LIME means, undefined LIME pairs, and paired 10,000-draw reference-cluster confidence intervals for this one cell only.

Do not commit the raw CSV, generated model bundles, or row-level explanations. These scripts do not independently reproduce other datasets, models, research questions, or the complete manuscript.
