# XAI reliability in intrusion detection

Research code and aggregate results for a study of SHAP and LIME reliability on CIC-IDS-2017 and Edge-IIoTset. The analyses examine input perturbation, model retraining, deletion fidelity, and adversarial sensitivity separately; no single method is treated as universally superior.

## Repository contents

- `notebooks/`: fold-safe training, explanation, analysis, and audit code. The numbered notebooks record the main workflow; later scripts depend on its saved artifacts and, in some cases, live notebook state.
- `src/`: reusable analysis helpers.
- `scripts/`: result verification, figure generation, focused real-data replays, and a synthetic API smoke check.
- `results/`: four paper figures, their aggregate CSV inputs, out-of-sample checks, the nine-seed held-out RQ3 analysis, and an RQ4 categorical-mask sensitivity.
- `tests/`: focused code tests and the Edge-IIoT Decision Tree comparison fixture.
- `data/README.md`: dataset access and local placement.

For the entry points and their input requirements, see [Code map](docs/code_map.md). Raw traffic data, trained models, row-level explanations, and the original checkpoint tree are not distributed here.

## Check the included results

Python 3.12 is recommended. The quick check uses only the standard library:

```bash
python scripts/verify_repository.py --quick
```

For the code tests and aggregate figure regeneration, install the pinned dependencies and run:

```bash
python -m pip install -r requirements.txt
python scripts/verify_repository.py
python scripts/plot_figures.py
```

The full repository check runs pytest, a synthetic SHAP/LIME smoke test, and figure generation. It writes local reports to the ignored `verification_reports/` directory. Regenerated figures are written to the ignored `generated_figures/` directory; raster bytes may depend on fonts and library versions. The committed figure and CSV files are checked against SHA-256 values in `results/asset_manifest.json`.

## Reproduce an experiment

Place the original datasets locally as described in [Data](data/README.md). The numbered notebooks require sequential execution and prior checkpoints; cloning this repository alone does not reproduce every reported estimate. Two narrower Edge-IIoT Decision Tree replays start with raw data and check the 50 training folds or one RQ1 perturbation cell, respectively. Their commands, scope, and limitations are in [Real-data replay](docs/replay.md). The [Reproducibility scope](docs/reproducibility.md) distinguishes direct checks from work that still requires private inputs.

The older RQ2/RQ3 checks in `results/oos_sensitivity/` are descriptive. `results/rq3_oos_inference/` contains the leading, balanced nine-seed both-held-out RQ3 correlations, conditional bootstrap intervals, leave-one-seed checks, and model-vertex values. Do not attach the all-pair intervals to either held-out estimand. The new intervals condition on fixed reference rows and only nine seed clusters; they do not quantify independent-site uncertainty.

The post hoc RQ4 one-hot-group-valid masking sensitivity is in `results/rq4_mask_sensitivity/`. For Edge-IIoTset XGB, the SHAP-minus-LIME deletion contrast changes sign relative to the original frequency mask, including on disjoint held-out feature groups. This changes the intervention footprint, so it is evidence of policy dependence rather than a direct replication or a fully realistic traffic intervention. `scripts/rq4_categorical_mask_sensitivity.py` reproduces it only with the original private dataset and fitted checkpoint assets.

## Citation and use

Citation metadata are in [CITATION.cff](CITATION.cff). No software license is granted by this repository, and dataset terms remain with their providers. A Git tag can identify a fixed source snapshot; no article DOI is claimed here.
