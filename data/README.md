# Local data

Place downloaded datasets here only for local runs. This directory is Git-ignored.

Expected example layout:

```text
data/
  ML-EdgeIIoT-dataset.csv
  cicids2017_raw/
    <the eight CIC-IDS-2017 CSV files>
```

Sources: [CIC-IDS-2017](https://www.unb.ca/cic/datasets/ids-2017.html) and Edge-IIoTset from IEEE DataPort. Follow each provider's access and reuse terms. Some recorded cells also expect precomputed checkpoint files under `revision_runs/`; see [Code map](../docs/code_map.md).
