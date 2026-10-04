"""Lock additional-checkpoint row selection before computing new explanations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import v9_rq4_heldout as base


ROOT = base.ROOT
OUTPUT = ROOT / "revision_runs" / "v10_rq1_multicheckpoint_protocol"
SEEDS = (1, 2, 3, 4)
FOLD = 0
ROW_COUNT = 100


def allocate(counts: np.ndarray, total: int) -> np.ndarray:
    assert len(counts) <= total and np.all(counts > 0)
    expected = total * counts / counts.sum()
    quota = np.maximum(1, np.floor(expected).astype(int))
    while quota.sum() > total:
        eligible = np.flatnonzero(quota > 1)
        key = quota[eligible] - expected[eligible]
        quota[eligible[np.argmax(key)]] -= 1
    while quota.sum() < total:
        eligible = np.flatnonzero(quota < counts)
        key = expected[eligible] - quota[eligible]
        quota[eligible[np.argmax(key)]] += 1
    assert quota.sum() == total and np.all(quota <= counts)
    return quota


def choose_indices(dataset: str, seed: int, test_idx: np.ndarray,
                   y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    classes, counts = np.unique(y[test_idx], return_counts=True)
    quotas = allocate(counts, ROW_COUNT)
    seed_bytes = hashlib.sha256(
        f"rq1-v10-extra-checkpoints|{dataset}|seed={seed}|fold={FOLD}".encode()
    ).digest()[:8]
    generator = np.random.default_rng(int.from_bytes(seed_bytes, "little"))
    selected = []
    for class_index, quota in zip(classes, quotas, strict=True):
        candidates = np.sort(test_idx[y[test_idx] == class_index])
        selected.extend(generator.choice(candidates, size=int(quota), replace=False).tolist())
    selected = np.sort(np.asarray(selected, dtype=np.int64))
    assert len(selected) == ROW_COUNT and len(np.unique(selected)) == ROW_COUNT
    assert np.isin(selected, test_idx).all()
    assert set(np.unique(y[selected])) == set(classes)
    return selected, quotas


def checkpoint_paths(dataset: str, seed: int) -> dict[str, Path]:
    classical = base.SOURCE / dataset / f"seed_{seed:02d}" / f"fold_{FOLD:02d}" / "models"
    neural = base.NEURAL / dataset / f"seed_{seed:02d}" / f"fold_{FOLD:02d}"
    return {model: (neural / model / "checkpoint.pt" if model in ("DNN", "LSTM")
                    else classical / f"{model}.pkl") for model in base.MODELS}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    sources = {}
    allocation = []
    for dataset in ("cicids2017", "edgeiiot"):
        data = base.source_data(dataset)
        y = np.asarray(data["y"], dtype=np.int16)
        for seed in SEEDS:
            split_path = (base.SOURCE / dataset / f"seed_{seed:02d}" /
                          f"fold_{FOLD:02d}" / "preprocessing.pkl")
            sources[str(split_path.relative_to(ROOT))] = base.sha256(split_path)
            import pickle
            with split_path.open("rb") as stream:
                split = pickle.load(stream)
            assert split["seed"] == seed and split["fold"] == FOLD
            test_idx = np.asarray(split["test_idx"], dtype=np.int64)
            selected, quotas = choose_indices(dataset, seed, test_idx, y)
            classes = np.unique(y[test_idx])
            for position, index in enumerate(selected):
                records.append({"dataset": dataset, "seed": seed, "fold": FOLD,
                                "reference_position": position,
                                "absolute_index": int(index), "class_index": int(y[index])})
            for class_index, count in zip(classes, quotas, strict=True):
                allocation.append({"dataset": dataset, "seed": seed,
                                   "class_index": int(class_index), "selected_rows": int(count)})
            for model, path in checkpoint_paths(dataset, seed).items():
                assert path.is_file(), (dataset, seed, model, path)
                sources[str(path.relative_to(ROOT))] = base.sha256(path)
            print("LOCKED", dataset, "seed", seed, "rows", len(selected), flush=True)
    frame = pd.DataFrame(records)
    assert len(frame) == 800 and frame.groupby(["dataset", "seed"]).size().eq(100).all()
    registry_path = OUTPUT / "selection_registry.csv"
    frame.to_csv(registry_path, index=False)
    allocation_path = OUTPUT / "class_allocation.csv"
    pd.DataFrame(allocation).to_csv(allocation_path, index=False)
    protocol = {
        "status": "selection_locked_before_extra_checkpoint_explanations; experiment_not_run",
        "datasets": ["cicids2017", "edgeiiot"], "models": list(base.MODELS),
        "additional_seeds": list(SEEDS), "fold": FOLD,
        "rows_per_dataset_seed": ROW_COUNT,
        "row_selection": "Proportional class stratification with one-per-present-class minimum, "
                         "deterministic SHA256-derived generator seed and no replacement",
        "rq1_noise_level": 0.05, "rq1_repeats": 10,
        "lime_num_samples": 32000,
        "shap_backend": "Same model-family-specific backend as original RQ1",
        "attribution_target": "Same all-class mean-absolute model-local aggregation as original RQ1",
        "uncertainty": "10,000 paired row-cluster draws within each checkpoint; "
                       "checkpoint direction counts and ranges reported descriptively",
        "rq4": "Rank from each checkpoint's 100 clean explanations; evaluate top, bottom, "
               "and 30 fixed random rankings at k=1..20 on remaining outer-test rows; "
               "primary k=5; exclude ranking-row feature-group overlaps",
        "preselected_reporting": "Report all 18 model-dataset groups and all four additional checkpoints, "
                                 "including reversals and undefined values",
        "selection_registry_sha256": base.sha256(registry_path),
        "class_allocation_sha256": base.sha256(allocation_path),
    }
    protocol_path = OUTPUT / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    manifest = {"protocol_sha256": base.sha256(protocol_path),
                "selection_registry_sha256": base.sha256(registry_path),
                "class_allocation_sha256": base.sha256(allocation_path),
                "source_files": sources, "additional_checkpoints": 72,
                "status": "ready_for_expensive_explanation_run_not_computed"}
    (OUTPUT / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Selection SHA256", protocol["selection_registry_sha256"])
    print("Protocol SHA256", manifest["protocol_sha256"])


if __name__ == "__main__":
    main()
