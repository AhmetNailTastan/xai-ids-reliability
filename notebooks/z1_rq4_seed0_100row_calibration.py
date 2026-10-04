"""Post-pilot check: separate seed-0 ranking sample size from checkpoint change.

Only existing all-class-aggregated seed-0 explanations are reused. The 100-row subset is
fixed once per dataset and evaluated on the exact published held-out rows.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import v9_rq4_heldout as base
import z1_rq4_multicheckpoint as run


ROOT = base.ROOT
OUTPUT = run.OUTPUT / "seed0_100row_calibration"
SHAP = base.XAI / "shap_main500_v1"
LIME = base.XAI / "lime_all_class_v1" / "main_checkpoints_v1"
RANK = base.XAI / "rq4_fidelity_v1" / "checkpoints_v1"
HELDOUT = base.OUTPUT
DATASETS = ("cicids2017", "edgeiiot")


def source_paths(dataset: str, model: str) -> tuple[Path, Path, Path]:
    tail = Path(dataset) / "seed_00" / "fold_00" / model
    return (SHAP / tail / "shap_values.npz",
            LIME / tail / "lime_checkpoint.npz",
            RANK / tail / "fidelity_checkpoint.npz")


def selected_positions(dataset: str) -> np.ndarray:
    selection_path = OUTPUT / f"{dataset}_selection.npz"
    metadata_path = OUTPUT / f"{dataset}_selection.json"
    shap_path, lime_path, _ = source_paths(dataset, "CB")
    with np.load(shap_path, allow_pickle=False) as shap_source, \
         np.load(lime_path, allow_pickle=False) as lime_source:
        indices = shap_source["absolute_indices"].astype(np.int64)
        classes = shap_source["class_indices"].astype(np.int16)
        assert len(indices) == 500 and len(np.unique(indices)) == 500
        assert np.array_equal(indices, lime_source["reference_indices"])
        assert np.array_equal(classes, lime_source["reference_classes"])
    inputs = {str(path.relative_to(ROOT)): base.sha256(path)
              for path in (shap_path, lime_path)}
    if selection_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["source_hashes"] == inputs
        assert metadata["selection_sha256"] == base.sha256(selection_path)
        with np.load(selection_path, allow_pickle=False) as saved:
            positions = saved["positions"].astype(np.int64)
            assert np.array_equal(indices[positions], saved["absolute_indices"])
        return positions
    seed = int.from_bytes(hashlib.sha256(
        f"z1-postpilot-seed0-100|{dataset}".encode("ascii")
    ).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    anchors = np.array([rng.choice(np.flatnonzero(classes == value))
                        for value in np.unique(classes)], dtype=np.int64)
    pool = np.setdiff1d(np.arange(500), anchors, assume_unique=True)
    positions = np.sort(np.concatenate([
        anchors, rng.choice(pool, 100 - len(anchors), replace=False)
    ])).astype(np.int64)
    assert len(positions) == 100 and len(np.unique(positions)) == 100
    assert set(classes[positions]) == set(classes)
    run.atomic_npz(selection_path, positions=positions,
                   absolute_indices=indices[positions], classes=classes[positions])
    run.atomic_json(metadata_path, {
        "status": "postpilot_exploratory_calibration",
        "selection_rule": "one random anchor per class, then uniform fill without replacement from remaining original 500 rows",
        "seed": seed, "source_hashes": inputs,
        "selection_sha256": base.sha256(selection_path),
        "original_reference_rows": 500, "calibration_rows": 100,
        "same_heldout_rows_as_original": True,
    })
    return positions


def evaluate(data: dict, dataset: str, model: str,
             positions: np.ndarray) -> dict:
    shap_path, lime_path, ranking_path = source_paths(dataset, model)
    old_predictions_path = HELDOUT / dataset / model / "predictions.npz"
    old_metadata_path = HELDOUT / dataset / model / "metrics.json"
    preproc_path = (base.SOURCE / dataset / "seed_00" / "fold_00" /
                    "preprocessing.pkl")
    old_metadata = json.loads(old_metadata_path.read_text(encoding="utf-8"))
    assert old_metadata["predictions_sha256"] == base.sha256(old_predictions_path)
    with np.load(shap_path, allow_pickle=False) as s, \
         np.load(lime_path, allow_pickle=False) as l, \
         np.load(ranking_path, allow_pickle=False) as old_rank, \
         np.load(old_predictions_path, allow_pickle=False) as old_predictions, \
         np.load(OUTPUT / f"{dataset}_selection.npz", allow_pickle=False) as selection:
        assert np.array_equal(s["absolute_indices"], l["reference_indices"])
        assert np.array_equal(s["class_indices"], l["reference_classes"])
        assert np.array_equal(s["absolute_indices"], old_rank["reference_indices"])
        assert np.array_equal(s["absolute_indices"][positions],
                              selection["absolute_indices"])
        assert np.array_equal(s["class_indices"][positions],
                              selection["classes"])
        assert np.array_equal(s["local_feature_names"], l["feature_names"])
        assert np.array_equal(s["local_feature_names"], old_rank["feature_names"])
        assert np.array_equal(s["local_global_importance"],
                              old_rank["shap_global_importance"])
        assert np.array_equal(l["global_importance"],
                              old_rank["lime_global_importance"])
        names = old_rank["feature_names"].astype(str)
        fill = old_rank["fill_values"].astype(np.float32)
        old_orders = {method: old_rank[f"{method}_top_order"].astype(np.int64)
                      for method in ("shap", "lime")}
        importance = {
            "shap": np.mean(np.abs(s["local_shap"][positions].astype(np.float64)), axis=0),
            "lime": np.mean(np.abs(l["importance"][positions].astype(np.float64)), axis=0),
        }
        reference_indices = old_rank["reference_indices"].astype(np.int64)
        heldout_indices = old_predictions["test_indices"].astype(np.int64)
        labels = old_predictions["labels"].astype(np.int16)
        old_clean = old_predictions["clean"].astype(np.int16)
        old_shap = old_predictions["shap_top_order"].astype(np.int16)
        old_lime = old_predictions["lime_top_order"].astype(np.int16)
    with preproc_path.open("rb") as stream:
        split = pickle.load(stream)
    assert np.isin(reference_indices, split["test_idx"]).all()
    assert not np.isin(heldout_indices, reference_indices).any()
    assert not np.isin(np.asarray(data["groups"])[heldout_indices],
                      np.asarray(data["groups"])[reference_indices]).any()
    assert np.array_equal(np.asarray(data["y"])[heldout_indices], labels)
    x = np.asarray(split["variance_filter"].transform(
        split["preprocessor"].transform(data["X_raw"].iloc[heldout_indices])),
        dtype=np.float32)
    classes = int(np.unique(data["y"]).size)
    sources = {}
    predict = base.predictor(dataset, model, names, classes, sources)
    x = predict.model_input(x)
    clean = predict(x)
    assert np.count_nonzero(clean != old_clean) <= (1 if model in ("DNN", "LSTM") else 0)
    feature_ids = np.arange(len(names))
    orders = {method: np.lexsort((feature_ids, -value))
              for method, value in importance.items()}
    predictions = {}
    for method, order in orders.items():
        masked = x.copy()
        masked[:, order[:5]] = fill[order[:5]]
        predictions[method] = predict(masked)
    clean_f1 = base.metric(labels, clean, classes)["f1_macro"]
    old_difference = (base.metric(labels, old_lime, classes)["f1_macro"] -
                      base.metric(labels, old_shap, classes)["f1_macro"])
    new_difference = (base.metric(labels, predictions["lime"], classes)["f1_macro"] -
                      base.metric(labels, predictions["shap"], classes)["f1_macro"])
    assert abs(old_difference - old_metadata["shap_minus_lime_delta_f1_macro"]) < 1e-12
    folder = OUTPUT / dataset / model
    prediction_path = folder / "k5_predictions.npz"
    source_hashes = {str(path.relative_to(ROOT)): base.sha256(path)
                     for path in (shap_path, lime_path, ranking_path, preproc_path,
                                  old_predictions_path, old_metadata_path)}
    source_hashes.update(sources)
    if prediction_path.exists():
        metadata = json.loads((folder / "k5_manifest.json").read_text(encoding="utf-8"))
        assert metadata["source_hashes"] == source_hashes
        assert metadata["predictions_sha256"] == base.sha256(prediction_path)
        with np.load(prediction_path, allow_pickle=False) as old:
            assert np.array_equal(old["shap"], predictions["shap"])
            assert np.array_equal(old["lime"], predictions["lime"])
    else:
        run.atomic_npz(prediction_path, test_indices=heldout_indices, labels=labels,
                       groups=np.asarray(data["groups"])[heldout_indices], clean=clean,
                       shap=predictions["shap"], lime=predictions["lime"])
        run.atomic_json(folder / "k5_manifest.json", {
            "status": "postpilot_exploratory_calibration",
            "source_hashes": source_hashes,
            "selection_sha256": base.sha256(OUTPUT / f"{dataset}_selection.npz"),
            "predictions_sha256": base.sha256(prediction_path),
            "same_heldout_rows_as_original": True,
        })
    return {
        "dataset": dataset, "model": model,
        "selection_rows": 100, "heldout_rows": len(labels),
        "reference_500_difference": old_difference,
        "calibration_100_difference": new_difference,
        "sample_size_shift": new_difference - old_difference,
        "shap_top5_overlap": len(set(orders["shap"][:5]) & set(old_orders["shap"][:5])),
        "lime_top5_overlap": len(set(orders["lime"][:5]) & set(old_orders["lime"][:5])),
        "clean_f1_macro": clean_f1,
        "predictions_sha256": base.sha256(prediction_path),
    }


def main() -> None:
    rows = []
    for dataset in DATASETS:
        data = base.source_data(dataset)
        positions = selected_positions(dataset)
        for model in base.MODELS:
            row = evaluate(data, dataset, model, positions)
            rows.append(row)
            print(dataset, model, "500", round(row["reference_500_difference"], 6),
                  "100", round(row["calibration_100_difference"], 6), flush=True)
    frame = pd.DataFrame(rows)
    result_path = OUTPUT / "seed0_100row_calibration.csv"
    frame.to_csv(result_path, index=False, float_format="%.17g")
    run.atomic_json(OUTPUT / "calibration_manifest.json", {
        "status": "complete_postpilot_exploratory",
        "groups": len(frame), "result_sha256": base.sha256(result_path),
        "selection_sha256": {dataset: base.sha256(OUTPUT / f"{dataset}_selection.npz")
                             for dataset in DATASETS},
    })
    print("CALIBRATION", len(frame), "groups", flush=True)


if __name__ == "__main__":
    main()
