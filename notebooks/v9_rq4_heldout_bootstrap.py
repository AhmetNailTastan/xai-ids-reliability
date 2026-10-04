"""Paired feature-group bootstrap for held-out RQ4 k=5 macro-F1 contrasts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "revision_runs" / "v10_rq4_heldout_corrected_v1"
REFERENCE = (ROOT / "revision_runs" / "xai_full_v1" / "rq4_fidelity_v1" /
             "reporting_v1" / "table_10_rq4_fidelity.csv")
DATASETS = ("cicids2017", "edgeiiot")
MODELS = ("CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB")
REPETITIONS = 10000
CHUNK = 50


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def macro_f1_from_confusion(confusion: np.ndarray) -> np.ndarray:
    true_positive = np.diagonal(confusion, axis1=-2, axis2=-1)
    denominator = confusion.sum(axis=-1) + confusion.sum(axis=-2)
    result = np.divide(2 * true_positive, denominator, out=np.zeros_like(true_positive),
                       where=denominator != 0)
    return result.mean(axis=-1)


def bootstrap(dataset: str, model: str) -> tuple[dict, np.ndarray]:
    folder = SOURCE / dataset / model
    metadata_path = folder / "metrics.json"
    predictions_path = folder / "predictions.npz"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert sha256(predictions_path) == metadata["predictions_sha256"]
    with np.load(predictions_path, allow_pickle=False) as saved:
        labels = saved["labels"].astype(np.int16)
        shap = saved["shap_top_order"].astype(np.int16)
        lime = saved["lime_top_order"].astype(np.int16)
        groups = saved["feature_group_hashes"]
        assert len(labels) == len(shap) == len(lime) == len(groups)
        assert len(labels) == metadata["heldout_rows"]
        assert np.unique(saved["test_indices"]).size == len(labels)
    classes = int(np.max(labels) + 1)
    assert np.array_equal(np.unique(labels), np.arange(classes))
    group_values, inverse = np.unique(groups, return_inverse=True)
    assert len(group_values) == metadata["heldout_feature_groups"]
    assert len(group_values) < 65536
    shap_code = labels.astype(np.int32) * classes + shap
    lime_code = labels.astype(np.int32) * classes + lime
    class_cells = classes * classes
    observed = f1_score(labels, lime, average="macro", labels=np.arange(classes)) - f1_score(
        labels, shap, average="macro", labels=np.arange(classes))
    assert abs(observed - metadata["shap_minus_lime_delta_f1_macro"]) < 1e-14
    rng = np.random.default_rng(20260927 + DATASETS.index(dataset))
    estimates = np.empty(REPETITIONS, dtype=np.float64)
    for start in range(0, REPETITIONS, CHUNK):
        size = min(CHUNK, REPETITIONS - start)
        draws = rng.integers(0, len(group_values), size=(size, len(group_values)),
                             dtype=np.uint16)
        offsets = np.arange(size, dtype=np.int64)[:, None]
        group_weights = np.bincount(
            (draws.astype(np.int64) + offsets * len(group_values)).ravel(),
            minlength=size * len(group_values),
        ).reshape(size, len(group_values))
        row_weights = group_weights[:, inverse]
        shap_cells = shap_code[None, :] + offsets * class_cells
        lime_cells = lime_code[None, :] + offsets * class_cells
        shap_confusion = np.bincount(
            shap_cells.ravel(), weights=row_weights.ravel(),
            minlength=size * class_cells,
        ).reshape(size, classes, classes)
        lime_confusion = np.bincount(
            lime_cells.ravel(), weights=row_weights.ravel(),
            minlength=size * class_cells,
        ).reshape(size, classes, classes)
        estimates[start:start + size] = (
            macro_f1_from_confusion(lime_confusion) - macro_f1_from_confusion(shap_confusion)
        )
    assert np.isfinite(estimates).all()
    low, high = np.quantile(estimates, [0.025, 0.975])
    if low > 0:
        direction = "SHAP"
    elif high < 0:
        direction = "LIME"
    else:
        direction = "inconclusive"
    row = {
        "dataset": dataset, "model": model, "k": 5,
        "ranking_rows": metadata["ranking_rows"], "heldout_rows": metadata["heldout_rows"],
        "heldout_feature_groups": len(group_values),
        "clean_f1_macro": metadata["clean_f1_macro"],
        "shap_top_delta_f1_macro": metadata["shap_top_delta_f1_macro"],
        "lime_top_delta_f1_macro": metadata["lime_top_delta_f1_macro"],
        "shap_minus_lime_observed": observed, "ci_lower": float(low),
        "ci_upper": float(high), "favored_method": direction,
        "shap_bottom_delta_f1_macro": metadata["shap_bottom_delta_f1_macro"],
        "lime_bottom_delta_f1_macro": metadata["lime_bottom_delta_f1_macro"],
        "random_delta_f1_macro_mean": metadata["random_delta_f1_macro_mean"],
        "bootstrap_repetitions": REPETITIONS,
        "predictions_sha256": metadata["predictions_sha256"],
    }
    print(dataset, model, direction, f"{observed:.6f}", f"[{low:.6f}, {high:.6f}]", flush=True)
    return row, estimates


def main() -> None:
    reference = pd.read_csv(REFERENCE)
    assert len(reference) == 18
    rows = []
    arrays = {}
    for dataset in DATASETS:
        for model in MODELS:
            row, estimates = bootstrap(dataset, model)
            original = reference.loc[reference.dataset.eq(dataset) & reference.model.eq(model)]
            assert len(original) == 1
            row["reference_shap_minus_lime"] = float(original.iloc[0].shap_minus_lime_observed)
            row["reference_favored_method"] = str(original.iloc[0].favored_method)
            row["direction_changed"] = row["favored_method"] != row["reference_favored_method"]
            rows.append(row)
            arrays[f"{dataset}_{model}"] = estimates
    result = pd.DataFrame(rows)
    OUTPUT = SOURCE
    result_path = OUTPUT / "rq4_heldout_k5_clustered_ci.csv"
    estimates_path = OUTPUT / "rq4_heldout_k5_bootstrap_estimates.npz"
    result.to_csv(result_path, index=False, float_format="%.17g")
    np.savez_compressed(estimates_path, **arrays)
    assert len(pd.read_csv(result_path)) == 18
    manifest = {
        "method": "paired feature-group bootstrap, same draws for SHAP and LIME, fixed rankings from 500 explained rows",
        "bootstrap_repetitions": REPETITIONS,
        "reference_table_sha256": sha256(REFERENCE),
        "results_sha256": sha256(result_path),
        "estimates_sha256": sha256(estimates_path),
        "checkpoint_metadata_sha256": {
            f"{dataset}_{model}": sha256(SOURCE / dataset / model / "metrics.json")
            for dataset in DATASETS for model in MODELS
        },
    }
    (OUTPUT / "rq4_heldout_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Direction counts:", result.favored_method.value_counts().to_dict())
    print("Changed from reference:", int(result.direction_changed.sum()))
    print(result.loc[result.direction_changed, ["dataset", "model", "reference_favored_method",
                                                "favored_method", "shap_minus_lime_observed"]].to_string(index=False))


if __name__ == "__main__":
    main()
