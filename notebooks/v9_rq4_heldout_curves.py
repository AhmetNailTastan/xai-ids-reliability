"""Evaluate the complete k=1..20 RQ4 deletion curves on held-out test rows."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

import v9_rq4_heldout as base


ROOT = base.ROOT
OUTPUT = ROOT / "revision_runs" / "v10_rq4_heldout_curves_corrected_v1"
HELDOUT = base.OUTPUT
RANKING = base.XAI / "rq4_fidelity_v1" / "checkpoints_v1"


def run_model(data: dict, dataset: str, model_name: str) -> None:
    begin = time.perf_counter()
    folder = OUTPUT / dataset / model_name
    folder.mkdir(parents=True, exist_ok=True)
    product = folder / "heldout_k1_20_metrics.csv"
    manifest_path = folder / "manifest.json"
    if product.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["product_sha256"] == base.sha256(product):
            print("LOADED", dataset, model_name, flush=True)
            return

    sources = {}
    preproc = base.SOURCE / dataset / "seed_00" / "fold_00" / "preprocessing.pkl"
    checkpoint = RANKING / dataset / "seed_00" / "fold_00" / model_name / "fidelity_checkpoint.npz"
    prior = HELDOUT / dataset / model_name / "predictions.npz"
    for path in (preproc, checkpoint, prior):
        sources[str(path.relative_to(ROOT))] = base.sha256(path)
    with preproc.open("rb") as stream:
        bundle = pickle.load(stream)
    test_idx = np.asarray(bundle["test_idx"], dtype=np.int64)
    feature_names = np.asarray(bundle["selected_feature_names"], dtype=str)
    X_test = np.asarray(bundle["variance_filter"].transform(
        bundle["preprocessor"].transform(data["X_raw"].iloc[test_idx])), dtype=np.float32)
    y_test = np.asarray(data["y"], dtype=np.int16)[test_idx]
    groups = np.asarray(data["groups"])[test_idx]
    classes = int(len(np.unique(data["y"])))
    predict = base.predictor(dataset, model_name, feature_names, classes, sources)
    X_model = predict.model_input(X_test)
    with np.load(checkpoint, allow_pickle=False) as saved:
        assert np.array_equal(saved["feature_names"], feature_names)
        rank_rows = pd.Index(test_idx).get_indexer(saved["reference_indices"])
        assert np.all(rank_rows >= 0) and len(np.unique(rank_rows)) == 500
        mask = np.ones(len(test_idx), dtype=bool)
        mask[rank_rows] = False
        mask &= ~np.isin(groups, groups[rank_rows])
        X = X_model[mask]
        y = y_test[mask]
        fill = saved["fill_values"].copy()
        orders = {key: saved[key].copy() for key in (
            "shap_top_order", "shap_bottom_order", "lime_top_order", "lime_bottom_order")}
        random_orders = saved["random_orders"].copy()
        reference_masks_verified = base.verify_reference_masks(saved, X_model[rank_rows], predict)
    assert len(X) == (14267 if dataset == "cicids2017" else 12739)
    assert random_orders.shape == (30, len(feature_names))
    clean = predict(X)
    with np.load(prior, allow_pickle=False) as saved:
        assert np.array_equal(saved["test_indices"], test_idx[mask])
        assert np.array_equal(saved["labels"], y)
        assert np.array_equal(saved["clean"], clean)
        expected_k5 = {key: saved[key].copy() for key in orders}
        expected_random_k5 = saved["random_predictions"].copy()
    clean_f1 = base.metric(y, clean, classes)["f1_macro"]
    records = []
    for k in range(1, 21):
        for name, order in orders.items():
            masked = X.copy()
            masked[:, order[:k]] = fill[order[:k]]
            predictions = predict(masked)
            if k == 5:
                assert np.array_equal(predictions, expected_k5[name])
            metrics = base.metric(y, predictions, classes)
            records.append({"dataset": dataset, "model": model_name, "k": k,
                            "method": name.split("_")[0].upper(),
                            "ranking": name.split("_")[1], "repeat": -1,
                            "heldout_rows": len(y), "clean_f1_macro": clean_f1,
                            "masked_f1_macro": metrics["f1_macro"],
                            "delta_f1_macro": clean_f1 - metrics["f1_macro"]})
        for repeat, order in enumerate(random_orders):
            masked = X.copy()
            masked[:, order[:k]] = fill[order[:k]]
            predictions = predict(masked)
            if k == 5:
                assert np.array_equal(predictions, expected_random_k5[repeat])
            metrics = base.metric(y, predictions, classes)
            records.append({"dataset": dataset, "model": model_name, "k": k,
                            "method": "RANDOM", "ranking": "random", "repeat": repeat,
                            "heldout_rows": len(y), "clean_f1_macro": clean_f1,
                            "masked_f1_macro": metrics["f1_macro"],
                            "delta_f1_macro": clean_f1 - metrics["f1_macro"]})
        print(dataset, model_name, "k", k, "/20", flush=True)
    frame = pd.DataFrame(records)
    assert len(frame) == 680
    frame.to_csv(product, index=False, float_format="%.17g")
    manifest = {"dataset": dataset, "model": model_name, "rows": len(frame),
                "heldout_rows": len(y), "source_sha256": sources,
                "reference_mask_conditions_verified": reference_masks_verified,
                "product_sha256": base.sha256(product),
                "seconds": time.perf_counter() - begin,
                "inference": "Descriptive curves; bootstrap inference is limited to k=5"}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("SAVED", dataset, model_name, "seconds", round(manifest["seconds"], 1), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cicids2017", "edgeiiot"), required=True)
    parser.add_argument("--model", choices=base.MODELS)
    args = parser.parse_args()
    data = base.source_data(args.dataset)
    models = (args.model,) if args.model else base.MODELS
    for model in models:
        run_model(data, args.dataset, model)


if __name__ == "__main__":
    main()
