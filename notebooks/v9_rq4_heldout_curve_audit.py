"""Recompute selected full-curve RQ4 conditions from source models and test rows."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

import v9_rq4_heldout as base


ROOT = base.ROOT
CURVES = ROOT / "revision_runs" / "v10_rq4_heldout_curves_corrected_v1"


def check_dataset(dataset: str) -> list[dict]:
    data = base.source_data(dataset)
    output = []
    for model_name in base.MODELS:
        metrics_path = CURVES / dataset / model_name / "heldout_k1_20_metrics.csv"
        manifest = json.loads(metrics_path.with_name("manifest.json").read_text(encoding="utf-8"))
        assert base.sha256(metrics_path) == manifest["product_sha256"]
        frame = pd.read_csv(metrics_path)
        assert len(frame) == 680 and set(frame.k) == set(range(1, 21))
        assert np.allclose(frame.clean_f1_macro - frame.masked_f1_macro,
                           frame.delta_f1_macro, rtol=0, atol=1e-12)
        preproc = base.SOURCE / dataset / "seed_00" / "fold_00" / "preprocessing.pkl"
        checkpoint = (base.XAI / "rq4_fidelity_v1" / "checkpoints_v1" / dataset /
                      "seed_00" / "fold_00" / model_name / "fidelity_checkpoint.npz")
        with preproc.open("rb") as stream:
            bundle = pickle.load(stream)
        test_idx = np.asarray(bundle["test_idx"], dtype=np.int64)
        feature_names = np.asarray(bundle["selected_feature_names"], dtype=str)
        X_test = np.asarray(bundle["variance_filter"].transform(
            bundle["preprocessor"].transform(data["X_raw"].iloc[test_idx])), dtype=np.float32)
        y_test = np.asarray(data["y"], dtype=np.int16)[test_idx]
        groups = np.asarray(data["groups"])[test_idx]
        classes = len(np.unique(data["y"]))
        with np.load(checkpoint, allow_pickle=False) as saved:
            rank_rows = pd.Index(test_idx).get_indexer(saved["reference_indices"])
            assert len(rank_rows) == 500 and np.all(rank_rows >= 0)
            mask = np.ones(len(test_idx), dtype=bool)
            mask[rank_rows] = False
            mask &= ~np.isin(groups, groups[rank_rows])
            X = X_test[mask]
            y = y_test[mask]
            fill = saved["fill_values"].copy()
            orders = {key: saved[key].copy() for key in
                      ("shap_top_order", "lime_top_order", "shap_bottom_order", "lime_bottom_order")}
            random_order = saved["random_orders"][0].copy()
        assert len(X) == int(frame.heldout_rows.iloc[0])
        predict = base.predictor(dataset, model_name, feature_names, classes, {})
        X = predict.model_input(X)
        clean = predict(X)
        clean_f1 = base.metric(y, clean, classes)["f1_macro"]
        checks = [(k, method, "top", -1, orders[f"{method.lower()}_top_order"])
                  for k in (1, 10, 20) for method in ("SHAP", "LIME")]
        checks += [(20, method, "bottom", -1, orders[f"{method.lower()}_bottom_order"])
                   for method in ("SHAP", "LIME")]
        checks += [(10, "RANDOM", "random", 0, random_order)]
        max_difference = 0.0
        for k, method, ranking, repeat, order in checks:
            masked = X.copy()
            masked[:, order[:k]] = fill[order[:k]]
            prediction = predict(masked)
            observed = base.metric(y, prediction, classes)["f1_macro"]
            stored = frame.loc[(frame.k == k) & (frame.method == method) &
                               (frame.ranking == ranking) & (frame.repeat == repeat)]
            assert len(stored) == 1
            difference = abs(observed - float(stored.masked_f1_macro.iloc[0]))
            max_difference = max(max_difference, difference)
            assert difference <= 1e-12, (dataset, model_name, k, method, difference)
        assert abs(clean_f1 - float(frame.clean_f1_macro.iloc[0])) <= 1e-12
        output.append({"dataset": dataset, "model": model_name, "status": "passed",
                       "recomputed_conditions": len(checks),
                       "maximum_f1_difference": max_difference,
                       "source_curve_sha256": base.sha256(metrics_path)})
        print("AUDITED", dataset, model_name, max_difference, flush=True)
    return output


def main() -> None:
    rows = []
    for dataset in ("cicids2017", "edgeiiot"):
        rows.extend(check_dataset(dataset))
    frame = pd.DataFrame(rows)
    assert len(frame) == 18 and frame.recomputed_conditions.sum() == 162
    path = CURVES / "heldout_curve_audit.csv"
    frame.to_csv(path, index=False)
    payload = {"passed_groups": 18, "recomputed_conditions": 162,
               "audit_sha256": base.sha256(path),
               "scope": "Selected k=1,10,20 top; k=20 bottom; k=10 random repeat 0"}
    (CURVES / "audit_manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
