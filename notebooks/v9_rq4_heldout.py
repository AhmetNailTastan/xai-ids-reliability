"""Evaluate fixed RQ4 rankings on un-explained outer-test rows at k=5."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

import cic_destination_port_ablation as cic


ROOT = Path(__file__).resolve().parents[1]
XAI = ROOT / "revision_runs" / "xai_full_v1"
SOURCE = ROOT / "revision_runs" / "classical_full_v1"
NEURAL = ROOT / "revision_runs" / "neural_full_v1"
OUTPUT = ROOT / "revision_runs" / "v10_rq4_heldout_corrected_v1"
MODELS = ("CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def edge_data() -> dict:
    report = json.loads((SOURCE / "edgeiiot" / "preparation_report.json").read_text(encoding="utf-8"))
    raw = Path(report["raw_path"])
    assert sha256(raw) == report["raw_sha256"]
    notebook = json.loads((ROOT / "notebooks" / "07_fold_safe_classical_full_rerun.ipynb").read_text(encoding="utf-8"))
    source = ["".join(cell["source"]) for cell in notebook["cells"]
              if cell["cell_type"] == "code" and "def prepare_edgeiiot(" in "".join(cell["source"])]
    assert len(source) == 1
    tree = ast.parse(source[0])
    nodes = [node for node in tree.body if
             isinstance(node, ast.FunctionDef) and node.name == "prepare_edgeiiot" or
             isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "EDGE_DROP_COLUMNS" for t in node.targets)]
    namespace = {"Path": Path, "pd": pd, "np": np, "LabelEncoder": LabelEncoder,
                 "sha256_file": sha256}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                 "original_edge_preparation", "exec"), namespace)
    data = namespace["prepare_edgeiiot"](raw, class_cap=report["class_cap"],
                                           sampling_seed=report["sampling_seed"])
    assert data["report"]["final_rows"] == report["final_rows"]
    assert data["report"]["class_counts"] == report["class_counts"]
    return data


def source_data(dataset: str) -> dict:
    if dataset == "edgeiiot":
        return edge_data()
    if dataset == "cicids2017":
        return cic._prepared_data()
    raise ValueError(dataset)


class DNN(torch.nn.Module):
    def __init__(self, features: int, classes: int):
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(features, 256), torch.nn.BatchNorm1d(256), torch.nn.ReLU(),
            torch.nn.Dropout(0.3), torch.nn.Linear(256, 128), torch.nn.BatchNorm1d(128),
            torch.nn.ReLU(), torch.nn.Dropout(0.3), torch.nn.Linear(128, 64),
            torch.nn.BatchNorm1d(64), torch.nn.ReLU(), torch.nn.Dropout(0.2),
            torch.nn.Linear(64, classes),
        )

    def forward(self, values):
        return self.network(values)


class LSTM(torch.nn.Module):
    def __init__(self, features: int, classes: int):
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size=1, hidden_size=128, num_layers=2,
                                  batch_first=True, dropout=0.3)
        self.classifier = torch.nn.Sequential(torch.nn.Linear(128, 64), torch.nn.ReLU(),
                                              torch.nn.Dropout(0.2), torch.nn.Linear(64, classes))

    def forward(self, values):
        _, (hidden, _) = self.lstm(values.unsqueeze(-1))
        return self.classifier(hidden[-1])


def predictor(dataset: str, model_name: str, feature_names: np.ndarray,
              classes: int, sources: dict):
    if model_name not in ("DNN", "LSTM"):
        path = SOURCE / dataset / "seed_00" / "fold_00" / "models" / f"{model_name}.pkl"
        sources[str(path.relative_to(ROOT))] = sha256(path)
        with path.open("rb") as stream:
            bundle = pickle.load(stream)
        assert np.array_equal(bundle["selected_feature_names"], feature_names)
        model = bundle["model"]
        def predict(values):
            probabilities = np.asarray(model.predict_proba(values), dtype=np.float64)
            assert probabilities.shape == (len(values), classes)
            return np.argmax(probabilities, axis=1).astype(np.int16)
        predict.model_input = lambda values: values
        return predict

    folder = NEURAL / dataset / "seed_00" / "fold_00"
    scaler_path = folder / "neural_scaler.pkl"
    model_path = folder / model_name / "checkpoint.pt"
    for path in (scaler_path, model_path):
        sources[str(path.relative_to(ROOT))] = sha256(path)
    with scaler_path.open("rb") as stream:
        scaler = pickle.load(stream)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    assert checkpoint["dataset"] == dataset and checkpoint["model"] == model_name
    assert np.array_equal(np.asarray(checkpoint["selected_feature_names"]), feature_names)
    architecture = DNN if model_name == "DNN" else LSTM
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = architecture(len(feature_names), classes)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    def model_input(values):
        return scaler.transform(np.asarray(values, dtype=np.float64)).astype(np.float32)
    def predict(values):
        transformed = np.asarray(values, dtype=np.float32)
        batches = []
        batch_size = 2048 if model_name == "DNN" else 128
        with torch.inference_mode():
            for start in range(0, len(transformed), batch_size):
                batch = torch.from_numpy(np.ascontiguousarray(transformed[start:start + batch_size])).to(device)
                batches.append(torch.argmax(model(batch), dim=1).cpu().numpy().astype(np.int16))
        return np.concatenate(batches)
    predict.model_input = model_input
    predict.device_type = device.type
    return predict


def verify_reference_masks(ranking, reference_values: np.ndarray, predict) -> int:
    """Check masked predictions, allowing rare CPU/GPU neural argmax ties."""
    assert np.array_equal(predict(reference_values), ranking["clean_predictions"])
    fill = ranking["fill_values"]
    checked = 0
    cpu_neural = getattr(predict, "device_type", None) == "cpu"
    disagreement_conditions = 0

    def check(actual: np.ndarray, expected: np.ndarray, label: tuple) -> None:
        nonlocal disagreement_conditions
        disagreements = int(np.count_nonzero(actual != expected))
        if disagreements:
            assert cpu_neural and disagreements <= 1, (label, disagreements)
            disagreement_conditions += 1

    for name in ("shap_top", "shap_bottom", "lime_top", "lime_bottom"):
        order = ranking[f"{name}_order"]
        for k in range(1, 21):
            masked = reference_values.copy()
            masked[:, order[:k]] = fill[order[:k]]
            check(predict(masked), ranking[f"{name}_predictions"][k - 1], (name, k))
            checked += 1
    for repeat, order in enumerate(ranking["random_orders"]):
        for k in range(1, 21):
            masked = reference_values.copy()
            masked[:, order[:k]] = fill[order[:k]]
            check(predict(masked), ranking["random_predictions"][repeat, k - 1], (repeat, k))
            checked += 1
    assert disagreement_conditions <= 12, disagreement_conditions
    if disagreement_conditions:
        print(f"CPU neural reference guard: {disagreement_conditions}/{checked} conditions "
              "had one argmax disagreement out of 500 rows", flush=True)
    return checked


def metric(y: np.ndarray, predictions: np.ndarray, classes: int) -> dict:
    labels = np.arange(classes)
    return {"f1_macro": float(f1_score(y, predictions, average="macro", labels=labels,
                                       zero_division=0)),
            "f1_weighted": float(f1_score(y, predictions, average="weighted", labels=labels,
                                          zero_division=0)),
            "accuracy": float(accuracy_score(y, predictions))}


def evaluate(data: dict, dataset: str, model_name: str) -> dict:
    start = time.perf_counter()
    sources = {}
    preproc_path = SOURCE / dataset / "seed_00" / "fold_00" / "preprocessing.pkl"
    ranking_path = (XAI / "rq4_fidelity_v1" / "checkpoints_v1" / dataset /
                    "seed_00" / "fold_00" / model_name / "fidelity_checkpoint.npz")
    for path in (preproc_path, ranking_path):
        sources[str(path.relative_to(ROOT))] = sha256(path)
    with preproc_path.open("rb") as stream:
        bundle = pickle.load(stream)
    assert bundle["seed"] == 0 and bundle["fold"] == 0
    test_idx = np.asarray(bundle["test_idx"], dtype=np.int64)
    feature_names = np.asarray(bundle["selected_feature_names"], dtype=str)
    X_test = bundle["variance_filter"].transform(
        bundle["preprocessor"].transform(data["X_raw"].iloc[test_idx]))
    X_test = np.asarray(X_test, dtype=np.float32)
    y_test = np.asarray(data["y"], dtype=np.int16)[test_idx]
    classes = int(len(np.unique(data["y"])))
    assert X_test.shape == (len(test_idx), len(feature_names))
    predict = predictor(dataset, model_name, feature_names, classes, sources)
    X_model = predict.model_input(X_test)
    with np.load(ranking_path, allow_pickle=False) as ranking:
        reference_indices = ranking["reference_indices"].copy()
        assert np.array_equal(ranking["feature_names"], feature_names)
        assert np.array_equal(np.sort(np.unique(reference_indices)), np.sort(reference_indices))
        lookup = pd.Index(test_idx).get_indexer(reference_indices)
        assert np.all(lookup >= 0) and len(np.unique(lookup)) == 500
        assert np.array_equal(y_test[lookup], ranking["reference_classes"])
        heldout_mask = np.ones(len(test_idx), dtype=bool)
        heldout_mask[lookup] = False
        group_hashes = np.asarray(data["groups"])[test_idx]
        same_group_as_ranking = heldout_mask & np.isin(group_hashes, group_hashes[lookup])
        heldout_mask[same_group_as_ranking] = False
        X_heldout = X_model[heldout_mask]
        y_heldout = y_test[heldout_mask]
        indices = test_idx[heldout_mask]
        heldout_groups = group_hashes[heldout_mask]
        assert np.intersect1d(group_hashes[lookup], heldout_groups).size == 0
        fill = ranking["fill_values"].copy()
        orders = {key: ranking[key].copy() for key in (
            "shap_top_order", "shap_bottom_order", "lime_top_order", "lime_bottom_order")}
        random_orders = ranking["random_orders"].copy()
        reference_masks_verified = verify_reference_masks(ranking, X_model[lookup], predict)
    clean = predict(X_heldout)
    predictions = {"clean": clean}
    for name, order in orders.items():
        masked = X_heldout.copy()
        masked[:, order[:5]] = fill[order[:5]]
        predictions[name] = predict(masked)
    random_predictions = np.empty((30, len(y_heldout)), dtype=np.int16)
    for repeat, order in enumerate(random_orders):
        masked = X_heldout.copy()
        masked[:, order[:5]] = fill[order[:5]]
        random_predictions[repeat] = predict(masked)
    metrics = {name: metric(y_heldout, pred, classes) for name, pred in predictions.items()}
    random_metrics = [metric(y_heldout, pred, classes) for pred in random_predictions]
    shap_drop = metrics["clean"]["f1_macro"] - metrics["shap_top_order"]["f1_macro"]
    lime_drop = metrics["clean"]["f1_macro"] - metrics["lime_top_order"]["f1_macro"]
    result = {
        "dataset": dataset, "model": model_name, "k": 5,
        "ranking_rows": 500, "heldout_rows": len(indices),
        "excluded_ranking_group_overlap_rows": int(same_group_as_ranking.sum()),
        "heldout_feature_groups": int(np.unique(heldout_groups).size),
        "heldout_classes": int(np.unique(y_heldout).size),
        "reference_mask_conditions_verified": reference_masks_verified,
        "masking_space": "neural_scaled" if model_name in ("DNN", "LSTM") else "classical_model_input",
        "clean_f1_macro": metrics["clean"]["f1_macro"],
        "shap_top_delta_f1_macro": shap_drop,
        "lime_top_delta_f1_macro": lime_drop,
        "shap_minus_lime_delta_f1_macro": shap_drop - lime_drop,
        "shap_bottom_delta_f1_macro": metrics["clean"]["f1_macro"] - metrics["shap_bottom_order"]["f1_macro"],
        "lime_bottom_delta_f1_macro": metrics["clean"]["f1_macro"] - metrics["lime_bottom_order"]["f1_macro"],
        "random_delta_f1_macro_mean": float(np.mean([metrics["clean"]["f1_macro"] - value["f1_macro"] for value in random_metrics])),
        "elapsed_seconds": time.perf_counter() - start,
    }
    folder = OUTPUT / dataset / model_name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "predictions.npz", test_indices=indices, labels=y_heldout,
                        feature_group_hashes=heldout_groups,
                        random_predictions=random_predictions, **predictions)
    result["predictions_sha256"] = sha256(folder / "predictions.npz")
    result["sources"] = sources
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(dataset, model_name, "heldout", len(indices), "SHAP-LIME", round(shap_drop - lime_drop, 6),
          "seconds", round(result["elapsed_seconds"], 2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("edgeiiot", "cicids2017"), required=True)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    data = source_data(args.dataset)
    models = (args.model,) if args.model else MODELS
    for model in models:
        evaluate(data, args.dataset, model)


if __name__ == "__main__":
    main()
