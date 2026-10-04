"""Read-only replay of a locked RQ4 classical fidelity checkpoint.

Requires the original trained model, SHAP/LIME checkpoint, reference transform,
masking plan, and saved RQ4 checkpoint. It never overwrites historical results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rq4_classical_replay import recompute_group  # noqa: E402

CLASSICAL_MODELS = ("CB", "DT", "ET", "LGBM", "LR", "RF", "XGB")
MODEL_BUNDLE_NAMES = {
    "CB": "CatBoost",
    "DT": "DecisionTree",
    "ET": "ExtraTrees",
    "LGBM": "LightGBM",
    "LR": "LogisticRegression",
    "RF": "RandomForest",
    "XGB": "XGBoost",
}
DATASETS = ("cicids2017", "edgeiiot")
STRICT_TOLERANCE = 1e-12
FLOAT32_TOLERANCE = float(2 * np.finfo(np.float32).eps)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_source(root: Path, relative: str, expected_hash: str) -> Path:
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    actual_hash = sha256(path)
    if actual_hash != expected_hash:
        raise ValueError(f"source SHA256 mismatch: {path}")
    return path


def check_arrays(actual: dict, saved_path: Path) -> tuple[float, float]:
    maximum_strict = 0.0
    maximum_probability = 0.0
    with np.load(saved_path, allow_pickle=False) as saved:
        for key, values in actual.items():
            expected = saved[key]
            if expected.shape != values.shape:
                raise ValueError(f"{key}: shape {values.shape} != {expected.shape}")
            if key.endswith("probability_drop") or key == "clean_probabilities":
                difference = float(np.max(np.abs(values.astype(np.float64) - expected.astype(np.float64))))
                maximum_probability = max(maximum_probability, difference)
                if difference > FLOAT32_TOLERANCE:
                    raise ValueError(f"{key}: probability difference {difference}")
            elif np.issubdtype(expected.dtype, np.floating):
                difference = float(np.max(np.abs(values.astype(np.float64) - expected.astype(np.float64))))
                maximum_strict = max(maximum_strict, difference)
                if difference > STRICT_TOLERANCE:
                    raise ValueError(f"{key}: strict difference {difference}")
            elif not np.array_equal(values, expected):
                raise ValueError(f"{key}: values differ")
    return maximum_strict, maximum_probability


def check_metrics(actual: pd.DataFrame, saved_path: Path) -> tuple[float, float]:
    saved = pd.read_csv(saved_path)
    if list(actual.columns) != list(saved.columns) or len(actual) != len(saved):
        raise ValueError("saved metrics schema differs")
    maximum_strict = 0.0
    maximum_probability = 0.0
    for column in actual.columns:
        if pd.api.types.is_numeric_dtype(actual[column]):
            difference = float(np.max(np.abs(actual[column].to_numpy(dtype=np.float64) - saved[column].to_numpy(dtype=np.float64))))
            if column == "probability_drop_mean":
                maximum_probability = max(maximum_probability, difference)
                tolerance = FLOAT32_TOLERANCE
            else:
                maximum_strict = max(maximum_strict, difference)
                tolerance = STRICT_TOLERANCE
            if difference > tolerance:
                raise ValueError(f"{column}: metric difference {difference}")
        elif not actual[column].equals(saved[column]):
            raise ValueError(f"{column}: values differ")
    return maximum_strict, maximum_probability


def replay(root: Path, dataset: str, model_name: str) -> dict:
    if dataset not in DATASETS or model_name not in CLASSICAL_MODELS:
        raise ValueError("only the two registered datasets and seven classical models are supported")
    base = root / "revision_runs" / "xai_full_v1"
    protocol_dir = base / "rq4_fidelity_v1" / "protocol"
    registry_path = protocol_dir / "rq4_fidelity_input_registry.csv"
    protocol_path = protocol_dir / "rq4_fidelity_protocol.json"
    plan_path = protocol_dir / "rq4_masking_plan.npz"
    registry = pd.read_csv(registry_path)
    selected = registry.loc[registry.dataset.eq(dataset) & registry.model.eq(model_name)]
    if len(selected) != 1 or selected.iloc[0].family != "classical":
        raise ValueError("model-dataset group absent from locked RQ4 registry")
    row = selected.iloc[0]
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if sha256(registry_path) != protocol["input_registry"]["sha256"]:
        raise ValueError("input registry hash differs from locked protocol")
    if sha256(plan_path) != protocol["masking_plan"]["sha256"]:
        raise ValueError("masking plan hash differs from locked protocol")
    model_path = checked_source(root, row.model_path, row.model_sha256)
    shap_path = checked_source(root, row.shap_checkpoint_path, row.shap_checkpoint_sha256)
    lime_path = checked_source(root, row.lime_checkpoint_path, row.lime_checkpoint_sha256)
    reference_path = base / "reference_transforms" / dataset / "seed_00" / "fold_00" / "reference_matrices.npz"
    if sha256(reference_path) != row.reference_transform_sha256:
        raise ValueError("reference transform hash differs from locked registry")

    # Pickle files must only be opened from a trusted, locally generated experiment.
    with model_path.open("rb") as stream:
        model_bundle = pickle.load(stream)
    if not isinstance(model_bundle, dict) or model_bundle["dataset_key"] != dataset:
        raise ValueError("invalid classical model bundle")
    if model_bundle["model_name"] != MODEL_BUNDLE_NAMES[model_name] or (model_bundle["seed"], model_bundle["fold"]) != (0, 0):
        raise ValueError("model checkpoint is not seed 0, fold 0")
    model = model_bundle["model"]
    with np.load(reference_path, allow_pickle=False) as reference:
        values = reference["X_classical"].copy()
        labels = reference["class_indices"].copy()
        feature_names = reference["selected_feature_names"].copy()
        reference_indices = reference["absolute_indices"].copy()
    if not np.array_equal(np.asarray(model_bundle["selected_feature_names"], dtype=str), feature_names):
        raise ValueError("model and reference feature order differ")
    with np.load(plan_path, allow_pickle=False) as plan:
        k_values = plan["k_values"].copy()
        fill_values = plan[f"{dataset}_classical_fill_values"].copy()
        random_orders = plan[f"{dataset}_random_feature_orders"].copy()
        if not np.array_equal(plan[f"{dataset}_feature_names"], feature_names):
            raise ValueError("masking plan feature order differs")
        if not np.array_equal(plan[f"{dataset}_reference_indices"], reference_indices):
            raise ValueError("masking plan reference rows differ")
    with np.load(shap_path, allow_pickle=False) as shap:
        shap_importance = shap["local_global_importance"].copy()
        if not np.array_equal(shap["absolute_indices"], reference_indices) or not np.array_equal(shap["local_feature_names"], feature_names):
            raise ValueError("SHAP checkpoint rows or features differ")
        if not np.array_equal(shap["class_indices"], labels) or not bool(shap["completed"].item()):
            raise ValueError("SHAP checkpoint labels or completion differ")
    with np.load(lime_path, allow_pickle=False) as lime:
        lime_importance = lime["global_importance"].copy()
        if not np.array_equal(lime["reference_indices"], reference_indices) or not np.array_equal(lime["feature_names"], feature_names):
            raise ValueError("LIME checkpoint rows or features differ")
        if not np.array_equal(lime["reference_classes"], labels):
            raise ValueError("LIME checkpoint labels differ")
        if not np.all(lime["completed"] == 1):
            raise ValueError("LIME checkpoint is incomplete")
    if not np.array_equal(model.classes_, np.arange(int(row.classes))):
        raise ValueError("model classes differ from locked registry")

    metrics, arrays = recompute_group(
        dataset=dataset, model_name=model_name, model=model, values=values,
        labels=labels, fill_values=fill_values, shap_importance=shap_importance,
        lime_importance=lime_importance, random_orders=random_orders,
        k_values=k_values, class_count=int(row.classes),
    )
    arrays.update({"reference_indices": reference_indices, "reference_classes": labels,
                   "feature_names": feature_names, "k_values": k_values})
    checkpoint_dir = base / "rq4_fidelity_v1" / "checkpoints_v1" / dataset / "seed_00" / "fold_00" / model_name
    metadata_path = checkpoint_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    checkpoint_path = checkpoint_dir / "fidelity_checkpoint.npz"
    metrics_path = checkpoint_dir / "fidelity_metrics.csv"
    if sha256(checkpoint_path) != metadata["checkpoint_sha256"] or sha256(metrics_path) != metadata["metrics_sha256"]:
        raise ValueError("historical RQ4 checkpoint hash mismatch")
    if metadata["rq4_protocol_sha256"] != sha256(protocol_path):
        raise ValueError("RQ4 protocol hash mismatch")
    if metadata["masking_plan_sha256"] != sha256(plan_path):
        raise ValueError("RQ4 masking hash mismatch")
    expected_sources = {
        "model": sha256(model_path),
        "reference": sha256(reference_path),
        "shap": sha256(shap_path),
        "lime": sha256(lime_path),
        "masking_plan": sha256(plan_path),
    }
    if metadata["source_hashes"] != expected_sources:
        raise ValueError("RQ4 metadata source hashes differ")
    strict_arrays, probability_arrays = check_arrays(arrays, checkpoint_path)
    strict_metrics, probability_metrics = check_metrics(metrics, metrics_path)
    if len(metrics) != 680 or len(values) != 500:
        raise ValueError("unexpected reference or metric row count")
    return {
        "status": "passed",
        "dataset": dataset,
        "model": model_name,
        "reference_rows": len(values),
        "metric_rows": len(metrics),
        "random_repeats": len(random_orders),
        "maximum_strict_difference": max(strict_arrays, strict_metrics),
        "maximum_float32_probability_difference": max(probability_arrays, probability_metrics),
        "float32_probability_tolerance": FLOAT32_TOLERANCE,
        "checkpoint_sha256": sha256(checkpoint_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True, help="Original experiment root with revision_runs")
    parser.add_argument("--dataset", choices=DATASETS, default="edgeiiot")
    parser.add_argument("--model", choices=CLASSICAL_MODELS, default="DT")
    parser.add_argument("--output", type=Path, help="Optional report JSON; no historical artifact is changed")
    args = parser.parse_args()
    result = replay(args.project_root.resolve(), args.dataset, args.model)
    content = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    print(content, end="")


if __name__ == "__main__":
    main()
