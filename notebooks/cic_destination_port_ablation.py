"""Paired CIC-IDS-2017 Destination Port retraining pilot.

Run from Jupyter with ``%run <absolute path to this file>`` and then call
``check_port_ablation_sources()`` and ``run_port_ablation_pilot()``.

The original data preparation function and saved fold/model artifacts are
read-only. New results go to a separate revision_runs directory.
"""

from __future__ import annotations

import ast
from collections import Counter
from functools import lru_cache
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_NOTEBOOK = PROJECT_ROOT / "notebooks" / "07_fold_safe_classical_full_rerun.ipynb"
SOURCE_ROOT = PROJECT_ROOT / "revision_runs" / "classical_full_v1" / "cicids2017"
RESULT_ROOT = PROJECT_ROOT / "revision_runs" / "cic_destination_port_ablation_v1"
REPORT_PATH = SOURCE_ROOT / "preparation_report.json"
PORT_FEATURE = "Destination Port"
PROTOCOL_VERSION = 1
PREPARATION_CELL_SHA256 = "d86ea5eb7f8fc107f7e70e8d89440fd99f244207b8ee658eb4bb0c5eec326e8f"
EXPECTED_RAW_SHA256 = "6563e37e2d5c908914ce00d5e8eae1897c250db1b6482acab89d2783ffdbf87c"
MODEL_NAMES = {"DT": "DecisionTree", "RF": "RandomForest", "XGB": "XGBoost",
               "LGBM": "LightGBM", "CB": "CatBoost", "ET": "ExtraTrees",
               "LR": "LogisticRegression"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_report() -> dict:
    if not REPORT_PATH.is_file() or not SOURCE_NOTEBOOK.is_file():
        raise FileNotFoundError("Original preparation report or notebook is missing")
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    if report["raw_sha256"] != EXPECTED_RAW_SHA256:
        raise RuntimeError("Original raw-data fingerprint changed")
    return report


def check_port_ablation_sources() -> dict:
    """Read-only preflight; does not train a model or write a result."""
    report = _source_report()
    paths = [Path(value) for value in report["raw_paths"]]
    if len(paths) != 8 or any(not path.is_file() for path in paths):
        raise FileNotFoundError("Expected eight original CIC CSV files")
    mismatches = {}
    for path in paths:
        actual = _sha256_file(path)
        expected = report["file_sha256"][path.name]
        if actual != expected:
            mismatches[path.name] = (actual, expected)
    if mismatches:
        raise RuntimeError(f"Raw CSV hash mismatch: {mismatches}")
    fold_dir = SOURCE_ROOT / "seed_00" / "fold_00"
    for path in [fold_dir / "preprocessing.pkl", fold_dir / "models" / "DT.pkl"]:
        if not path.is_file():
            raise FileNotFoundError(path)
    print("Source check passed: eight CIC CSVs, original split, DT checkpoint")
    print("Original raw SHA256:", report["raw_sha256"])
    print("New output directory:", RESULT_ROOT)
    return {"csv_files": len(paths), "raw_sha256": report["raw_sha256"],
            "output_directory": str(RESULT_ROOT)}


def _original_preparation_function():
    notebook = json.loads(SOURCE_NOTEBOOK.read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in notebook["cells"]
             if cell["cell_type"] == "code" and
             "def prepare_cicids2017(" in "".join(cell["source"])]
    if len(cells) != 1:
        raise RuntimeError("Could not uniquely identify original CIC preparation cell")
    source = cells[0]
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != PREPARATION_CELL_SHA256:
        raise RuntimeError("Original CIC preparation code changed; audit before running")
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"mix_uint64", "prepare_cicids2017"}]
    if {node.name for node in functions} != {"mix_uint64", "prepare_cicids2017"}:
        raise RuntimeError("Original preparation functions are missing")
    namespace = {"np": np, "pd": pd, "Path": Path, "Counter": Counter,
                 "gc": gc, "json": json, "hashlib": hashlib,
                 "LabelEncoder": LabelEncoder, "INTERNAL_TARGET": "__target__",
                 "sha256_file": _sha256_file}
    module = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))
    exec(compile(module, str(SOURCE_NOTEBOOK), "exec"), namespace)
    return namespace["prepare_cicids2017"]


@lru_cache(maxsize=1)
def _prepared_data():
    report = _source_report()
    prepare = _original_preparation_function()
    data = prepare([Path(value) for value in report["raw_paths"]],
                   class_cap=report["class_cap"],
                   minimum_class_size=report["minimum_class_size"],
                   sampling_seed=report["sampling_seed"],
                   chunk_size=report["chunk_size"])
    if data["report"]["raw_sha256"] != report["raw_sha256"]:
        raise RuntimeError("Reconstructed raw-data fingerprint differs")
    if len(data["X_raw"]) != report["final_rows"]:
        raise RuntimeError("Reconstructed row count differs")
    if PORT_FEATURE not in data["X_raw"].columns:
        raise RuntimeError("Destination Port is absent from raw features")
    labels = pd.Series(data["y_text"], dtype="string").map(
        lambda value: " ".join(str(value).replace("\ufffd", "-").split()).strip()
    )
    encoder = LabelEncoder()
    data["y"] = encoder.fit_transform(labels)
    data["classes"] = encoder.classes_
    if len(encoder.classes_) != report["class_count"]:
        raise RuntimeError("Reconstructed class count differs")
    print(f"Reconstructed {len(data['X_raw']):,} original sampled rows")
    return data


@lru_cache(maxsize=10)
def _split_indices(seed: int):
    data = _prepared_data()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(splitter.split(data["X_raw"], data["y"], groups=data["groups"]))


def _fold_inputs(data: dict, seed: int, fold: int):
    fold_dir = SOURCE_ROOT / f"seed_{seed:02d}" / f"fold_{fold:02d}"
    preprocessing_path = fold_dir / "preprocessing.pkl"
    if not preprocessing_path.is_file():
        raise FileNotFoundError(preprocessing_path)
    with preprocessing_path.open("rb") as stream:
        bundle = pickle.load(stream)
    train_idx, test_idx = _split_indices(seed)[fold]
    if bundle["raw_sha256"] != EXPECTED_RAW_SHA256 or bundle["seed"] != seed or bundle["fold"] != fold:
        raise RuntimeError("Original preprocessing metadata mismatch")
    if not np.array_equal(bundle["train_idx"], train_idx) or not np.array_equal(bundle["test_idx"], test_idx):
        raise RuntimeError("Reconstructed train/test split differs from original")
    if set(data["groups"][train_idx]).intersection(data["groups"][test_idx]):
        raise RuntimeError("Train/test feature-group overlap")
    preprocessor = bundle["preprocessor"]
    if not isinstance(preprocessor.named_transformers_.get("numeric"), StandardScaler):
        raise RuntimeError("Feature-wise StandardScaler assumption does not hold")
    if "categorical" in preprocessor.named_transformers_:
        raise RuntimeError("Unexpected categorical transform; inspect before ablation")
    X_train = bundle["variance_filter"].transform(
        preprocessor.transform(data["X_raw"].iloc[train_idx]))
    X_test = bundle["variance_filter"].transform(
        preprocessor.transform(data["X_raw"].iloc[test_idx]))
    names = np.asarray(bundle["selected_feature_names"], dtype=str)
    positions = np.flatnonzero(names == PORT_FEATURE)
    if len(positions) != 1 or X_train.shape[1] != len(names):
        raise RuntimeError("Destination Port does not map to one model feature")
    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
        raise RuntimeError("Non-finite model matrix")
    return fold_dir, preprocessing_path, train_idx, test_idx, X_train, X_test, int(positions[0]), names


def _metrics(y_true, predictions):
    return {"f1_macro": float(f1_score(y_true, predictions, average="macro")),
            "f1_weighted": float(f1_score(y_true, predictions, average="weighted")),
            "accuracy": float(accuracy_score(y_true, predictions))}


def _prediction_vector(predictions, expected_rows: int, class_count: int) -> np.ndarray:
    """CatBoost returns (n, 1); all metrics and checkpoints use class labels."""
    values = np.asarray(predictions)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or len(values) != expected_rows:
        raise RuntimeError(f"Unexpected prediction shape: {values.shape}")
    if not np.isfinite(values).all() or not np.array_equal(values, values.astype(np.int16)):
        raise RuntimeError("Predictions contain invalid class labels")
    values = values.astype(np.int16, copy=False)
    if not np.isin(values, np.arange(class_count)).all():
        raise RuntimeError("Predictions are outside the known classes")
    return values


def run_port_ablation(seed: int = 0, fold: int = 0, model: str = "DT") -> dict:
    """Retrain one classical model without Destination Port on its original split."""
    if model not in MODEL_NAMES or seed not in range(10) or fold not in range(5):
        raise ValueError("Expected model in MODEL_NAMES, seed 0..9, fold 0..4")
    start = time.perf_counter()
    data = _prepared_data()
    fold_dir, preprocessing_path, train_idx, test_idx, X_train, X_test, port, names = (
        _fold_inputs(data, seed, fold))
    source_path = fold_dir / "models" / f"{model}.pkl"
    with source_path.open("rb") as stream:
        source = pickle.load(stream)
    if (source["raw_sha256"] != EXPECTED_RAW_SHA256 or
            source["model_name"] != MODEL_NAMES[model] or
            source["seed"] != seed or source["fold"] != fold):
        raise RuntimeError("Original model checkpoint metadata mismatch")
    if not np.array_equal(source["selected_feature_names"], names):
        raise RuntimeError("Original model feature names differ from preprocessing")
    y_train, y_test = data["y"][train_idx], data["y"][test_idx]
    original_predictions = _prediction_vector(
        source["model"].predict(X_test), len(y_test), len(data["classes"]))
    original_metrics = _metrics(y_test, original_predictions)
    for name, value in original_metrics.items():
        if not np.isclose(value, source["metrics"][name], rtol=0, atol=1e-12):
            raise RuntimeError(f"Original {name} does not reproduce")
    fingerprints = {"raw_sha256": EXPECTED_RAW_SHA256,
                    "preprocessing_sha256": _sha256_file(preprocessing_path),
                    "model_sha256": _sha256_file(source_path),
                    "preparation_cell_sha256": PREPARATION_CELL_SHA256}
    result_path = RESULT_ROOT / f"seed_{seed:02d}" / f"fold_{fold:02d}" / f"{model}.npz"
    status = "saved"
    if result_path.exists():
        with np.load(result_path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata_json"].item()))
            if (metadata["protocol_version"] != PROTOCOL_VERSION or
                    metadata["model"] != model or metadata["seed"] != seed or
                    metadata["fold"] != fold or
                    metadata["fingerprints"] != fingerprints or
                    not np.array_equal(saved["test_idx"], test_idx) or
                    not np.array_equal(saved["y_test"], y_test) or
                    not np.array_equal(_prediction_vector(
                        saved["original_predictions"], len(y_test), len(data["classes"])),
                        original_predictions)):
                raise RuntimeError("Saved ablation checkpoint does not match sources")
            ablated_predictions = _prediction_vector(
                saved["ablated_predictions"], len(y_test), len(data["classes"])).copy()
        status = "loaded"
    else:
        keep = np.arange(X_train.shape[1]) != port
        ablated_model = clone(source["model"])
        ablated_model.fit(X_train[:, keep], y_train)
        ablated_predictions = _prediction_vector(
            ablated_model.predict(X_test[:, keep]), len(y_test), len(data["classes"]))
        metadata = {"protocol_version": PROTOCOL_VERSION, "dataset": "cicids2017",
                    "model": model, "seed": seed, "fold": fold,
                    "removed_feature": PORT_FEATURE, "removed_feature_index": port,
                    "original_feature_count": int(X_train.shape[1]),
                    "ablated_feature_count": int(keep.sum()),
                    "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
                    "fingerprints": fingerprints}
        result_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=result_path.parent, suffix=".npz", delete=False) as stream:
            temporary_path = Path(stream.name)
        try:
            np.savez_compressed(temporary_path, metadata_json=json.dumps(metadata, sort_keys=True),
                                test_idx=test_idx, y_test=y_test,
                                original_predictions=original_predictions,
                                ablated_predictions=ablated_predictions)
            os.replace(temporary_path, result_path)
        finally:
            temporary_path.unlink(missing_ok=True)
    ablated_metrics = _metrics(y_test, ablated_predictions)
    class_labels = np.arange(len(data["classes"]))
    original_class_f1 = f1_score(y_test, original_predictions, labels=class_labels,
                                 average=None, zero_division=0)
    ablated_class_f1 = f1_score(y_test, ablated_predictions, labels=class_labels,
                                average=None, zero_division=0)
    class_frame = pd.DataFrame({"class": data["classes"],
                                "support": np.bincount(y_test, minlength=len(class_labels)),
                                "original_f1": original_class_f1,
                                "without_port_f1": ablated_class_f1,
                                "delta_without_minus_original": ablated_class_f1 - original_class_f1})
    result = {"status": status, "model": model, "seed": seed, "fold": fold,
              "original": original_metrics, "without_port": ablated_metrics,
              "delta_f1_macro": ablated_metrics["f1_macro"] - original_metrics["f1_macro"],
              "checkpoint": str(result_path), "checkpoint_sha256": _sha256_file(result_path),
              "elapsed_seconds": time.perf_counter() - start,
              "per_class": class_frame}
    print(f"{status.upper()} {model} seed={seed} fold={fold}: "
          f"macro-F1 {original_metrics['f1_macro']:.6f} -> {ablated_metrics['f1_macro']:.6f}; "
          f"delta={result['delta_f1_macro']:+.6f}")
    print("Checkpoint:", result_path)
    return result


def run_port_ablation_pilot() -> dict:
    """First, low-cost paired test: original DT versus retrained no-Port DT."""
    return run_port_ablation(seed=0, fold=0, model="DT")


def run_port_ablation_grid(*, models, seeds, folds) -> pd.DataFrame:
    """Checkpointed grid; keep the first run small before adding models."""
    combinations = [(model, seed, fold) for model in models
                    for seed in seeds for fold in folds]
    rows = []
    for index, (model, seed, fold) in enumerate(combinations, start=1):
        result = run_port_ablation(seed=seed, fold=fold, model=model)
        rows.append({"model": model, "seed": seed, "fold": fold,
                     "status": result["status"],
                     "original_f1_macro": result["original"]["f1_macro"],
                     "without_port_f1_macro": result["without_port"]["f1_macro"],
                     "delta_f1_macro": result["delta_f1_macro"],
                     "checkpoint_sha256": result["checkpoint_sha256"]})
        print(f"Progress: {index}/{len(combinations)}", flush=True)
    return pd.DataFrame(rows)


def summarize_port_ablation_checkpoints(model: str = "DT") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read saved predictions without rerunning preparation or training."""
    if model not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {model}")
    paths = sorted(RESULT_ROOT.glob(f"seed_*/fold_*/{model}.npz"))
    if not paths:
        raise FileNotFoundError(f"No saved {model} ablation checkpoints")
    records = []
    for path in paths:
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata_json"].item()))
            if (metadata["protocol_version"] != PROTOCOL_VERSION or
                    metadata["model"] != model or
                    metadata["removed_feature"] != PORT_FEATURE or
                    metadata["fingerprints"]["raw_sha256"] != EXPECTED_RAW_SHA256):
                raise RuntimeError(f"Checkpoint metadata mismatch: {path}")
            y_test = saved["y_test"]
            original = _prediction_vector(
                saved["original_predictions"], len(y_test), 12)
            ablated = _prediction_vector(
                saved["ablated_predictions"], len(y_test), 12)
            original_metrics = _metrics(y_test, original)
            ablated_metrics = _metrics(y_test, ablated)
        records.append({"model": model, "seed": metadata["seed"],
                        "fold": metadata["fold"],
                        "original_f1_macro": original_metrics["f1_macro"],
                        "without_port_f1_macro": ablated_metrics["f1_macro"],
                        "delta_f1_macro": (ablated_metrics["f1_macro"] -
                                           original_metrics["f1_macro"]),
                        "checkpoint_sha256": _sha256_file(path)})
    frame = pd.DataFrame.from_records(records).sort_values(["seed", "fold"])
    if frame.duplicated(["seed", "fold"]).any():
        raise RuntimeError("Duplicate seed/fold checkpoints")
    by_seed = frame.groupby("seed", as_index=False).agg(
        folds=("fold", "size"),
        original_f1_macro=("original_f1_macro", "mean"),
        without_port_f1_macro=("without_port_f1_macro", "mean"),
        delta_f1_macro=("delta_f1_macro", "mean"),
    )
    print(f"{model}: {len(frame)}/50 checkpoints, {len(by_seed)}/10 seeds")
    print("Mean paired macro-F1 difference:", f"{frame['delta_f1_macro'].mean():+.6f}")
    return frame.reset_index(drop=True), by_seed
