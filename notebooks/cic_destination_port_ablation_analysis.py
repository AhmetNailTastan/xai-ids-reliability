"""Audit and summarize the focused CIC Destination Port retraining experiment."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from cic_destination_port_ablation import (
    EXPECTED_RAW_SHA256,
    MODEL_NAMES,
    PORT_FEATURE,
    PREPARATION_CELL_SHA256,
    PROJECT_ROOT,
    PROTOCOL_VERSION,
    RESULT_ROOT,
    SOURCE_ROOT,
    _metrics,
    _prediction_vector,
    _sha256_file,
    check_port_ablation_sources,
)


FOCUSED_MODELS = ("CB", "DT", "LGBM", "RF", "XGB")
ANALYSIS_ROOT = RESULT_ROOT / "analysis_v1"


def _save_or_verify_csv(frame: pd.DataFrame, path: Path) -> str:
    content = frame.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    encoded = content.encode("utf-8")
    if path.exists():
        if path.read_bytes() != encoded:
            raise RuntimeError(f"Existing analysis file differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
        try:
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return _sha256_file(path)


def _save_or_verify_json(value: dict, path: Path) -> str:
    encoded = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != encoded:
            raise RuntimeError(f"Existing analysis manifest differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
        try:
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return _sha256_file(path)


def audit_and_summarize_port_ablation() -> dict:
    """Recompute all saved metrics without loading or retraining any model."""
    check_port_ablation_sources()
    source_metrics_path = SOURCE_ROOT / "metrics_all.csv"
    report_path = SOURCE_ROOT / "preparation_report.json"
    source_metrics = pd.read_csv(source_metrics_path)
    source_metrics = source_metrics.set_index(["model", "seed", "fold"], verify_integrity=True)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    classes = sorted(report["class_counts"])
    if len(classes) != 12:
        raise RuntimeError("Unexpected CIC class count")

    fold_rows = []
    class_rows = []
    source_registry = []
    paired_test_sets = {}
    preprocessing_hashes = {}
    expected_keys = {(model, seed, fold) for model in FOCUSED_MODELS
                     for seed in range(10) for fold in range(5)}

    for model, seed, fold in sorted(expected_keys):
        path = RESULT_ROOT / f"seed_{seed:02d}" / f"fold_{fold:02d}" / f"{model}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {path}")
        fold_dir = SOURCE_ROOT / f"seed_{seed:02d}" / f"fold_{fold:02d}"
        preprocessing_path = fold_dir / "preprocessing.pkl"
        model_path = fold_dir / "models" / f"{model}.pkl"
        if (seed, fold) not in preprocessing_hashes:
            preprocessing_hashes[seed, fold] = _sha256_file(preprocessing_path)
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata_json"].item()))
            test_idx = saved["test_idx"]
            y_test = saved["y_test"]
            original = _prediction_vector(saved["original_predictions"], len(y_test), len(classes))
            ablated = _prediction_vector(saved["ablated_predictions"], len(y_test), len(classes))
        source_row = source_metrics.loc[model, seed, fold]
        if (metadata["protocol_version"] != PROTOCOL_VERSION or
                metadata["dataset"] != "cicids2017" or metadata["model"] != model or
                metadata["seed"] != seed or metadata["fold"] != fold or
                metadata["removed_feature"] != PORT_FEATURE or
                metadata["original_feature_count"] != int(source_row["features"]) or
                metadata["ablated_feature_count"] != int(source_row["features"]) - 1 or
                metadata["test_rows"] != len(y_test) or
                metadata["fingerprints"]["raw_sha256"] != EXPECTED_RAW_SHA256 or
                metadata["fingerprints"]["preparation_cell_sha256"] != PREPARATION_CELL_SHA256 or
                metadata["fingerprints"]["preprocessing_sha256"] != preprocessing_hashes[seed, fold] or
                metadata["fingerprints"]["model_sha256"] != _sha256_file(model_path)):
            raise RuntimeError(f"Checkpoint provenance mismatch: {path}")
        if (len(np.unique(test_idx)) != len(test_idx) or
                np.min(test_idx) < 0 or np.max(test_idx) >= report["final_rows"] or
                y_test.shape != test_idx.shape):
            raise RuntimeError(f"Invalid test index or label shape: {path}")
        if (seed, fold) in paired_test_sets:
            other_idx, other_y = paired_test_sets[seed, fold]
            if not np.array_equal(test_idx, other_idx) or not np.array_equal(y_test, other_y):
                raise RuntimeError(f"Non-paired test data: {path}")
        else:
            paired_test_sets[seed, fold] = (test_idx, y_test)

        baseline = _metrics(y_test, original)
        without_port = _metrics(y_test, ablated)
        if source_row["model_name"] != MODEL_NAMES[model]:
            raise RuntimeError(f"Original model name mismatch: {path}")
        for metric, observed in baseline.items():
            if not np.isclose(observed, source_row[metric], rtol=0, atol=1e-12):
                raise RuntimeError(f"Original {metric} does not reproduce: {path}")
        fold_rows.append({"model": model, "seed": seed, "fold": fold,
                          "test_rows": len(y_test),
                          "original_f1_macro": baseline["f1_macro"],
                          "without_port_f1_macro": without_port["f1_macro"],
                          "delta_f1_macro": without_port["f1_macro"] - baseline["f1_macro"],
                          "original_f1_weighted": baseline["f1_weighted"],
                          "without_port_f1_weighted": without_port["f1_weighted"],
                          "delta_f1_weighted": without_port["f1_weighted"] - baseline["f1_weighted"],
                          "original_accuracy": baseline["accuracy"],
                          "without_port_accuracy": without_port["accuracy"],
                          "delta_accuracy": without_port["accuracy"] - baseline["accuracy"]})
        labels = np.arange(len(classes))
        baseline_class = f1_score(y_test, original, labels=labels, average=None, zero_division=0)
        ablated_class = f1_score(y_test, ablated, labels=labels, average=None, zero_division=0)
        support = np.bincount(y_test.astype(np.int64), minlength=len(classes))
        for index, class_name in enumerate(classes):
            class_rows.append({"model": model, "seed": seed, "fold": fold,
                               "class": class_name, "support": int(support[index]),
                               "original_f1": baseline_class[index],
                               "without_port_f1": ablated_class[index],
                               "delta_f1": ablated_class[index] - baseline_class[index]})
        source_registry.append({"model": model, "seed": seed, "fold": fold,
                                "checkpoint_sha256": _sha256_file(path),
                                "original_model_sha256": metadata["fingerprints"]["model_sha256"],
                                "preprocessing_sha256": metadata["fingerprints"]["preprocessing_sha256"]})

    fold_frame = pd.DataFrame(fold_rows).sort_values(["model", "seed", "fold"]).reset_index(drop=True)
    class_frame = pd.DataFrame(class_rows).sort_values(["model", "seed", "fold", "class"]).reset_index(drop=True)
    seed_frame = fold_frame.groupby(["model", "seed"], as_index=False).agg(
        folds=("fold", "size"),
        original_f1_macro=("original_f1_macro", "mean"),
        without_port_f1_macro=("without_port_f1_macro", "mean"),
        delta_f1_macro=("delta_f1_macro", "mean"))
    model_frame = seed_frame.groupby("model", as_index=False).agg(
        seeds=("seed", "size"),
        original_f1_macro=("original_f1_macro", "mean"),
        without_port_f1_macro=("without_port_f1_macro", "mean"),
        delta_f1_macro=("delta_f1_macro", "mean"),
        minimum_seed_delta=("delta_f1_macro", "min"),
        maximum_seed_delta=("delta_f1_macro", "max"))
    negative_seeds = seed_frame.assign(negative=seed_frame["delta_f1_macro"] < 0)
    negative_seeds = negative_seeds.groupby("model")["negative"].sum()
    model_frame["negative_seed_means"] = model_frame["model"].map(negative_seeds).astype(int)
    class_summary = class_frame.groupby(["model", "class"], as_index=False).agg(
        folds=("fold", "size"), mean_support=("support", "mean"),
        original_f1=("original_f1", "mean"),
        without_port_f1=("without_port_f1", "mean"),
        delta_f1=("delta_f1", "mean"),
        minimum_fold_delta=("delta_f1", "min"),
        maximum_fold_delta=("delta_f1", "max"))
    if (len(fold_frame), len(seed_frame), len(model_frame), len(class_frame), len(class_summary)) != (250, 50, 5, 3000, 60):
        raise RuntimeError("Analysis row count mismatch")

    tables = {"fold_metrics.csv": fold_frame, "seed_summary.csv": seed_frame,
              "model_summary.csv": model_frame, "per_class_folds.csv": class_frame,
              "per_class_summary.csv": class_summary}
    output_hashes = {name: _save_or_verify_csv(frame, ANALYSIS_ROOT / name)
                     for name, frame in tables.items()}
    manifest = {"protocol_version": 1, "scope": "SHAP-rank-1 CIC classical models",
                "interpretation": "paired fixed-protocol retraining sensitivity, not leakage proof",
                "source_raw_sha256": EXPECTED_RAW_SHA256,
                "source_preparation_report_sha256": _sha256_file(report_path),
                "source_metrics_sha256": _sha256_file(source_metrics_path),
                "checkpoint_count": len(source_registry),
                "source_registry": source_registry,
                "output_sha256": output_hashes}
    manifest_hash = _save_or_verify_json(manifest, ANALYSIS_ROOT / "analysis_manifest.json")
    print(model_frame.to_string(index=False))
    print("Largest absolute mean class effects:")
    print(class_summary.iloc[class_summary["delta_f1"].abs().nlargest(10).index].to_string(index=False))
    print("Analysis directory:", ANALYSIS_ROOT)
    print("Manifest SHA256:", manifest_hash)
    return {"folds": fold_frame, "seeds": seed_frame, "models": model_frame,
            "per_class_folds": class_frame, "per_class_summary": class_summary,
            "manifest_sha256": manifest_hash, "analysis_root": ANALYSIS_ROOT}


if __name__ == "__main__":
    audit_and_summarize_port_ablation()
