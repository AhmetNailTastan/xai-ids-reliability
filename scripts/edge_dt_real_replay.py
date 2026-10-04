"""Rebuild Edge-IIoTset DT folds from raw data using the recorded notebook logic."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "07_fold_safe_classical_full_rerun.ipynb"
EXPECTED = ROOT / "tests" / "fixtures" / "edgeiiot_dt_expected.csv"
RAW_SHA256 = "53101fad091af20bee815860962a5016b802ee45d456a141042f6183094c3c1a"
NOTEBOOK_SHA256 = "c5f3a2bc16e643d3fa816aca7297a0be10c0fe8a8b3ad21bdb74aaf0a378a9fb"
EXPECTED_SHA256 = "0100977060997e9380d8aa861a2fe876bdf102df745e0368adc99b7f0dafc283"
NUMERIC_METRICS = ("f1_macro", "f1_weighted", "accuracy")
INTEGER_METRICS = ("train_rows", "test_rows", "features")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_rows() -> dict[tuple[int, int], dict[str, str]]:
    if sha256(EXPECTED) != EXPECTED_SHA256:
        raise ValueError("Frozen DT target fixture changed")
    with EXPECTED.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_key = {(int(row["seed"]), int(row["fold"])): row for row in rows}
    if len(rows) != 50 or len(by_key) != 50:
        raise ValueError("Expected 50 unique DT fold records")
    return by_key


def load_original_functions() -> dict[str, object]:
    if sha256(NOTEBOOK) != NOTEBOOK_SHA256:
        raise ValueError("Recorded training notebook changed; review before replay")
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace: dict[str, object] = {"__name__": "__replay_notebook__"}
    for index in (0, 1, 2, 4, 5, 7):
        source = "".join(notebook["cells"][index]["source"])
        exec(compile(source, f"{NOTEBOOK.name}:cell_{index}", "exec"), namespace)
    return namespace


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def check_one_real_explanation(namespace: dict[str, object], fold_data: dict[str, object], labels: list[str]) -> dict[str, object]:
    import numpy as np
    import shap
    from lime.lime_tabular import LimeTabularExplainer

    model = namespace["make_classical_model"]("edgeiiot", "DecisionTree", 0)
    model.fit(fold_data["X_train"], fold_data["y_train"])
    row = fold_data["X_test"][:1]
    probabilities = np.asarray(model.predict_proba(row), dtype=np.float64)
    predicted_class = int(np.argmax(probabilities[0]))

    explanation = shap.TreeExplainer(model)(row)
    shap_values = np.asarray(explanation.values, dtype=np.float64)
    expected_shape = (1, fold_data["X_train"].shape[1], len(labels))
    if shap_values.shape != expected_shape or not np.isfinite(shap_values).all():
        raise ValueError(f"Real-data SHAP shape/finite check failed: {shap_values.shape}")
    reconstructed = np.asarray(explanation.base_values, dtype=np.float64) + shap_values.sum(axis=1)
    additivity_error = float(np.max(np.abs(reconstructed - probabilities)))
    if additivity_error > 1e-6:
        raise ValueError(f"SHAP probability additivity error: {additivity_error}")

    lime_explainer = LimeTabularExplainer(
        fold_data["X_train"],
        feature_names=[str(name) for name in fold_data["selected_feature_names"]],
        class_names=labels,
        mode="classification",
        discretize_continuous=True,
        random_state=0,
    )
    lime_result = lime_explainer.explain_instance(
        row[0], model.predict_proba, labels=(predicted_class,),
        num_features=fold_data["X_train"].shape[1], num_samples=32000,
    )
    lime_pairs = lime_result.local_exp[predicted_class]
    if not lime_pairs or not np.isfinite([weight for _, weight in lime_pairs]).all():
        raise ValueError("Real-data LIME weights missing or nonfinite")
    return {
        "held_out_row_count": 1,
        "predicted_class": predicted_class,
        "class_count": len(labels),
        "shap_shape": list(shap_values.shape),
        "shap_probability_additivity_max_abs": additivity_error,
        "lime_feature_weights": len(lime_pairs),
        "lime_num_samples": 32000,
        "interpretation": "Real-data API/path check, not a manuscript XAI estimate",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "ML-EdgeIIoT-dataset.csv")
    parser.add_argument("--fold-limit", type=int, choices=(1, 50), default=50)
    args = parser.parse_args()

    raw = args.raw.resolve()
    if not raw.is_file():
        parser.error(f"Raw CSV not found: {raw}")
    raw_hash = sha256(raw)
    if raw_hash != RAW_SHA256:
        parser.error(f"Raw CSV SHA-256 differs: {raw_hash}; expected {RAW_SHA256}")
    targets = expected_rows()

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = ROOT / "revision_runs" / "laptop_edge_dt_replay" / run_id
    output.mkdir(parents=True, exist_ok=False)
    print(f"Fresh output: {output}", flush=True)
    print(f"Raw SHA-256: {raw_hash}", flush=True)

    original_cwd = Path.cwd()
    os.chdir(ROOT)
    started = time.perf_counter()
    report: dict[str, object] = {
        "status": "running",
        "raw_sha256": raw_hash,
        "source_notebook_sha256": NOTEBOOK_SHA256,
        "expected_metrics_sha256": EXPECTED_SHA256,
        "fold_limit": args.fold_limit,
        "python": sys.version.split()[0],
        "output": str(output),
    }
    try:
        namespace = load_original_functions()
        prepared = namespace["prepare_edgeiiot"](raw)
        prep_report = prepared["report"]
        if prep_report["final_rows"] != 66211 or prep_report["raw_feature_count"] != 46 or prep_report["class_count"] != 15:
            raise ValueError(f"Prepared data differ from recorded experiment: {prep_report}")
        labels = [str(label) for label in prepared["label_encoder"].classes_]
        actual_rows: list[dict[str, object]] = []
        comparison_rows: list[dict[str, object]] = []
        first_fold = None

        for index, (seed, fold) in enumerate(sorted(targets)[:args.fold_limit], start=1):
            fold_data = namespace["load_or_prepare_fold"](
                dataset_key="edgeiiot", X_raw=prepared["X_raw"], y=prepared["y"],
                groups=prepared["groups"], preparation_report=prep_report,
                output_dir=output / "edgeiiot", seed=seed, fold=fold,
            )
            if (seed, fold) == (0, 0):
                first_fold = fold_data
            checkpoint = fold_data["fold_dir"] / "models" / "DT.pkl"
            if checkpoint.exists():
                raise RuntimeError(f"Refusing to load an existing model: {checkpoint}")
            actual = namespace["train_or_load_classical_model"](
                dataset_key="edgeiiot", model_name="DecisionTree", seed=seed,
                fold=fold, fold_data=fold_data, preparation_report=prep_report,
            )
            target = targets[(seed, fold)]
            differences = {name: abs(float(actual[name]) - float(target[name])) for name in NUMERIC_METRICS}
            counts_match = all(int(actual[name]) == int(target[name]) for name in INTEGER_METRICS)
            passed = counts_match and max(differences.values()) <= 1e-12 and actual["warning_count"] == 0
            actual_rows.append({name: actual[name] for name in ("seed", "fold", *INTEGER_METRICS, *NUMERIC_METRICS, "warning_count")})
            comparison_rows.append({
                "seed": seed, "fold": fold, "counts_match": counts_match,
                "maximum_metric_difference": max(differences.values()), "passed": passed,
            })
            print(f"REPLAY {index}/{args.fold_limit} seed={seed} fold={fold}: {'PASS' if passed else 'FAIL'} max_diff={max(differences.values()):.3g}", flush=True)

        write_csv(output / "actual_metrics.csv", list(actual_rows[0]), actual_rows)
        write_csv(output / "comparison.csv", list(comparison_rows[0]), comparison_rows)
        report["training"] = {
            "folds_checked": len(comparison_rows),
            "folds_passed": sum(row["passed"] for row in comparison_rows),
            "maximum_metric_difference": max(row["maximum_metric_difference"] for row in comparison_rows),
        }
        if first_fold is None:
            raise RuntimeError("Seed 0 / fold 0 was not replayed")
        report["real_data_xai"] = check_one_real_explanation(namespace, first_fold, labels)
        report["status"] = "passed" if all(row["passed"] for row in comparison_rows) else "failed"
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        print(report["error"], file=sys.stderr, flush=True)
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        os.chdir(original_cwd)

    print(f"Status: {report['status']}; report: {output / 'report.json'}", flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
