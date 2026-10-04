"""Replay the Edge-IIoT DT, 5% noise RQ1 SHAP-LIME Table 6 cell."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedShuffleSplit

from edge_dt_real_replay import NOTEBOOK_SHA256, RAW_SHA256, ROOT, load_original_functions, sha256

sys.path.insert(0, str(ROOT))
from src.rq1_clustered_bootstrap import paired_clustered_ci  # noqa: E402


REFERENCE_HASH = "3d9d3053ce7b3558e307ab3c47954247f7e15c3312605db96a00e408cf756e33"
TARGET_SHAP = 0.99378571422059758
TARGET_LIME = 0.39495415993975258
TARGET_DIFFERENCE = 0.598831554280845
PILOT_SHAP = 0.9931057904567838
PILOT_LIME = 0.408814844343304
EXPECTED_UNDEFINED_LIME = 651
EXPECTED_BOOTSTRAP_DRAWS_SHA256 = "be55171aa8aeb8ad7c58040cfd1d48ff6362e4fcce58977f82c45426656fd62a"
TARGET_CI = {
    "shap_ci_lower": 0.99359695164948636,
    "shap_ci_upper": 0.99397463585068435,
    "lime_ci_lower": 0.37715230003687639,
    "lime_ci_upper": 0.41331797142538151,
    "difference_ci_lower": 0.58036539800199383,
    "difference_ci_upper": 0.61674399447530237,
}
ROWS = 500
REPEATS = 10
LIME_SAMPLES = 32000
NOISE = 0.05
LIME_SEED = 20260829
NOISE_SEED = 20260830
OUTPUT = ROOT / "revision_runs" / "edge_dt_rq1_replay_v1"


def array_hash(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def select_references(prepared: dict, test_indices: np.ndarray) -> np.ndarray:
    groups = np.asarray(prepared["groups"])
    labels = np.asarray(prepared["y"])
    candidates = pd.DataFrame({
        "absolute_index": test_indices,
        "class_index": labels[test_indices],
        "group_hash": [str(value) for value in groups[test_indices]],
    })
    candidates["group_priority"] = [
        hashlib.sha256(f"edgeiiot|42|{index}|{group}".encode("utf-8")).hexdigest()
        for index, group in zip(candidates["absolute_index"], candidates["group_hash"])
    ]
    candidates = candidates.sort_values("group_priority").drop_duplicates("group_hash").reset_index(drop=True)
    split = StratifiedShuffleSplit(n_splits=1, train_size=ROWS, random_state=42)
    selected_positions, _ = next(split.split(np.zeros(len(candidates)), candidates["class_index"]))
    selected = candidates.iloc[selected_positions].sort_values("group_priority")
    indices = selected["absolute_index"].to_numpy(dtype=np.int64)
    if len(indices) != ROWS or array_hash(indices.astype("<i8")) != REFERENCE_HASH:
        raise ValueError("Held-out reference selection does not match the frozen RQ1 protocol")
    return indices


def normalize_shap(values: np.ndarray, n_rows: int, n_features: int, n_classes: int) -> np.ndarray:
    values = np.asarray(values)
    if values.shape == (n_rows, n_features, n_classes):
        arranged = values
    elif values.shape == (n_classes, n_rows, n_features):
        arranged = np.transpose(values, (1, 2, 0))
    else:
        raise ValueError(f"Unexpected SHAP shape: {values.shape}")
    result = np.mean(np.abs(arranged), axis=2).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite SHAP importance")
    return result


def explain_lime(explainer, model, row: np.ndarray, n_classes: int, seed: int) -> np.ndarray:
    random_state = np.random.RandomState(seed)
    explainer.random_state = random_state
    explainer.base.random_state = random_state
    explainer.discretizer.random_state = random_state
    explanation = explainer.explain_instance(
        data_row=np.asarray(row, dtype=np.float64),
        predict_fn=model.predict_proba,
        labels=tuple(range(n_classes)),
        top_labels=None,
        num_features=len(row),
        num_samples=LIME_SAMPLES,
        distance_metric="euclidean",
    )
    signed = np.zeros((n_classes, len(row)), dtype=np.float64)
    for class_index in range(n_classes):
        pairs = explanation.local_exp[class_index]
        if len(pairs) != len(row) or len({int(index) for index, _ in pairs}) != len(row):
            raise ValueError("LIME did not return every feature exactly once")
        for index, weight in pairs:
            signed[class_index, int(index)] = float(weight)
    result = np.mean(np.abs(signed), axis=0).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite LIME importance")
    return result


def paired_spearman(first: np.ndarray, second: np.ndarray) -> float:
    if np.ptp(first) == 0 and np.ptp(second) == 0 and np.array_equal(first, second):
        return 1.0
    if np.ptp(first) == 0 or np.ptp(second) == 0:
        return float("nan")
    return float(spearmanr(first.astype(np.float64), second.astype(np.float64)).correlation)


def save_state(path: Path, payload: dict[str, np.ndarray]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "ML-EdgeIIoT-dataset.csv")
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.rows <= ROWS or not 1 <= args.repeats <= REPEATS:
        parser.error("--rows must be 1..500 and --repeats must be 1..10")
    raw = args.raw.resolve()
    if not raw.is_file() or sha256(raw) != RAW_SHA256:
        parser.error("Missing raw CSV or raw SHA-256 mismatch")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    full_request = args.rows == ROWS and args.repeats == REPEATS
    report_path = OUTPUT / ("report_table6_ci.json" if full_request else "report.json")
    started = time.perf_counter()
    report = {"status": "running", "schema_version": 2 if full_request else 1,
              "scope": "edgeiiot_DT_model_local_instance_spearman_noise_0.05",
              "requested_rows": args.rows, "requested_repeats": args.repeats,
              "raw_sha256": RAW_SHA256, "source_notebook_sha256": NOTEBOOK_SHA256,
              "python": sys.version.split()[0], "output": str(OUTPUT)}
    original_cwd = Path.cwd()
    os.chdir(ROOT)
    try:
        namespace = load_original_functions()
        prepared = namespace["prepare_edgeiiot"](raw)
        fold = namespace["load_or_prepare_fold"](
            dataset_key="edgeiiot", X_raw=prepared["X_raw"], y=prepared["y"],
            groups=prepared["groups"], preparation_report=prepared["report"],
            output_dir=OUTPUT / "training" / "edgeiiot", seed=0, fold=0,
        )
        metrics = namespace["train_or_load_classical_model"](
            dataset_key="edgeiiot", model_name="DecisionTree", seed=0, fold=0,
            fold_data=fold, preparation_report=prepared["report"],
        )
        if abs(metrics["f1_macro"] - 0.9059501628051265) > 1e-12:
            raise ValueError("Fresh DT model metrics differ from the recorded fold")
        bundle_path = fold["fold_dir"] / "preprocessing.pkl"
        model_path = fold["fold_dir"] / "models" / "DT.pkl"
        bundle = namespace["load_pickle"](bundle_path)
        model = namespace["load_pickle"](model_path)["model"]
        indices = select_references(prepared, np.asarray(bundle["test_idx"], dtype=np.int64))
        X_reference = bundle["variance_filter"].transform(
            bundle["preprocessor"].transform(prepared["X_raw"].iloc[indices])
        ).astype(np.float32)
        names = [str(value) for value in fold["selected_feature_names"]]
        if X_reference.shape != (ROWS, len(names)) or len(names) != 60:
            raise ValueError("Reference feature space differs")
        numeric_names = {str(column) for name, _, columns in bundle["preprocessor"].transformers_
                         if name == "numeric" for column in columns}
        categorical = [index for index, name in enumerate(names) if name not in numeric_names]
        continuous = [index for index in range(len(names)) if index not in set(categorical)]
        X_train = bundle["variance_filter"].transform(
            bundle["preprocessor"].transform(
                prepared["X_raw"].iloc[np.asarray(bundle["train_idx"], dtype=np.int64)]
            )
        ).astype(np.float32).astype(np.float64)
        standard_deviations = X_train.std(axis=0, ddof=0)
        directions = np.random.default_rng(NOISE_SEED).standard_normal(
            (REPEATS, ROWS, len(continuous))
        ).astype(np.float32)

        def noisy_row(repeat: int, position: int) -> np.ndarray:
            row = X_reference[position].copy()
            row[continuous] = (
                row[continuous].astype(np.float64)
                + directions[repeat, position].astype(np.float64)
                * standard_deviations[continuous] * NOISE
            ).astype(np.float32)
            return row

        n_classes = len(prepared["label_encoder"].classes_)
        import shap
        from lime.lime_tabular import LimeTabularExplainer

        shap_explainer = shap.TreeExplainer(model)
        clean_shap = normalize_shap(
            shap_explainer.shap_values(X_reference[:args.rows], check_additivity=False),
            args.rows, len(names), n_classes,
        )
        perturbed = np.stack([
            noisy_row(repeat, position)
            for repeat in range(args.repeats) for position in range(args.rows)
        ])
        noisy_shap = normalize_shap(
            shap_explainer.shap_values(perturbed, check_additivity=False),
            len(perturbed), len(names), n_classes,
        ).reshape(args.repeats, args.rows, len(names))

        state_path = OUTPUT / "lime_state_v2.npz"
        identity = {"raw_sha256": np.asarray(RAW_SHA256),
                    "notebook_sha256": np.asarray(NOTEBOOK_SHA256),
                    "reference_sha256": np.asarray(REFERENCE_HASH),
                    "model_sha256": np.asarray(sha256(model_path)),
                    "lime_training_sha256": np.asarray(array_hash(X_train))}
        if state_path.exists():
            with np.load(state_path, allow_pickle=False) as stored:
                if any(str(stored[name].item()) != str(value.item()) for name, value in identity.items()):
                    raise ValueError("Saved LIME state belongs to a different source/model")
                clean_lime = stored["clean_lime"].copy()
                noisy_lime = stored["noisy_lime"].copy()
                if clean_lime.shape != (ROWS, len(names)) or noisy_lime.shape != (REPEATS, ROWS, len(names)):
                    raise ValueError("Saved LIME state has unexpected dimensions")
        else:
            clean_lime = np.full((ROWS, len(names)), np.nan, dtype=np.float32)
            noisy_lime = np.full((REPEATS, ROWS, len(names)), np.nan, dtype=np.float32)
        explainer = LimeTabularExplainer(
            training_data=X_train, feature_names=names,
            class_names=[str(value) for value in prepared["label_encoder"].classes_],
            categorical_features=categorical,
            categorical_names={int(index): ["0", "1"] for index in categorical},
            mode="classification", discretize_continuous=True,
            feature_selection="none", sample_around_instance=False,
            random_state=LIME_SEED,
        )
        for position in range(args.rows):
            if not np.isfinite(clean_lime[position]).all():
                clean_lime[position] = explain_lime(
                    explainer, model, X_reference[position], n_classes, LIME_SEED + position
                )
                save_state(state_path, {**identity, "clean_lime": clean_lime, "noisy_lime": noisy_lime})
            for repeat in range(args.repeats):
                if not np.isfinite(noisy_lime[repeat, position]).all():
                    noisy_lime[repeat, position] = explain_lime(
                        explainer, model, noisy_row(repeat, position), n_classes, LIME_SEED + position
                    )
                    save_state(state_path, {**identity, "clean_lime": clean_lime, "noisy_lime": noisy_lime})
            if position < 3 or (position + 1) % 10 == 0 or position + 1 == args.rows:
                print(f"LIME {position + 1}/{args.rows}: {args.repeats} repeat(s) ready", flush=True)

        shap_scores = np.array([
            [paired_spearman(clean_shap[position], noisy_shap[repeat, position])
             for position in range(args.rows)] for repeat in range(args.repeats)
        ])
        lime_scores = np.array([
            [paired_spearman(clean_lime[position], noisy_lime[repeat, position])
             for position in range(args.rows)] for repeat in range(args.repeats)
        ])
        with np.errstate(invalid="ignore"):
            shap_cluster = np.nanmean(shap_scores, axis=0)
            lime_cluster = np.nanmean(lime_scores, axis=0)
        observed_shap = float(np.nanmean(shap_cluster))
        observed_lime = float(np.nanmean(lime_cluster))
        observed_difference = observed_shap - observed_lime
        full = args.rows == ROWS and args.repeats == REPEATS
        pilot = args.rows == 3 and args.repeats == 2
        ci = paired_clustered_ci(shap_scores, lime_scores) if full else None
        ci_difference = (
            max(abs(ci[key] - target) for key, target in TARGET_CI.items())
            if ci is not None else None
        )
        maximum_difference = (
            max(abs(observed_shap - TARGET_SHAP),
                abs(observed_lime - TARGET_LIME),
                abs(observed_difference - TARGET_DIFFERENCE), ci_difference) if full else
            max(abs(observed_shap - PILOT_SHAP), abs(observed_lime - PILOT_LIME)) if pilot else None
        )
        full_passed = (full and maximum_difference <= 1e-6
                       and int(np.isnan(lime_scores).sum()) == EXPECTED_UNDEFINED_LIME
                       and not np.isnan(shap_scores).any()
                       and ci["bootstrap_draws_sha256"] == EXPECTED_BOOTSTRAP_DRAWS_SHA256
                       and ci["lime_minimum_finite_repeats_per_cluster"] == 1
                       and ci["difference_ci_excludes_zero"])
        pilot_passed = pilot and maximum_difference <= 1e-6
        report.update({
            "status": "passed" if full_passed else "pilot_passed" if pilot_passed else
                      "mismatch" if full or pilot else "pilot_only",
            "reference_indices_sha256": array_hash(indices.astype("<i8")),
            "lime_training_sha256": array_hash(X_train),
            "model_sha256": sha256(model_path),
            "training_f1_macro": metrics["f1_macro"],
            "shap_mean": observed_shap, "lime_mean": observed_lime,
            "shap_minus_lime": observed_difference,
            "undefined_lime_pairs": int(np.isnan(lime_scores).sum()),
            "undefined_shap_pairs": int(np.isnan(shap_scores).sum()),
            "target_shap_mean": TARGET_SHAP, "target_lime_mean": TARGET_LIME,
            "target_shap_minus_lime": TARGET_DIFFERENCE,
            "expected_undefined_lime_pairs": EXPECTED_UNDEFINED_LIME,
            "maximum_target_difference": maximum_difference,
            "bootstrap_ci": ci,
            "maximum_ci_target_difference": ci_difference,
            "note": "Only a 500x10 run can validate the published Table 6 observed values and clustered CIs",
        })
        if not full:
            np.savez_compressed(OUTPUT / "pilot_arrays.npz", clean_shap=clean_shap,
                                noisy_shap=noisy_shap, clean_lime=clean_lime[:args.rows],
                                noisy_lime=noisy_lime[:args.repeats, :args.rows])
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        print(report["error"], file=sys.stderr, flush=True)
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        os.chdir(original_cwd)
    print(f"Status: {report['status']}; report: {report_path}", flush=True)
    return 0 if report["status"] in ("passed", "pilot_passed", "pilot_only") else 1


if __name__ == "__main__":
    raise SystemExit(main())
