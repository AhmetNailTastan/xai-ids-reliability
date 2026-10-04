from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RQ5_ROOT = (
    PROJECT_ROOT
    / "revision_runs"
    / "xai_full_v1"
    / "rq5_adversarial_v1"
)
PROTOCOL_ROOT = RQ5_ROOT / "protocol"
ANALYSIS_ROOT = RQ5_ROOT / "analysis_v1"
ANALYSIS_PROTOCOL_ROOT = ANALYSIS_ROOT / "protocol"
RESULTS_ROOT = ANALYSIS_ROOT / "clustered_bootstrap" / "results"

ANALYSIS_PROTOCOL_PATH = (
    ANALYSIS_PROTOCOL_ROOT / "rq5_analysis_protocol.json"
)
ANALYSIS_REGISTRY_PATH = (
    ANALYSIS_PROTOCOL_ROOT / "rq5_analysis_input_registry.csv"
)
DRAW_PATH = PROTOCOL_ROOT / "rq5_reference_cluster_draws.npz"

ATTACK_CI_PATH = RESULTS_ROOT / "attack_clustered_ci.csv"
INSTANCE_CI_PATH = RESULTS_ROOT / "instance_explanation_clustered_ci.csv"
METHOD_CONTRAST_PATH = RESULTS_ROOT / "method_contrast_clustered_ci.csv"
ATTACK_EPSILON_PATH = RESULTS_ROOT / "attack_epsilon_contrast_ci.csv"
INSTANCE_EPSILON_PATH = RESULTS_ROOT / "instance_epsilon_contrast_ci.csv"
GLOBAL_PATH = RESULTS_ROOT / "global_explanation_descriptive.csv"
ESTIMATES_PATH = RESULTS_ROOT / "bootstrap_estimates.npz"
MANIFEST_PATH = RESULTS_ROOT / "bootstrap_manifest.json"

EXPECTED_ANALYSIS_PROTOCOL_SHA256 = (
    "820a75be35fc4cb000bfafdef1ebe6ca4c3b538d09976b476df2a9c92d5e36bd"
)
EXPECTED_ANALYSIS_REGISTRY_SHA256 = (
    "ebe6c24ae483e51fe6a7b38a65618e615b208b6434f00f3d9761ced6c18c5ebc"
)
EXPECTED_DRAW_FILE_SHA256 = (
    "9608fe7135595e27d0b4545859bceb65a248625db86230356191bb086bd595ec"
)
EXPECTED_DRAW_ARRAY_SHA256 = (
    "1ad52958fea38096ecc5378908540a2a23e2acaf5861301923ad0c8d3886d419"
)

BOOTSTRAP_REPETITIONS = 10_000
REFERENCE_CLUSTERS = 200
STRATA = [
    "all_reference_instances",
    "successful_attacks",
    "originally_correct_instances",
]
METHODS = ["SHAP", "LIME"]
INSTANCE_METRICS = [
    "instance_spearman",
    "instance_jaccard_at_5",
    "instance_jaccard_at_10",
]
ATTACK_METRICS = [
    "prediction_flip_rate",
    "clean_predicted_probability_drop_mean",
    "true_label_accuracy_drop",
    "f1_macro_drop",
    "f1_weighted_drop",
]
GLOBAL_METRICS = [
    "global_spearman",
    "global_jaccard_at_5",
    "global_jaccard_at_10",
]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(values: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("utf-8"))
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def canonical_json_sha256(payload: dict) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def relative_path(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def save_or_verify_bytes(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == payload, f"Existing artifact differs: {path}"
        return "loaded"
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return "saved"


def save_or_verify_frame(path: Path, frame: pd.DataFrame) -> str:
    payload = frame.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.17g",
    ).encode("utf-8")
    return save_or_verify_bytes(path, payload)


def save_or_verify_json(path: Path, payload: dict) -> str:
    encoded = (
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True)
        + "\n"
    ).encode("utf-8")
    return save_or_verify_bytes(path, encoded)


def save_or_verify_npz(path: Path, arrays: dict[str, np.ndarray]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            assert set(saved.files) == set(arrays)
            for name, expected in arrays.items():
                actual = saved[name]
                assert actual.shape == expected.shape, name
                assert actual.dtype == expected.dtype, name
                if np.issubdtype(actual.dtype, np.inexact):
                    equal = np.array_equal(actual, expected, equal_nan=True)
                else:
                    equal = np.array_equal(actual, expected)
                assert equal, name
        return "loaded"
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return "saved"


def summarize(estimates: np.ndarray, observed: float) -> dict:
    estimates = np.asarray(estimates, dtype=np.float64)
    finite = estimates[np.isfinite(estimates)]
    assert finite.size > 0
    return {
        "observed": float(observed),
        "bootstrap_mean": float(np.mean(finite, dtype=np.float64)),
        "bootstrap_standard_error": float(
            np.std(finite, ddof=1, dtype=np.float64)
        ),
        "ci_lower": float(np.quantile(finite, 0.025, method="linear")),
        "ci_upper": float(np.quantile(finite, 0.975, method="linear")),
        "finite_bootstrap_estimates": int(finite.size),
        "undefined_bootstrap_estimates": int(
            BOOTSTRAP_REPETITIONS - finite.size
        ),
    }


def zero_direction(ci_lower: float, ci_upper: float) -> str:
    if ci_lower > 0.0:
        return "positive"
    if ci_upper < 0.0:
        return "negative"
    return "inconclusive"


def method_direction(ci_lower: float, ci_upper: float) -> str:
    direction = zero_direction(ci_lower, ci_upper)
    if direction == "positive":
        return "SHAP_more_robust"
    if direction == "negative":
        return "LIME_more_robust"
    return direction


def attack_direction(ci_lower: float, ci_upper: float) -> str:
    direction = zero_direction(ci_lower, ci_upper)
    if direction == "positive":
        return "attack_degradation"
    if direction == "negative":
        return "attack_improvement"
    return direction


def epsilon_attack_direction(ci_lower: float, ci_upper: float) -> str:
    direction = zero_direction(ci_lower, ci_upper)
    if direction == "positive":
        return "larger_effect_at_epsilon_0.10"
    if direction == "negative":
        return "smaller_effect_at_epsilon_0.10"
    return direction


def epsilon_stability_direction(ci_lower: float, ci_upper: float) -> str:
    direction = zero_direction(ci_lower, ci_upper)
    if direction == "positive":
        return "higher_stability_at_epsilon_0.10"
    if direction == "negative":
        return "lower_stability_at_epsilon_0.10"
    return direction


def conditional_means(
    values: np.ndarray,
    stratum_mask: np.ndarray,
    draw_counts_float: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    assert values.shape[0] == REFERENCE_CLUSTERS
    mask = np.asarray(stratum_mask, dtype=bool)[:, None]
    valid = np.isfinite(values) & mask
    numerator = draw_counts_float @ np.where(valid, values, 0.0)
    denominator = draw_counts_float @ valid.astype(np.float64)
    estimates = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > 0.0,
    )
    observed_denominator = valid.sum(axis=0, dtype=np.int64)
    observed = np.divide(
        np.where(valid, values, 0.0).sum(axis=0, dtype=np.float64),
        observed_denominator,
        out=np.full(values.shape[1], np.nan, dtype=np.float64),
        where=observed_denominator > 0,
    )
    return estimates, observed, observed_denominator


def f_scores_from_confusion(confusion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    confusion = np.asarray(confusion, dtype=np.float64)
    true_positive = np.diagonal(confusion, axis1=-2, axis2=-1)
    true_support = confusion.sum(axis=-1)
    predicted_support = confusion.sum(axis=-2)
    denominator = true_support + predicted_support
    class_f1 = np.divide(
        2.0 * true_positive,
        denominator,
        out=np.zeros_like(true_positive),
        where=denominator > 0.0,
    )
    macro = class_f1.mean(axis=-1)
    total = true_support.sum(axis=-1)
    weighted = np.divide(
        (class_f1 * true_support).sum(axis=-1),
        total,
        out=np.full_like(total, np.nan),
        where=total > 0.0,
    )
    macro = np.where(total > 0.0, macro, np.nan)
    return macro, weighted


def bootstrap_f_scores(
    labels: np.ndarray,
    predictions: np.ndarray,
    stratum_mask: np.ndarray,
    draw_counts: np.ndarray,
    class_count: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    mask = np.asarray(stratum_mask, dtype=bool)
    pair_codes = labels * class_count + predictions
    confusion = np.zeros(
        (BOOTSTRAP_REPETITIONS, class_count, class_count),
        dtype=np.uint16,
    )
    observed_confusion = np.zeros((class_count, class_count), dtype=np.int64)
    for pair_code in np.unique(pair_codes[mask]):
        positions = np.flatnonzero(mask & (pair_codes == pair_code))
        true_class = int(pair_code // class_count)
        predicted_class = int(pair_code % class_count)
        confusion[:, true_class, predicted_class] = draw_counts[
            :, positions
        ].sum(axis=1, dtype=np.uint16)
        observed_confusion[true_class, predicted_class] = int(positions.size)
    macro, weighted = f_scores_from_confusion(confusion)
    observed_macro, observed_weighted = f_scores_from_confusion(
        observed_confusion
    )
    return (
        np.asarray(macro, dtype=np.float64),
        np.asarray(weighted, dtype=np.float64),
        float(observed_macro),
        float(observed_weighted),
    )


def extended_spearman(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first_constant = bool(np.ptp(first) == 0.0)
    second_constant = bool(np.ptp(second) == 0.0)
    if first_constant and second_constant and np.array_equal(first, second):
        return 1.0
    if first_constant or second_constant:
        return np.nan
    value = float(spearmanr(first, second).correlation)
    return value if np.isfinite(value) else np.nan


def top_k(values: np.ndarray, k: int) -> set[int]:
    values = np.asarray(values, dtype=np.float64)
    indices = np.arange(values.size)
    return set(np.lexsort((indices, -np.abs(values)))[:k].tolist())


def jaccard(first: np.ndarray, second: np.ndarray, k: int) -> float:
    first_set = top_k(first, k)
    second_set = top_k(second, k)
    return len(first_set & second_set) / len(first_set | second_set)


run_start = time.perf_counter()
required_paths = [ANALYSIS_PROTOCOL_PATH, ANALYSIS_REGISTRY_PATH, DRAW_PATH]
missing_paths = [str(path) for path in required_paths if not path.exists()]
print("Eksik bootstrap kaynagi:", missing_paths)
assert not missing_paths

analysis_protocol = load_json(ANALYSIS_PROTOCOL_PATH)
assert (
    analysis_protocol["analysis_protocol_sha256"]
    == EXPECTED_ANALYSIS_PROTOCOL_SHA256
)
assert file_sha256(ANALYSIS_REGISTRY_PATH) == EXPECTED_ANALYSIS_REGISTRY_SHA256
assert file_sha256(DRAW_PATH) == EXPECTED_DRAW_FILE_SHA256

registry = pd.read_csv(ANALYSIS_REGISTRY_PATH).sort_values(
    ["dataset", "model", "epsilon"], ignore_index=True
)
assert len(registry) == 54

with np.load(DRAW_PATH, allow_pickle=False) as saved_draws:
    draw_indices = np.asarray(saved_draws["draw_indices"], dtype=np.int16)
assert draw_indices.shape == (BOOTSTRAP_REPETITIONS, REFERENCE_CLUSTERS)
assert array_sha256(draw_indices) == EXPECTED_DRAW_ARRAY_SHA256

draw_counts = np.zeros(
    (BOOTSTRAP_REPETITIONS, REFERENCE_CLUSTERS), dtype=np.uint16
)
draw_rows = np.repeat(
    np.arange(BOOTSTRAP_REPETITIONS, dtype=np.intp), REFERENCE_CLUSTERS
)
np.add.at(
    draw_counts,
    (draw_rows, draw_indices.reshape(-1).astype(np.intp)),
    1,
)
assert np.all(draw_counts.sum(axis=1) == REFERENCE_CLUSTERS)
draw_counts_float = draw_counts.astype(np.float64)

source_hash_mismatches = {}
for row in registry.itertuples(index=False):
    path = project_path(row.checkpoint_path)
    actual = file_sha256(path)
    if actual != str(row.checkpoint_sha256):
        source_hash_mismatches[
            f"{row.dataset}:{row.model}:{float(row.epsilon):.2f}"
        ] = {"expected": str(row.checkpoint_sha256), "actual": actual}
print("Kaynak hash uyusmazligi:", source_hash_mismatches)
assert not source_hash_mismatches

attack_records = []
instance_records = []
method_records = []
global_records = []
attack_estimate_rows = []
instance_estimate_rows = []
method_estimate_rows = []
attack_estimate_ids = []
instance_estimate_ids = []
method_estimate_ids = []
attack_estimate_map = {}
instance_estimate_map = {}
reference_identity_by_dataset = {}

for checkpoint_index, row in enumerate(registry.itertuples(index=False), start=1):
    dataset = str(row.dataset)
    model = str(row.model)
    family = str(row.family)
    epsilon = float(row.epsilon)
    class_count = int(row.classes)
    print(
        f"Hesaplaniyor: {checkpoint_index}/54 "
        f"{dataset} {model} epsilon={epsilon:.2f}"
    )
    with np.load(project_path(row.checkpoint_path), allow_pickle=False) as saved:
        state = {name: saved[name] for name in saved.files}

    assert np.all(np.asarray(state["completed"], dtype=np.uint8) == 1)
    reference_identity = (
        np.asarray(state["reference_positions"], dtype=np.int64),
        np.asarray(state["reference_indices"], dtype=np.int64),
        np.asarray(state["reference_classes"], dtype=np.int64),
    )
    assert all(values.shape == (REFERENCE_CLUSTERS,) for values in reference_identity)
    assert len(np.unique(reference_identity[0])) == REFERENCE_CLUSTERS
    if dataset not in reference_identity_by_dataset:
        reference_identity_by_dataset[dataset] = reference_identity
    else:
        assert all(
            np.array_equal(actual, expected)
            for actual, expected in zip(
                reference_identity,
                reference_identity_by_dataset[dataset],
            )
        ), f"Reference order differs for {dataset} {model} epsilon={epsilon}"
    reference_classes = np.asarray(state["reference_classes"], dtype=np.int64)
    clean_predictions = np.asarray(state["clean_predictions"], dtype=np.int64)
    adversarial_predictions = np.asarray(
        state["adversarial_predictions"], dtype=np.int64
    )
    prediction_changed = np.asarray(state["prediction_changed"], dtype=bool)
    clean_correct = np.asarray(state["clean_correct"], dtype=np.float64)
    adversarial_correct = np.asarray(
        state["adversarial_correct"], dtype=np.float64
    )
    target_probability_drop = np.asarray(
        state["target_probability_drop"], dtype=np.float64
    )

    metric_values = np.column_stack(
        [
            prediction_changed.astype(np.float64),
            target_probability_drop,
            clean_correct,
            adversarial_correct,
            np.asarray(state["shap_spearman"], dtype=np.float64),
            np.asarray(state["shap_jaccard_5"], dtype=np.float64),
            np.asarray(state["shap_jaccard_10"], dtype=np.float64),
            np.asarray(state["lime_spearman"], dtype=np.float64),
            np.asarray(state["lime_jaccard_5"], dtype=np.float64),
            np.asarray(state["lime_jaccard_10"], dtype=np.float64),
        ]
    )
    pair_values = np.column_stack(
        [
            metric_values[:, 4] - metric_values[:, 7],
            metric_values[:, 5] - metric_values[:, 8],
            metric_values[:, 6] - metric_values[:, 9],
        ]
    )
    stratum_masks = {
        "all_reference_instances": np.ones(REFERENCE_CLUSTERS, dtype=bool),
        "successful_attacks": prediction_changed,
        "originally_correct_instances": np.asarray(
            state["clean_correct"], dtype=bool
        ),
    }

    for stratum_name, stratum_mask in stratum_masks.items():
        stratum_rows = int(stratum_mask.sum())
        assert stratum_rows > 0
        mean_estimates, observed_means, finite_rows = conditional_means(
            metric_values, stratum_mask, draw_counts_float
        )
        pair_estimates, observed_pairs, paired_rows = conditional_means(
            pair_values, stratum_mask, draw_counts_float
        )

        (
            clean_macro_estimates,
            clean_weighted_estimates,
            clean_macro_observed,
            clean_weighted_observed,
        ) = bootstrap_f_scores(
            reference_classes,
            clean_predictions,
            stratum_mask,
            draw_counts,
            class_count,
        )
        (
            adversarial_macro_estimates,
            adversarial_weighted_estimates,
            adversarial_macro_observed,
            adversarial_weighted_observed,
        ) = bootstrap_f_scores(
            reference_classes,
            adversarial_predictions,
            stratum_mask,
            draw_counts,
            class_count,
        )

        attack_payloads = [
            (
                "prediction_flip_rate",
                mean_estimates[:, 0],
                observed_means[0],
                np.nan,
                np.nan,
                int(finite_rows[0]),
            ),
            (
                "clean_predicted_probability_drop_mean",
                mean_estimates[:, 1],
                observed_means[1],
                np.nan,
                np.nan,
                int(finite_rows[1]),
            ),
            (
                "true_label_accuracy_drop",
                mean_estimates[:, 2] - mean_estimates[:, 3],
                observed_means[2] - observed_means[3],
                observed_means[2],
                observed_means[3],
                int(min(finite_rows[2], finite_rows[3])),
            ),
            (
                "f1_macro_drop",
                clean_macro_estimates - adversarial_macro_estimates,
                clean_macro_observed - adversarial_macro_observed,
                clean_macro_observed,
                adversarial_macro_observed,
                stratum_rows,
            ),
            (
                "f1_weighted_drop",
                clean_weighted_estimates - adversarial_weighted_estimates,
                clean_weighted_observed - adversarial_weighted_observed,
                clean_weighted_observed,
                adversarial_weighted_observed,
                stratum_rows,
            ),
        ]
        for metric_name, estimates, observed, clean_value, adversarial_value, rows in attack_payloads:
            analysis_id = (
                f"attack|{dataset}|{model}|{epsilon:.2f}|"
                f"{stratum_name}|{metric_name}"
            )
            summary = summarize(estimates, float(observed))
            record = {
                "analysis_id": analysis_id,
                "dataset": dataset,
                "model": model,
                "family": family,
                "epsilon": epsilon,
                "stratum": stratum_name,
                "stratum_rows": stratum_rows,
                "finite_input_rows": int(rows),
                "metric": metric_name,
                "clean_observed": float(clean_value),
                "adversarial_observed": float(adversarial_value),
                **summary,
            }
            record["ci_excludes_zero"] = bool(
                record["ci_lower"] > 0.0 or record["ci_upper"] < 0.0
            )
            record["direction"] = attack_direction(
                record["ci_lower"], record["ci_upper"]
            )
            attack_records.append(record)
            attack_estimate_map[
                (dataset, model, epsilon, stratum_name, metric_name)
            ] = (np.asarray(estimates, dtype=np.float64), float(observed))
            attack_estimate_ids.append(analysis_id)
            attack_estimate_rows.append(np.asarray(estimates, dtype=np.float64))

        method_columns = {"SHAP": (4, 5, 6), "LIME": (7, 8, 9)}
        for method_name, columns in method_columns.items():
            for metric_name, column in zip(INSTANCE_METRICS, columns):
                estimates = mean_estimates[:, column]
                observed = float(observed_means[column])
                analysis_id = (
                    f"instance|{dataset}|{model}|{epsilon:.2f}|"
                    f"{stratum_name}|{method_name}|{metric_name}"
                )
                summary = summarize(estimates, observed)
                instance_records.append(
                    {
                        "analysis_id": analysis_id,
                        "dataset": dataset,
                        "model": model,
                        "family": family,
                        "epsilon": epsilon,
                        "stratum": stratum_name,
                        "stratum_rows": stratum_rows,
                        "finite_input_rows": int(finite_rows[column]),
                        "undefined_input_rows": int(
                            stratum_rows - finite_rows[column]
                        ),
                        "method": method_name,
                        "metric": metric_name,
                        **summary,
                    }
                )
                instance_estimate_map[
                    (
                        dataset,
                        model,
                        epsilon,
                        stratum_name,
                        method_name,
                        metric_name,
                    )
                ] = (np.asarray(estimates, dtype=np.float64), observed)
                instance_estimate_ids.append(analysis_id)
                instance_estimate_rows.append(
                    np.asarray(estimates, dtype=np.float64)
                )

        for metric_position, metric_name in enumerate(INSTANCE_METRICS):
            estimates = pair_estimates[:, metric_position]
            observed = float(observed_pairs[metric_position])
            analysis_id = (
                f"method|{dataset}|{model}|{epsilon:.2f}|"
                f"{stratum_name}|{metric_name}"
            )
            summary = summarize(estimates, observed)
            direction = method_direction(summary["ci_lower"], summary["ci_upper"])
            method_records.append(
                {
                    "analysis_id": analysis_id,
                    "dataset": dataset,
                    "model": model,
                    "family": family,
                    "epsilon": epsilon,
                    "stratum": stratum_name,
                    "stratum_rows": stratum_rows,
                    "paired_finite_input_rows": int(paired_rows[metric_position]),
                    "paired_undefined_input_rows": int(
                        stratum_rows - paired_rows[metric_position]
                    ),
                    "metric": metric_name,
                    "contrast": "SHAP_minus_LIME",
                    **summary,
                    "ci_excludes_zero": bool(direction != "inconclusive"),
                    "direction": direction,
                }
            )
            method_estimate_ids.append(analysis_id)
            method_estimate_rows.append(np.asarray(estimates, dtype=np.float64))

        for method_name, method_key in [("SHAP", "shap"), ("LIME", "lime")]:
            clean_importance = np.asarray(
                state[f"clean_{method_key}_importance"], dtype=np.float64
            )[stratum_mask]
            adversarial_importance = np.asarray(
                state[f"adversarial_{method_key}_importance"], dtype=np.float64
            )[stratum_mask]
            clean_global = clean_importance.mean(axis=0, dtype=np.float64)
            adversarial_global = adversarial_importance.mean(
                axis=0, dtype=np.float64
            )
            global_values = [
                extended_spearman(clean_global, adversarial_global),
                jaccard(clean_global, adversarial_global, 5),
                jaccard(clean_global, adversarial_global, 10),
            ]
            for metric_name, value in zip(GLOBAL_METRICS, global_values):
                global_records.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "family": family,
                        "epsilon": epsilon,
                        "stratum": stratum_name,
                        "stratum_rows": stratum_rows,
                        "method": method_name,
                        "metric": metric_name,
                        "observed": float(value),
                        "finite": bool(np.isfinite(value)),
                    }
                )

attack_frame = pd.DataFrame(attack_records).sort_values(
    ["dataset", "model", "epsilon", "stratum", "metric"], ignore_index=True
)
instance_frame = pd.DataFrame(instance_records).sort_values(
    ["dataset", "model", "epsilon", "stratum", "method", "metric"],
    ignore_index=True,
)
method_frame = pd.DataFrame(method_records).sort_values(
    ["dataset", "model", "epsilon", "stratum", "metric"], ignore_index=True
)
global_frame = pd.DataFrame(global_records).sort_values(
    ["dataset", "model", "epsilon", "stratum", "method", "metric"],
    ignore_index=True,
)

attack_epsilon_records = []
attack_epsilon_estimates = []
attack_epsilon_ids = []
instance_epsilon_records = []
instance_epsilon_estimates = []
instance_epsilon_ids = []

for group in registry[["dataset", "model", "family"]].drop_duplicates().itertuples(index=False):
    dataset = str(group.dataset)
    model = str(group.model)
    family = str(group.family)
    for stratum_name in STRATA:
        for metric_name in ATTACK_METRICS:
            high_estimates, high_observed = attack_estimate_map[
                (dataset, model, 0.10, stratum_name, metric_name)
            ]
            low_estimates, low_observed = attack_estimate_map[
                (dataset, model, 0.01, stratum_name, metric_name)
            ]
            estimates = high_estimates - low_estimates
            observed = high_observed - low_observed
            analysis_id = (
                f"attack_epsilon|{dataset}|{model}|{stratum_name}|{metric_name}"
            )
            summary = summarize(estimates, observed)
            direction = epsilon_attack_direction(
                summary["ci_lower"], summary["ci_upper"]
            )
            attack_epsilon_records.append(
                {
                    "analysis_id": analysis_id,
                    "dataset": dataset,
                    "model": model,
                    "family": family,
                    "stratum": stratum_name,
                    "metric": metric_name,
                    "contrast": "epsilon_0.10_minus_epsilon_0.01",
                    **summary,
                    "ci_excludes_zero": bool(direction != "inconclusive"),
                    "direction": direction,
                }
            )
            attack_epsilon_ids.append(analysis_id)
            attack_epsilon_estimates.append(estimates)

        for method_name in METHODS:
            for metric_name in INSTANCE_METRICS:
                high_estimates, high_observed = instance_estimate_map[
                    (
                        dataset,
                        model,
                        0.10,
                        stratum_name,
                        method_name,
                        metric_name,
                    )
                ]
                low_estimates, low_observed = instance_estimate_map[
                    (
                        dataset,
                        model,
                        0.01,
                        stratum_name,
                        method_name,
                        metric_name,
                    )
                ]
                estimates = high_estimates - low_estimates
                observed = high_observed - low_observed
                analysis_id = (
                    f"instance_epsilon|{dataset}|{model}|{stratum_name}|"
                    f"{method_name}|{metric_name}"
                )
                summary = summarize(estimates, observed)
                direction = epsilon_stability_direction(
                    summary["ci_lower"], summary["ci_upper"]
                )
                instance_epsilon_records.append(
                    {
                        "analysis_id": analysis_id,
                        "dataset": dataset,
                        "model": model,
                        "family": family,
                        "stratum": stratum_name,
                        "method": method_name,
                        "metric": metric_name,
                        "contrast": "epsilon_0.10_minus_epsilon_0.01",
                        **summary,
                        "ci_excludes_zero": bool(direction != "inconclusive"),
                        "direction": direction,
                    }
                )
                instance_epsilon_ids.append(analysis_id)
                instance_epsilon_estimates.append(estimates)

attack_epsilon_frame = pd.DataFrame(attack_epsilon_records).sort_values(
    ["dataset", "model", "stratum", "metric"], ignore_index=True
)
instance_epsilon_frame = pd.DataFrame(instance_epsilon_records).sort_values(
    ["dataset", "model", "stratum", "method", "metric"], ignore_index=True
)

assert len(attack_frame) == 810
assert len(instance_frame) == 972
assert len(method_frame) == 486
assert len(attack_epsilon_frame) == 270
assert len(instance_epsilon_frame) == 324
assert len(global_frame) == 972

estimate_arrays = {
    "attack_analysis_ids": np.asarray(attack_estimate_ids, dtype="U180"),
    "attack_bootstrap_estimates": np.stack(attack_estimate_rows).astype(
        np.float64
    ),
    "instance_analysis_ids": np.asarray(instance_estimate_ids, dtype="U180"),
    "instance_bootstrap_estimates": np.stack(instance_estimate_rows).astype(
        np.float64
    ),
    "method_contrast_analysis_ids": np.asarray(
        method_estimate_ids, dtype="U180"
    ),
    "method_contrast_bootstrap_estimates": np.stack(
        method_estimate_rows
    ).astype(np.float64),
    "attack_epsilon_analysis_ids": np.asarray(
        attack_epsilon_ids, dtype="U180"
    ),
    "attack_epsilon_bootstrap_estimates": np.stack(
        attack_epsilon_estimates
    ).astype(np.float64),
    "instance_epsilon_analysis_ids": np.asarray(
        instance_epsilon_ids, dtype="U180"
    ),
    "instance_epsilon_bootstrap_estimates": np.stack(
        instance_epsilon_estimates
    ).astype(np.float64),
    "bootstrap_draws_sha256": np.asarray(EXPECTED_DRAW_ARRAY_SHA256),
    "analysis_protocol_sha256": np.asarray(
        EXPECTED_ANALYSIS_PROTOCOL_SHA256
    ),
}

RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
statuses = {
    "attack": save_or_verify_frame(ATTACK_CI_PATH, attack_frame),
    "instance": save_or_verify_frame(INSTANCE_CI_PATH, instance_frame),
    "method": save_or_verify_frame(METHOD_CONTRAST_PATH, method_frame),
    "attack_epsilon": save_or_verify_frame(
        ATTACK_EPSILON_PATH, attack_epsilon_frame
    ),
    "instance_epsilon": save_or_verify_frame(
        INSTANCE_EPSILON_PATH, instance_epsilon_frame
    ),
    "global": save_or_verify_frame(GLOBAL_PATH, global_frame),
    "estimates": save_or_verify_npz(ESTIMATES_PATH, estimate_arrays),
}

total_estimates = int(
    sum(
        array.size
        for name, array in estimate_arrays.items()
        if name.endswith("_bootstrap_estimates")
    )
)
undefined_estimates = int(
    sum(
        np.isnan(array).sum()
        for name, array in estimate_arrays.items()
        if name.endswith("_bootstrap_estimates")
    )
)
method_directions = dict(Counter(method_frame["direction"]))
primary_method_directions = dict(
    Counter(
        method_frame.loc[
            (method_frame["epsilon"] == 0.10)
            & (method_frame["stratum"] == "all_reference_instances"),
            "direction",
        ]
    )
)

manifest_core = {
    "analysis": "rq5_adversarial_xai_clustered_bootstrap_results",
    "schema_version": 1,
    "status": "complete",
    "analysis_protocol_sha256": EXPECTED_ANALYSIS_PROTOCOL_SHA256,
    "analysis_registry_sha256": EXPECTED_ANALYSIS_REGISTRY_SHA256,
    "bootstrap_draw_file_sha256": EXPECTED_DRAW_FILE_SHA256,
    "bootstrap_draw_array_sha256": EXPECTED_DRAW_ARRAY_SHA256,
    "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
    "reference_clusters": REFERENCE_CLUSTERS,
    "checkpoint_count": 54,
    "strata": STRATA,
    "primary_epsilon": 0.10,
    "attack_ci_rows": len(attack_frame),
    "instance_ci_rows": len(instance_frame),
    "method_contrast_rows": len(method_frame),
    "attack_epsilon_contrast_rows": len(attack_epsilon_frame),
    "instance_epsilon_contrast_rows": len(instance_epsilon_frame),
    "global_descriptive_rows": len(global_frame),
    "bootstrap_estimates": total_estimates,
    "undefined_bootstrap_estimates": undefined_estimates,
    "method_direction_counts": method_directions,
    "primary_method_direction_counts": primary_method_directions,
    "artifacts": {
        "attack_ci": {
            "path": relative_path(ATTACK_CI_PATH),
            "sha256": file_sha256(ATTACK_CI_PATH),
        },
        "instance_ci": {
            "path": relative_path(INSTANCE_CI_PATH),
            "sha256": file_sha256(INSTANCE_CI_PATH),
        },
        "method_contrast": {
            "path": relative_path(METHOD_CONTRAST_PATH),
            "sha256": file_sha256(METHOD_CONTRAST_PATH),
        },
        "attack_epsilon_contrast": {
            "path": relative_path(ATTACK_EPSILON_PATH),
            "sha256": file_sha256(ATTACK_EPSILON_PATH),
        },
        "instance_epsilon_contrast": {
            "path": relative_path(INSTANCE_EPSILON_PATH),
            "sha256": file_sha256(INSTANCE_EPSILON_PATH),
        },
        "global_descriptive": {
            "path": relative_path(GLOBAL_PATH),
            "sha256": file_sha256(GLOBAL_PATH),
        },
        "bootstrap_estimates": {
            "path": relative_path(ESTIMATES_PATH),
            "sha256": file_sha256(ESTIMATES_PATH),
            "array_sha256": {
                name: array_sha256(array)
                for name, array in estimate_arrays.items()
            },
        },
    },
}
manifest_core["manifest_sha256"] = canonical_json_sha256(manifest_core)
manifest_status = save_or_verify_json(MANIFEST_PATH, manifest_core)

temporary_files = list(RESULTS_ROOT.rglob("*.tmp"))
elapsed_seconds = time.perf_counter() - run_start

print("\nRQ5 ADVERSARIAL XAI CLUSTERED BOOTSTRAP SONUCU")
print("Checkpoint:", 54)
print("Strata:", len(STRATA))
print("Bootstrap tekrar:", BOOTSTRAP_REPETITIONS)
print("Saldiri CI satiri:", len(attack_frame))
print("Instance aciklama CI satiri:", len(instance_frame))
print("SHAP-LIME paired kontrast satiri:", len(method_frame))
print("Saldiri epsilon kontrasti:", len(attack_epsilon_frame))
print("Instance epsilon kontrasti:", len(instance_epsilon_frame))
print("Global betimsel satir:", len(global_frame))
print("Bootstrap estimate:", total_estimates)
print("Tanimsiz bootstrap estimate:", undefined_estimates)
print("SHAP-LIME yon dagilimi:", method_directions)
print("Ana epsilon/strata yon dagilimi:", primary_method_directions)
print("Hesaplama suresi (saniye):", round(elapsed_seconds, 3))
for name, status in statuses.items():
    print(f"{name} durumu:", status)
print("Manifest durumu:", manifest_status)
print("Attack CSV SHA256:", file_sha256(ATTACK_CI_PATH))
print("Instance CSV SHA256:", file_sha256(INSTANCE_CI_PATH))
print("Method CSV SHA256:", file_sha256(METHOD_CONTRAST_PATH))
print("Attack epsilon SHA256:", file_sha256(ATTACK_EPSILON_PATH))
print("Instance epsilon SHA256:", file_sha256(INSTANCE_EPSILON_PATH))
print("Global SHA256:", file_sha256(GLOBAL_PATH))
print("Bootstrap NPZ SHA256:", file_sha256(ESTIMATES_PATH))
print("Manifest SHA256:", file_sha256(MANIFEST_PATH))
print("Gecici dosya:", len(temporary_files))

primary_view = method_frame.loc[
    (method_frame["epsilon"] == 0.10)
    & (method_frame["stratum"] == "all_reference_instances")
    & (method_frame["metric"] == "instance_spearman"),
    [
        "dataset",
        "model",
        "observed",
        "ci_lower",
        "ci_upper",
        "direction",
        "paired_finite_input_rows",
    ],
].reset_index(drop=True)
print("\nANA EPSILON=0.10 INSTANCE SPEARMAN SHAP-LIME FARKI")
print(primary_view.to_string(index=False))
print(
    "\nRQ5 saldiri etkisi, adversarial aciklama dayanikliligi ve "
    "SHAP-LIME farklari ortak deterministik cluster cekilisleriyle "
    "basariyla hesaplandi."
)
