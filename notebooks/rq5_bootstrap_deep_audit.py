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
BOOTSTRAP_ROOT = ANALYSIS_ROOT / "clustered_bootstrap"
RESULTS_ROOT = BOOTSTRAP_ROOT / "results"
AUDIT_ROOT = BOOTSTRAP_ROOT / "audit"

ANALYSIS_PROTOCOL_PATH = ANALYSIS_PROTOCOL_ROOT / "rq5_analysis_protocol.json"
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

AUDIT_CSV_PATH = AUDIT_ROOT / "rq5_bootstrap_deep_audit.csv"
AUDIT_SUMMARY_PATH = AUDIT_ROOT / "rq5_bootstrap_deep_audit_summary.json"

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
EXPECTED_ARTIFACT_HASHES = {
    "attack_ci": "359da1e20cb2dcf0fdf19496f1e5c85948574173248912f3333e547701efa80f",
    "instance_ci": "86b3eab39c8d1448e69f56820829e5e0feb8c4d66e49d986bf213219bcf6d6bb",
    "method_contrast": "1c510759b004ac250a1117f7b1c47e1008c5a01f2935e493da93d143313b1aff",
    "attack_epsilon": "8a18c2b34df579f7607951f22f56ee9dadf27251b0742b0ccf9b425a1e847527",
    "instance_epsilon": "2df9149c53257e5dfe8938adf83167f2bb2da13874b1a108473c66c7ed6200f1",
    "global": "408c2e09d3be5a8e3148784801640cf87c2c892afdacf0672fd12d92dd18b500",
    "estimates": "8f1b38d51dc3a7a479007ffa5a58c5f7cbd70023a310f56c8eebb630df8587a7",
    "manifest": "142010887eeaf25fafa8c6ce30bb7c551a8f4306635f7a66732239c3004488fe",
}
ARTIFACT_PATHS = {
    "attack_ci": ATTACK_CI_PATH,
    "instance_ci": INSTANCE_CI_PATH,
    "method_contrast": METHOD_CONTRAST_PATH,
    "attack_epsilon": ATTACK_EPSILON_PATH,
    "instance_epsilon": INSTANCE_EPSILON_PATH,
    "global": GLOBAL_PATH,
    "estimates": ESTIMATES_PATH,
    "manifest": MANIFEST_PATH,
}

BOOTSTRAP_REPETITIONS = 10_000
REFERENCE_CLUSTERS = 200
STRICT_TOLERANCE = 1.0e-12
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


def maximum_difference(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first)
    second = np.asarray(second)
    assert first.shape == second.shape
    assert np.array_equal(np.isnan(first), np.isnan(second))
    finite = np.isfinite(first) & np.isfinite(second)
    if not finite.any():
        return 0.0
    return float(np.max(np.abs(first[finite] - second[finite])))


def scalar_difference(first: float, second: float) -> float:
    first = float(first)
    second = float(second)
    if np.isnan(first) or np.isnan(second):
        assert np.isnan(first) and np.isnan(second)
        return 0.0
    return abs(first - second)


def summary(estimates: np.ndarray, observed: float) -> dict:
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
    value = zero_direction(ci_lower, ci_upper)
    if value == "positive":
        return "SHAP_more_robust"
    if value == "negative":
        return "LIME_more_robust"
    return value


def attack_direction(ci_lower: float, ci_upper: float) -> str:
    value = zero_direction(ci_lower, ci_upper)
    if value == "positive":
        return "attack_degradation"
    if value == "negative":
        return "attack_improvement"
    return value


def epsilon_attack_direction(ci_lower: float, ci_upper: float) -> str:
    value = zero_direction(ci_lower, ci_upper)
    if value == "positive":
        return "larger_effect_at_epsilon_0.10"
    if value == "negative":
        return "smaller_effect_at_epsilon_0.10"
    return value


def epsilon_stability_direction(ci_lower: float, ci_upper: float) -> str:
    value = zero_direction(ci_lower, ci_upper)
    if value == "positive":
        return "higher_stability_at_epsilon_0.10"
    if value == "negative":
        return "lower_stability_at_epsilon_0.10"
    return value


def conditional_means(
    values: np.ndarray,
    stratum_mask: np.ndarray,
    draw_counts_float: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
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
    finite_rows = valid.sum(axis=0, dtype=np.int64)
    observed = np.divide(
        np.where(valid, values, 0.0).sum(axis=0, dtype=np.float64),
        finite_rows,
        out=np.full(values.shape[1], np.nan, dtype=np.float64),
        where=finite_rows > 0,
    )
    return estimates, observed, finite_rows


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
    total = true_support.sum(axis=-1)
    macro = np.where(total > 0.0, class_f1.mean(axis=-1), np.nan)
    weighted = np.divide(
        (class_f1 * true_support).sum(axis=-1),
        total,
        out=np.full_like(total, np.nan),
        where=total > 0.0,
    )
    return macro, weighted


def bootstrap_f_scores(
    labels: np.ndarray,
    predictions: np.ndarray,
    mask: np.ndarray,
    draw_counts: np.ndarray,
    class_count: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    mask = np.asarray(mask, dtype=bool)
    pair_codes = labels * class_count + predictions
    confusion = np.zeros(
        (BOOTSTRAP_REPETITIONS, class_count, class_count), dtype=np.uint16
    )
    observed_confusion = np.zeros((class_count, class_count), dtype=np.int64)
    for code in np.unique(pair_codes[mask]):
        positions = np.flatnonzero(mask & (pair_codes == code))
        true_class = int(code // class_count)
        predicted_class = int(code % class_count)
        confusion[:, true_class, predicted_class] = draw_counts[
            :, positions
        ].sum(axis=1, dtype=np.uint16)
        observed_confusion[true_class, predicted_class] = int(positions.size)
    macro, weighted = f_scores_from_confusion(confusion)
    observed_macro, observed_weighted = f_scores_from_confusion(
        observed_confusion
    )
    return macro, weighted, float(observed_macro), float(observed_weighted)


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
    positions = np.arange(values.size)
    return set(np.lexsort((positions, -np.abs(values)))[:k].tolist())


def jaccard(first: np.ndarray, second: np.ndarray, k: int) -> float:
    first_set = top_k(first, k)
    second_set = top_k(second, k)
    return len(first_set & second_set) / len(first_set | second_set)


audit_start = time.perf_counter()
required_paths = [
    ANALYSIS_PROTOCOL_PATH,
    ANALYSIS_REGISTRY_PATH,
    DRAW_PATH,
    *ARTIFACT_PATHS.values(),
]
missing_paths = [str(path) for path in required_paths if not path.exists()]
print("Eksik bootstrap/audit kaynagi:", missing_paths)
assert not missing_paths

actual_hashes = {name: file_sha256(path) for name, path in ARTIFACT_PATHS.items()}
hash_mismatches = {
    name: {"expected": EXPECTED_ARTIFACT_HASHES[name], "actual": actual}
    for name, actual in actual_hashes.items()
    if actual != EXPECTED_ARTIFACT_HASHES[name]
}
print("Sonuc hash uyusmazligi:", hash_mismatches)
assert not hash_mismatches
assert file_sha256(ANALYSIS_REGISTRY_PATH) == EXPECTED_ANALYSIS_REGISTRY_SHA256
assert file_sha256(DRAW_PATH) == EXPECTED_DRAW_FILE_SHA256

protocol = load_json(ANALYSIS_PROTOCOL_PATH)
manifest = load_json(MANIFEST_PATH)
assert protocol["analysis_protocol_sha256"] == EXPECTED_ANALYSIS_PROTOCOL_SHA256
manifest_core = dict(manifest)
stored_manifest_semantic_hash = manifest_core.pop("manifest_sha256")
assert canonical_json_sha256(manifest_core) == stored_manifest_semantic_hash
assert manifest["status"] == "complete"

registry = pd.read_csv(ANALYSIS_REGISTRY_PATH)
attack_frame = pd.read_csv(ATTACK_CI_PATH).set_index("analysis_id", drop=False)
instance_frame = pd.read_csv(INSTANCE_CI_PATH).set_index("analysis_id", drop=False)
method_frame = pd.read_csv(METHOD_CONTRAST_PATH).set_index(
    "analysis_id", drop=False
)
attack_epsilon_frame = pd.read_csv(ATTACK_EPSILON_PATH).set_index(
    "analysis_id", drop=False
)
instance_epsilon_frame = pd.read_csv(INSTANCE_EPSILON_PATH).set_index(
    "analysis_id", drop=False
)
global_frame = pd.read_csv(GLOBAL_PATH)
assert len(registry) == 54
assert len(attack_frame) == 810
assert len(instance_frame) == 972
assert len(method_frame) == 486
assert len(attack_epsilon_frame) == 270
assert len(instance_epsilon_frame) == 324
assert len(global_frame) == 972

with np.load(DRAW_PATH, allow_pickle=False) as saved:
    draw_indices = np.asarray(saved["draw_indices"], dtype=np.int16)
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
draw_counts_float = draw_counts.astype(np.float64)
assert np.all(draw_counts.sum(axis=1) == REFERENCE_CLUSTERS)

with np.load(ESTIMATES_PATH, allow_pickle=False) as saved:
    stored_arrays = {name: saved[name] for name in saved.files}
assert str(stored_arrays["bootstrap_draws_sha256"].item()) == EXPECTED_DRAW_ARRAY_SHA256
assert (
    str(stored_arrays["analysis_protocol_sha256"].item())
    == EXPECTED_ANALYSIS_PROTOCOL_SHA256
)
for name, expected_hash in manifest["artifacts"]["bootstrap_estimates"][
    "array_sha256"
].items():
    assert array_sha256(stored_arrays[name]) == expected_hash, name


def estimate_index(prefix: str) -> tuple[dict[str, int], np.ndarray]:
    ids = stored_arrays[f"{prefix}_analysis_ids"].astype(str)
    values = stored_arrays[f"{prefix}_bootstrap_estimates"]
    assert values.shape == (len(ids), BOOTSTRAP_REPETITIONS)
    assert len(set(ids)) == len(ids)
    return {value: index for index, value in enumerate(ids)}, values


attack_index, stored_attack = estimate_index("attack")
instance_index, stored_instance = estimate_index("instance")
method_index, stored_method = estimate_index("method_contrast")
attack_epsilon_index, stored_attack_epsilon = estimate_index("attack_epsilon")
instance_epsilon_index, stored_instance_epsilon = estimate_index(
    "instance_epsilon"
)

maximum_npz_difference = 0.0
maximum_csv_difference = 0.0
audited_estimates = 0
undefined_estimates = 0
audited_ids = {
    "attack": set(),
    "instance": set(),
    "method": set(),
    "attack_epsilon": set(),
    "instance_epsilon": set(),
}


def compare_estimates(
    analysis_id: str,
    expected: np.ndarray,
    index: dict[str, int],
    stored: np.ndarray,
    family: str,
) -> None:
    global maximum_npz_difference, audited_estimates, undefined_estimates
    actual = stored[index[analysis_id]]
    difference = maximum_difference(actual, expected)
    maximum_npz_difference = max(maximum_npz_difference, difference)
    assert difference <= STRICT_TOLERANCE, analysis_id
    audited_estimates += int(expected.size)
    undefined_estimates += int(np.isnan(expected).sum())
    audited_ids[family].add(analysis_id)


def compare_row(
    row: pd.Series,
    expected_numeric: dict[str, float | int],
    expected_text: dict[str, str],
) -> None:
    global maximum_csv_difference
    for name, expected in expected_numeric.items():
        difference = scalar_difference(row[name], expected)
        maximum_csv_difference = max(maximum_csv_difference, difference)
        assert difference <= STRICT_TOLERANCE, (row.get("analysis_id"), name)
    for name, expected in expected_text.items():
        assert str(row[name]) == str(expected), (row.get("analysis_id"), name)


global_key_columns = ["dataset", "model", "epsilon", "stratum", "method", "metric"]
global_by_key = {
    tuple(row[column] for column in global_key_columns): row
    for _, row in global_frame.iterrows()
}
assert len(global_by_key) == len(global_frame)

audit_records = []
grouped_registry = registry.groupby(["dataset", "model", "family"], sort=True)
for group_index, ((dataset, model, family), group_frame) in enumerate(
    grouped_registry, start=1
):
    print(f"Yeniden hesaplaniyor: {group_index}/18 {dataset} {model}")
    group_max_npz = 0.0
    group_max_csv = 0.0
    before_npz = maximum_npz_difference
    before_csv = maximum_csv_difference
    group_attack = {}
    group_instance = {}
    group_checkpoint_hashes = 0
    expected_identity = None

    for source_row in group_frame.sort_values("epsilon").itertuples(index=False):
        epsilon = float(source_row.epsilon)
        checkpoint_path = project_path(source_row.checkpoint_path)
        assert file_sha256(checkpoint_path) == str(source_row.checkpoint_sha256)
        group_checkpoint_hashes += 1
        with np.load(checkpoint_path, allow_pickle=False) as saved:
            state = {name: saved[name] for name in saved.files}
        assert np.all(np.asarray(state["completed"], dtype=np.uint8) == 1)
        identity = (
            np.asarray(state["reference_positions"], dtype=np.int64),
            np.asarray(state["reference_indices"], dtype=np.int64),
            np.asarray(state["reference_classes"], dtype=np.int64),
        )
        if expected_identity is None:
            expected_identity = identity
        else:
            assert all(
                np.array_equal(actual, expected)
                for actual, expected in zip(identity, expected_identity)
            )

        labels = np.asarray(state["reference_classes"], dtype=np.int64)
        clean_predictions = np.asarray(
            state["clean_predictions"], dtype=np.int64
        )
        adversarial_predictions = np.asarray(
            state["adversarial_predictions"], dtype=np.int64
        )
        prediction_changed = np.asarray(state["prediction_changed"], dtype=bool)
        metric_values = np.column_stack(
            [
                prediction_changed.astype(np.float64),
                np.asarray(state["target_probability_drop"], dtype=np.float64),
                np.asarray(state["clean_correct"], dtype=np.float64),
                np.asarray(state["adversarial_correct"], dtype=np.float64),
                np.asarray(state["shap_spearman"], dtype=np.float64),
                np.asarray(state["shap_jaccard_5"], dtype=np.float64),
                np.asarray(state["shap_jaccard_10"], dtype=np.float64),
                np.asarray(state["lime_spearman"], dtype=np.float64),
                np.asarray(state["lime_jaccard_5"], dtype=np.float64),
                np.asarray(state["lime_jaccard_10"], dtype=np.float64),
            ]
        )
        paired_values = np.column_stack(
            [
                metric_values[:, 4] - metric_values[:, 7],
                metric_values[:, 5] - metric_values[:, 8],
                metric_values[:, 6] - metric_values[:, 9],
            ]
        )
        masks = {
            "all_reference_instances": np.ones(REFERENCE_CLUSTERS, dtype=bool),
            "successful_attacks": prediction_changed,
            "originally_correct_instances": np.asarray(
                state["clean_correct"], dtype=bool
            ),
        }

        for stratum_name, mask in masks.items():
            stratum_rows = int(mask.sum())
            means, observed, finite_rows = conditional_means(
                metric_values, mask, draw_counts_float
            )
            paired, observed_paired, paired_rows = conditional_means(
                paired_values, mask, draw_counts_float
            )
            clean_macro, clean_weighted, clean_macro_obs, clean_weighted_obs = (
                bootstrap_f_scores(
                    labels,
                    clean_predictions,
                    mask,
                    draw_counts,
                    int(source_row.classes),
                )
            )
            adv_macro, adv_weighted, adv_macro_obs, adv_weighted_obs = (
                bootstrap_f_scores(
                    labels,
                    adversarial_predictions,
                    mask,
                    draw_counts,
                    int(source_row.classes),
                )
            )
            attack_payloads = [
                ("prediction_flip_rate", means[:, 0], observed[0], np.nan, np.nan, finite_rows[0]),
                (
                    "clean_predicted_probability_drop_mean",
                    means[:, 1],
                    observed[1],
                    np.nan,
                    np.nan,
                    finite_rows[1],
                ),
                (
                    "true_label_accuracy_drop",
                    means[:, 2] - means[:, 3],
                    observed[2] - observed[3],
                    observed[2],
                    observed[3],
                    min(finite_rows[2], finite_rows[3]),
                ),
                (
                    "f1_macro_drop",
                    clean_macro - adv_macro,
                    clean_macro_obs - adv_macro_obs,
                    clean_macro_obs,
                    adv_macro_obs,
                    stratum_rows,
                ),
                (
                    "f1_weighted_drop",
                    clean_weighted - adv_weighted,
                    clean_weighted_obs - adv_weighted_obs,
                    clean_weighted_obs,
                    adv_weighted_obs,
                    stratum_rows,
                ),
            ]
            for metric_name, estimates, observed_value, clean_value, adv_value, rows in attack_payloads:
                analysis_id = (
                    f"attack|{dataset}|{model}|{epsilon:.2f}|"
                    f"{stratum_name}|{metric_name}"
                )
                compare_estimates(
                    analysis_id, estimates, attack_index, stored_attack, "attack"
                )
                values = summary(estimates, observed_value)
                direction = attack_direction(values["ci_lower"], values["ci_upper"])
                compare_row(
                    attack_frame.loc[analysis_id],
                    {
                        "epsilon": epsilon,
                        "stratum_rows": stratum_rows,
                        "finite_input_rows": int(rows),
                        "clean_observed": clean_value,
                        "adversarial_observed": adv_value,
                        **values,
                        "ci_excludes_zero": int(direction != "inconclusive"),
                    },
                    {
                        "dataset": dataset,
                        "model": model,
                        "family": family,
                        "stratum": stratum_name,
                        "metric": metric_name,
                        "direction": direction,
                    },
                )
                group_attack[(epsilon, stratum_name, metric_name)] = (
                    estimates,
                    observed_value,
                )

            method_columns = {"SHAP": (4, 5, 6), "LIME": (7, 8, 9)}
            for method_name, columns in method_columns.items():
                for metric_name, column in zip(INSTANCE_METRICS, columns):
                    estimates = means[:, column]
                    observed_value = float(observed[column])
                    analysis_id = (
                        f"instance|{dataset}|{model}|{epsilon:.2f}|"
                        f"{stratum_name}|{method_name}|{metric_name}"
                    )
                    compare_estimates(
                        analysis_id,
                        estimates,
                        instance_index,
                        stored_instance,
                        "instance",
                    )
                    values = summary(estimates, observed_value)
                    compare_row(
                        instance_frame.loc[analysis_id],
                        {
                            "epsilon": epsilon,
                            "stratum_rows": stratum_rows,
                            "finite_input_rows": int(finite_rows[column]),
                            "undefined_input_rows": int(
                                stratum_rows - finite_rows[column]
                            ),
                            **values,
                        },
                        {
                            "dataset": dataset,
                            "model": model,
                            "family": family,
                            "stratum": stratum_name,
                            "method": method_name,
                            "metric": metric_name,
                        },
                    )
                    group_instance[
                        (epsilon, stratum_name, method_name, metric_name)
                    ] = (estimates, observed_value)

            for metric_position, metric_name in enumerate(INSTANCE_METRICS):
                estimates = paired[:, metric_position]
                observed_value = float(observed_paired[metric_position])
                analysis_id = (
                    f"method|{dataset}|{model}|{epsilon:.2f}|"
                    f"{stratum_name}|{metric_name}"
                )
                compare_estimates(
                    analysis_id, estimates, method_index, stored_method, "method"
                )
                values = summary(estimates, observed_value)
                direction = method_direction(values["ci_lower"], values["ci_upper"])
                compare_row(
                    method_frame.loc[analysis_id],
                    {
                        "epsilon": epsilon,
                        "stratum_rows": stratum_rows,
                        "paired_finite_input_rows": int(paired_rows[metric_position]),
                        "paired_undefined_input_rows": int(
                            stratum_rows - paired_rows[metric_position]
                        ),
                        **values,
                        "ci_excludes_zero": int(direction != "inconclusive"),
                    },
                    {
                        "dataset": dataset,
                        "model": model,
                        "family": family,
                        "stratum": stratum_name,
                        "metric": metric_name,
                        "contrast": "SHAP_minus_LIME",
                        "direction": direction,
                    },
                )

            for method_name, key in [("SHAP", "shap"), ("LIME", "lime")]:
                clean = np.asarray(
                    state[f"clean_{key}_importance"], dtype=np.float64
                )[mask].mean(axis=0, dtype=np.float64)
                adversarial = np.asarray(
                    state[f"adversarial_{key}_importance"], dtype=np.float64
                )[mask].mean(axis=0, dtype=np.float64)
                global_values = [
                    extended_spearman(clean, adversarial),
                    jaccard(clean, adversarial, 5),
                    jaccard(clean, adversarial, 10),
                ]
                for metric_name, observed_value in zip(
                    GLOBAL_METRICS, global_values
                ):
                    key_tuple = (
                        dataset,
                        model,
                        epsilon,
                        stratum_name,
                        method_name,
                        metric_name,
                    )
                    compare_row(
                        global_by_key[key_tuple],
                        {
                            "epsilon": epsilon,
                            "stratum_rows": stratum_rows,
                            "observed": observed_value,
                            "finite": int(np.isfinite(observed_value)),
                        },
                        {
                            "dataset": dataset,
                            "model": model,
                            "family": family,
                            "stratum": stratum_name,
                            "method": method_name,
                            "metric": metric_name,
                        },
                    )

    for stratum_name in STRATA:
        for metric_name in ATTACK_METRICS:
            high, high_observed = group_attack[(0.10, stratum_name, metric_name)]
            low, low_observed = group_attack[(0.01, stratum_name, metric_name)]
            estimates = high - low
            observed_value = high_observed - low_observed
            analysis_id = (
                f"attack_epsilon|{dataset}|{model}|{stratum_name}|{metric_name}"
            )
            compare_estimates(
                analysis_id,
                estimates,
                attack_epsilon_index,
                stored_attack_epsilon,
                "attack_epsilon",
            )
            values = summary(estimates, observed_value)
            direction = epsilon_attack_direction(
                values["ci_lower"], values["ci_upper"]
            )
            compare_row(
                attack_epsilon_frame.loc[analysis_id],
                {**values, "ci_excludes_zero": int(direction != "inconclusive")},
                {
                    "dataset": dataset,
                    "model": model,
                    "family": family,
                    "stratum": stratum_name,
                    "metric": metric_name,
                    "contrast": "epsilon_0.10_minus_epsilon_0.01",
                    "direction": direction,
                },
            )

        for method_name in METHODS:
            for metric_name in INSTANCE_METRICS:
                high, high_observed = group_instance[
                    (0.10, stratum_name, method_name, metric_name)
                ]
                low, low_observed = group_instance[
                    (0.01, stratum_name, method_name, metric_name)
                ]
                estimates = high - low
                observed_value = high_observed - low_observed
                analysis_id = (
                    f"instance_epsilon|{dataset}|{model}|{stratum_name}|"
                    f"{method_name}|{metric_name}"
                )
                compare_estimates(
                    analysis_id,
                    estimates,
                    instance_epsilon_index,
                    stored_instance_epsilon,
                    "instance_epsilon",
                )
                values = summary(estimates, observed_value)
                direction = epsilon_stability_direction(
                    values["ci_lower"], values["ci_upper"]
                )
                compare_row(
                    instance_epsilon_frame.loc[analysis_id],
                    {
                        **values,
                        "ci_excludes_zero": int(direction != "inconclusive"),
                    },
                    {
                        "dataset": dataset,
                        "model": model,
                        "family": family,
                        "stratum": stratum_name,
                        "method": method_name,
                        "metric": metric_name,
                        "contrast": "epsilon_0.10_minus_epsilon_0.01",
                        "direction": direction,
                    },
                )

    group_max_npz = max(0.0, maximum_npz_difference - before_npz)
    group_max_csv = max(0.0, maximum_csv_difference - before_csv)
    audit_records.append(
        {
            "dataset": dataset,
            "model": model,
            "family": family,
            "status": "passed",
            "checkpoints": group_checkpoint_hashes,
            "attack_ci_rows": 45,
            "instance_ci_rows": 54,
            "method_contrast_rows": 27,
            "attack_epsilon_rows": 15,
            "instance_epsilon_rows": 18,
            "global_rows": 54,
            "maximum_npz_difference": group_max_npz,
            "maximum_csv_difference": group_max_csv,
            "error": "",
        }
    )

assert len(audited_ids["attack"]) == 810
assert len(audited_ids["instance"]) == 972
assert len(audited_ids["method"]) == 486
assert len(audited_ids["attack_epsilon"]) == 270
assert len(audited_ids["instance_epsilon"]) == 324
assert audited_estimates == 28_620_000
assert undefined_estimates == 93_150
assert maximum_npz_difference <= STRICT_TOLERANCE
assert maximum_csv_difference <= STRICT_TOLERANCE

method_direction_counts = dict(Counter(method_frame["direction"]))
assert method_direction_counts == manifest["method_direction_counts"]
primary_directions = dict(
    Counter(
        method_frame.loc[
            (method_frame["epsilon"] == 0.10)
            & (method_frame["stratum"] == "all_reference_instances"),
            "direction",
        ]
    )
)
assert primary_directions == manifest["primary_method_direction_counts"]

audit_frame = pd.DataFrame(audit_records).sort_values(
    ["dataset", "model"], ignore_index=True
)
assert len(audit_frame) == 18
audit_csv_payload = audit_frame.to_csv(
    index=False,
    lineterminator="\n",
    float_format="%.17g",
).encode("utf-8")
audit_csv_status = save_or_verify_bytes(AUDIT_CSV_PATH, audit_csv_payload)

artifact_rows = [810, 972, 486, 270, 324, 972, 28_620_000, 1]
artifact_audit = [
    {
        "artifact": name,
        "rows_or_values": rows,
        "sha256": actual_hashes[name],
        "maximum_numeric_difference": (
            maximum_npz_difference
            if name == "estimates"
            else maximum_csv_difference
            if name != "manifest"
            else 0.0
        ),
        "status": "passed",
    }
    for name, rows in zip(ARTIFACT_PATHS, artifact_rows)
]

elapsed_seconds = time.perf_counter() - audit_start
summary_core = {
    "analysis": "rq5_adversarial_xai_clustered_bootstrap_deep_audit",
    "schema_version": 1,
    "status": "passed",
    "audited_artifacts": 8,
    "passed_artifacts": 8,
    "failed_artifacts": 0,
    "audited_checkpoints": 54,
    "attack_ci_rows": 810,
    "instance_ci_rows": 972,
    "method_contrast_rows": 486,
    "attack_epsilon_contrast_rows": 270,
    "instance_epsilon_contrast_rows": 324,
    "global_descriptive_rows": 972,
    "audited_bootstrap_estimates": audited_estimates,
    "undefined_bootstrap_estimates": undefined_estimates,
    "maximum_csv_difference": maximum_csv_difference,
    "maximum_npz_difference": maximum_npz_difference,
    "numeric_tolerance": STRICT_TOLERANCE,
    "method_direction_counts": method_direction_counts,
    "primary_method_direction_counts": primary_directions,
    "analysis_protocol_sha256": EXPECTED_ANALYSIS_PROTOCOL_SHA256,
    "analysis_registry_sha256": EXPECTED_ANALYSIS_REGISTRY_SHA256,
    "bootstrap_draw_array_sha256": EXPECTED_DRAW_ARRAY_SHA256,
    "artifact_audit": artifact_audit,
    "audit_csv": {
        "path": AUDIT_CSV_PATH.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix(),
        "sha256": file_sha256(AUDIT_CSV_PATH),
    },
}
summary_core["audit_summary_sha256"] = canonical_json_sha256(summary_core)
audit_summary_payload = (
    json.dumps(summary_core, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
).encode("utf-8")
audit_summary_status = save_or_verify_bytes(
    AUDIT_SUMMARY_PATH, audit_summary_payload
)
temporary_files = list(BOOTSTRAP_ROOT.rglob("*.tmp"))

print("\nRQ5 ADVERSARIAL XAI BOOTSTRAP DERIN BUTUNLUK DENETIMI")
print("Denetlenen artifact:", 8)
print("Gecen artifact:", 8)
print("Basarisiz artifact:", 0)
print("Denetlenen checkpoint:", 54)
print("Yeniden hesaplanan saldiri CI:", 810)
print("Yeniden hesaplanan instance CI:", 972)
print("Yeniden hesaplanan paired kontrast:", 486)
print("Yeniden hesaplanan saldiri epsilon kontrasti:", 270)
print("Yeniden hesaplanan instance epsilon kontrasti:", 324)
print("Yeniden hesaplanan global satir:", 972)
print("Denetlenen bootstrap estimate:", audited_estimates)
print("Tanimsiz bootstrap estimate:", undefined_estimates)
print("SHAP-LIME yon dagilimi:", method_direction_counts)
print("Ana epsilon/strata yon dagilimi:", primary_directions)
print("Maksimum CSV farki:", maximum_csv_difference)
print("Maksimum NPZ farki:", maximum_npz_difference)
print("Denetim suresi (saniye):", round(elapsed_seconds, 3))
print("Audit CSV durumu:", audit_csv_status)
print("Audit ozet durumu:", audit_summary_status)
print("Audit CSV SHA256:", file_sha256(AUDIT_CSV_PATH))
print("Audit ozet SHA256:", file_sha256(AUDIT_SUMMARY_PATH))
print("Gecici dosya:", len(temporary_files))
print("\nARTIFACT DENETIMI")
print(pd.DataFrame(artifact_audit).to_string(index=False))
print(
    "\nRQ5 clustered bootstrap sonuclarinin tamami kaynak checkpoint'lerden "
    "ve ortak deterministik cekilislerden yeniden uretilerek dogrulandi."
)
