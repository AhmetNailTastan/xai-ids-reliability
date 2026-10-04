from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT_ROOT / "revision_runs" / "xai_full_v1"
RQ5_ROOT = RUN_ROOT / "rq5_adversarial_v1"
PROTOCOL_ROOT = RQ5_ROOT / "protocol"
CHECKPOINT_ROOT = RQ5_ROOT / "checkpoints_v1"
AUDIT_ROOT = RQ5_ROOT / "audit"

PROTOCOL_PATH = PROTOCOL_ROOT / "rq5_adversarial_protocol.json"
REGISTRY_PATH = PROTOCOL_ROOT / "rq5_adversarial_input_registry.csv"
DRAW_PATH = PROTOCOL_ROOT / "rq5_reference_cluster_draws.npz"
CLASSICAL_INVENTORY_PATH = (
    RQ5_ROOT / "classical_full_run" / "rq5_classical_checkpoint_inventory.csv"
)
CLASSICAL_SUMMARY_PATH = (
    RQ5_ROOT / "classical_full_run" / "rq5_classical_run_summary.json"
)
NEURAL_INVENTORY_PATH = (
    RQ5_ROOT / "neural_full_run" / "rq5_neural_checkpoint_inventory.csv"
)
NEURAL_SUMMARY_PATH = (
    RQ5_ROOT / "neural_full_run" / "rq5_neural_run_summary.json"
)
MAIN_SHAP_REGISTRY_PATH = (
    RUN_ROOT / "shap_main500_v1" / "protocol" / "main_shap_input_registry.csv"
)

AUDIT_CSV_PATH = AUDIT_ROOT / "rq5_checkpoint_deep_audit.csv"
AUDIT_SUMMARY_PATH = AUDIT_ROOT / "rq5_checkpoint_deep_audit_summary.json"

EXPECTED_PROTOCOL_SHA256 = (
    "d6ba8bf1e400f34ce8f359e4d0e26ded1fc778de181497f711025294dc101db4"
)
EXPECTED_REGISTRY_SHA256 = (
    "63a30ea3da634c9434d5fbab5757844c6d210327fba593ca63d6f113b5352887"
)
EXPECTED_DRAW_FILE_SHA256 = (
    "9608fe7135595e27d0b4545859bceb65a248625db86230356191bb086bd595ec"
)
EXPECTED_DRAW_ARRAY_SHA256 = (
    "1ad52958fea38096ecc5378908540a2a23e2acaf5861301923ad0c8d3886d419"
)

REFERENCE_ROWS = 200
EPSILONS = (0.01, 0.05, 0.10)
MODELS = ("CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB")
NEURAL_MODELS = {"DNN", "LSTM"}
LIME_NUM_SAMPLES = 32_000
LIME_ROW_SEED_BASE = 20_260_829
STRICT_TOLERANCE = 2.0 ** -42
FLOAT32_ARITHMETIC_TOLERANCE = float(
    8.0 * np.finfo(np.float32).eps
)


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


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name].copy() for name in saved.files}


def top_k(values: np.ndarray, k: int) -> set[int]:
    values = np.asarray(values, dtype=np.float64)
    indices = np.arange(values.size)
    return set(np.lexsort((indices, -np.abs(values)))[:k].tolist())


def jaccard(first: np.ndarray, second: np.ndarray, k: int) -> float:
    first_set = top_k(first, k)
    second_set = top_k(second, k)
    return len(first_set & second_set) / len(first_set | second_set)


def extended_spearman(
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[float, str]:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first_constant = bool(np.ptp(first) == 0.0)
    second_constant = bool(np.ptp(second) == 0.0)
    if first_constant and second_constant and np.array_equal(first, second):
        return 1.0, "joint_constant_exact_agreement"
    if first_constant or second_constant:
        return np.nan, "undefined_one_or_unequal_constant_vector"
    value = float(spearmanr(first, second).correlation)
    if not np.isfinite(value):
        return np.nan, "undefined_nonconstant"
    return value, "standard"


def maximum_numeric_difference(
    actual: np.ndarray,
    expected: np.ndarray,
) -> float:
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    assert np.array_equal(np.isnan(actual), np.isnan(expected))
    finite = np.isfinite(actual) & np.isfinite(expected)
    if not finite.any():
        return 0.0
    return float(np.max(np.abs(actual[finite] - expected[finite])))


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


def dataframe_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.17g",
    ).encode("utf-8")


def json_bytes(payload: dict) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


audit_start = time.perf_counter()
required_paths = [
    PROTOCOL_PATH,
    REGISTRY_PATH,
    DRAW_PATH,
    CLASSICAL_INVENTORY_PATH,
    CLASSICAL_SUMMARY_PATH,
    NEURAL_INVENTORY_PATH,
    NEURAL_SUMMARY_PATH,
    MAIN_SHAP_REGISTRY_PATH,
]
missing_paths = [str(path) for path in required_paths if not path.exists()]
print("Eksik RQ5 kaynagi:", missing_paths)
assert not missing_paths

protocol = load_json(PROTOCOL_PATH)
registry = pd.read_csv(REGISTRY_PATH)
main_shap_registry = pd.read_csv(MAIN_SHAP_REGISTRY_PATH)
classical_inventory = pd.read_csv(CLASSICAL_INVENTORY_PATH)
neural_inventory = pd.read_csv(NEURAL_INVENTORY_PATH)
inventory = pd.concat(
    [classical_inventory, neural_inventory],
    ignore_index=True,
).sort_values(["dataset", "model", "epsilon"], ignore_index=True)
classical_summary = load_json(CLASSICAL_SUMMARY_PATH)
neural_summary = load_json(NEURAL_SUMMARY_PATH)

assert protocol["status"] == "locked"
assert protocol["protocol_sha256"] == EXPECTED_PROTOCOL_SHA256
assert file_sha256(REGISTRY_PATH) == EXPECTED_REGISTRY_SHA256
assert len(registry) == 18
assert len(inventory) == 54
assert len(classical_inventory) == 42
assert len(neural_inventory) == 12
assert set(registry["dataset"]) == {"cicids2017", "edgeiiot"}
assert set(registry["model"]) == set(MODELS)
assert set(np.round(inventory["epsilon"], 8)) == set(EPSILONS)

assert file_sha256(CLASSICAL_INVENTORY_PATH) == classical_summary["inventory_sha256"]
assert file_sha256(NEURAL_INVENTORY_PATH) == neural_summary["inventory_sha256"]
assert classical_summary["rq5_protocol_sha256"] == EXPECTED_PROTOCOL_SHA256
assert neural_summary["rq5_protocol_sha256"] == EXPECTED_PROTOCOL_SHA256
assert classical_summary["status"] == "complete"
assert neural_summary["status"] == "complete"

checked_files: dict[Path, str] = {}
source_hash_mismatches: dict[str, dict[str, str]] = {}


def check_hash(path: Path, expected: str, label: str) -> str:
    path = path.resolve()
    if path in checked_files:
        actual = checked_files[path]
    else:
        assert path.exists(), path
        actual = file_sha256(path)
        checked_files[path] = actual
    if actual != str(expected):
        source_hash_mismatches[label] = {
            "expected": str(expected),
            "actual": actual,
        }
    return actual


check_hash(REGISTRY_PATH, EXPECTED_REGISTRY_SHA256, "rq5_registry")
check_hash(DRAW_PATH, EXPECTED_DRAW_FILE_SHA256, "rq5_bootstrap_draw_file")
for source_name, source in protocol["source_artifacts"].items():
    check_hash(
        project_path(source["path"]),
        source["sha256"],
        f"protocol_source:{source_name}",
    )

with np.load(DRAW_PATH, allow_pickle=False) as saved:
    draw_indices = np.asarray(saved["draw_indices"])
    assert draw_indices.shape == (10_000, REFERENCE_ROWS)
    assert draw_indices.dtype == np.int16
    assert int(saved["bootstrap_seed"].item()) == 20_260_922
    assert int(saved["bootstrap_repetitions"].item()) == 10_000
    assert int(saved["reference_clusters"].item()) == REFERENCE_ROWS
assert array_sha256(draw_indices) == EXPECTED_DRAW_ARRAY_SHA256

for row in registry.itertuples(index=False):
    for field, hash_field in [
        ("attack_plan_path", "attack_plan_sha256"),
        ("model_path", "model_sha256"),
        ("shap_checkpoint_path", "shap_checkpoint_sha256"),
        ("lime_checkpoint_path", "lime_checkpoint_sha256"),
    ]:
        check_hash(
            project_path(getattr(row, field)),
            getattr(row, hash_field),
            f"{row.dataset}:{row.model}:{field}",
        )

for dataset in ["cicids2017", "edgeiiot"]:
    background_path = (
        RUN_ROOT
        / "background_transforms"
        / dataset
        / "seed_00"
        / "fold_00"
        / "background_matrices.npz"
    )
    match = main_shap_registry.loc[
        main_shap_registry["dataset"].eq(dataset)
    ]
    assert len(set(match["background_transform_sha256"])) == 1
    expected_background_hash = str(
        match.iloc[0]["background_transform_sha256"]
    )
    check_hash(
        background_path,
        expected_background_hash,
        f"{dataset}:background",
    )

print("Kaynak hash uyusmazligi:", source_hash_mismatches)
assert not source_hash_mismatches

registry_by_group = {
    (str(row.dataset), str(row.model)): row
    for row in registry.itertuples(index=False)
}
inventory_by_checkpoint = {
    (str(row.dataset), str(row.model), round(float(row.epsilon), 8)): row
    for row in inventory.itertuples(index=False)
}
assert len(registry_by_group) == 18
assert len(inventory_by_checkpoint) == 54

static_cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}


def get_static_sources(dataset: str, model: str) -> dict[str, np.ndarray]:
    key = (dataset, model)
    if key in static_cache:
        return static_cache[key]
    row = registry_by_group[key]
    plan = load_npz(project_path(row.attack_plan_path))
    shap_source = load_npz(project_path(row.shap_checkpoint_path))
    lime_source = load_npz(project_path(row.lime_checkpoint_path))
    positions = np.asarray(plan["reference_positions"], dtype=np.int64)
    expected = {
        "feature_names": np.asarray(plan["feature_names"], dtype=str),
        "reference_positions": positions,
        "reference_indices": np.asarray(plan["reference_indices"], dtype=np.int64),
        "reference_classes": np.asarray(plan["reference_classes"], dtype=np.int64),
        "continuous_indices": np.asarray(plan["continuous_indices"], dtype=np.int64),
        "categorical_indices": np.asarray(plan["categorical_indices"], dtype=np.int64),
        "clean_values": np.asarray(plan["clean_classical"], dtype=np.float32),
        "clean_neural_values": np.asarray(plan["clean_neural"], dtype=np.float32),
        "clean_shap_importance": np.asarray(
            shap_source["local_shap"], dtype=np.float32
        )[positions],
        "clean_lime_importance": np.asarray(
            lime_source["importance"], dtype=np.float32
        )[positions],
        "lime_random_seeds": (
            LIME_ROW_SEED_BASE + positions
        ).astype(np.int64),
    }
    assert np.array_equal(
        np.asarray(shap_source["absolute_indices"], dtype=np.int64)[positions],
        expected["reference_indices"],
    )
    assert np.array_equal(
        np.asarray(lime_source["reference_indices"], dtype=np.int64)[positions],
        expected["reference_indices"],
    )
    assert np.array_equal(
        np.asarray(lime_source["random_seeds"], dtype=np.int64)[positions],
        expected["lime_random_seeds"],
    )
    assert int(lime_source["num_samples"].item()) == LIME_NUM_SAMPLES
    static_cache[key] = expected
    return expected


audit_records: list[dict] = []
total_strict_metric_difference = 0.0
total_float32_derived_difference = 0.0
total_probability_sum_error = 0.0
total_prediction_changes = 0
total_positive_loss_delta = 0
total_undefined_shap = 0
total_undefined_lime = 0
total_warning_count = 0

for checkpoint_index, inventory_row in enumerate(inventory.itertuples(index=False), 1):
    dataset = str(inventory_row.dataset)
    model = str(inventory_row.model)
    family = str(inventory_row.family)
    epsilon = float(inventory_row.epsilon)
    checkpoint_path = project_path(inventory_row.checkpoint_path)
    metadata_path = checkpoint_path.with_name("metadata.json")
    status = "passed"
    error_text = ""
    strict_metric_difference = 0.0
    float32_derived_difference = 0.0
    probability_sum_error = 0.0
    continuous_linf = np.nan
    categorical_maximum_difference = np.nan
    prediction_changes = 0
    positive_loss_delta = 0
    undefined_shap = 0
    undefined_lime = 0
    warning_count = 0

    print(
        f"Denetleniyor: {checkpoint_index}/54 "
        f"{dataset} {model} epsilon={epsilon:.2f}"
    )
    try:
        assert metadata_path.exists()
        actual_checkpoint_hash = check_hash(
            checkpoint_path,
            str(inventory_row.checkpoint_sha256),
            f"checkpoint:{dataset}:{model}:{epsilon:.2f}",
        )
        metadata = load_json(metadata_path)
        checked_files[metadata_path.resolve()] = file_sha256(metadata_path)
        state = load_npz(checkpoint_path)
        static = get_static_sources(dataset, model)
        registry_row = registry_by_group[(dataset, model)]

        assert metadata["status"] == "complete"
        assert metadata["checkpoint_sha256"] == actual_checkpoint_hash
        assert metadata["dataset"] == dataset
        assert metadata["model"] == model
        assert metadata["family"] == family
        assert float(metadata["epsilon"]) == epsilon
        assert int(metadata["completed_rows"]) == REFERENCE_ROWS
        assert int(metadata["remaining_rows"]) == 0
        assert int(metadata["warning_count"]) == 0
        assert metadata["rq5_protocol_sha256"] == EXPECTED_PROTOCOL_SHA256
        assert metadata["rq5_registry_sha256"] == EXPECTED_REGISTRY_SHA256

        expected_source_hashes = {
            "attack_plan": str(registry_row.attack_plan_sha256),
            "model": str(registry_row.model_sha256),
            "clean_shap": str(registry_row.shap_checkpoint_sha256),
            "clean_lime": str(registry_row.lime_checkpoint_sha256),
        }
        for source_name, expected_hash in expected_source_hashes.items():
            assert metadata["source_hashes"][source_name] == expected_hash
        assert str(state["rq5_protocol_sha256"].item()) == EXPECTED_PROTOCOL_SHA256
        assert str(state["rq5_registry_sha256"].item()) == EXPECTED_REGISTRY_SHA256
        assert str(state["dataset"].item()) == dataset
        assert str(state["model"].item()) == model
        assert str(state["family"].item()) == family
        assert float(state["epsilon"].item()) == epsilon
        assert int(state["lime_num_samples"].item()) == LIME_NUM_SAMPLES
        for state_name, source_name in [
            ("attack_plan_sha256", "attack_plan"),
            ("model_sha256", "model"),
            ("clean_shap_sha256", "clean_shap"),
            ("clean_lime_sha256", "clean_lime"),
        ]:
            assert str(state[state_name].item()) == expected_source_hashes[source_name]

        for name in [
            "feature_names",
            "reference_positions",
            "reference_indices",
            "reference_classes",
            "continuous_indices",
            "categorical_indices",
            "clean_values",
            "clean_shap_importance",
            "clean_lime_importance",
            "lime_random_seeds",
        ]:
            assert np.array_equal(state[name], static[name]), name
        if family == "neural":
            assert np.array_equal(
                state["clean_neural_values"],
                static["clean_neural_values"],
            )
            assert "adversarial_neural_values" in state
            assert "neural_scaler_sha256" in state
            assert (
                str(state["neural_scaler_sha256"].item())
                == metadata["source_hashes"]["neural_scaler"]
            )

        completed = np.asarray(state["completed"], dtype=np.uint8)
        assert completed.shape == (REFERENCE_ROWS,)
        assert np.all(completed == 1)
        assert int(inventory_row.completed_rows) == REFERENCE_ROWS
        features = int(registry_row.features)
        classes = int(registry_row.classes)
        assert state["clean_values"].shape == (REFERENCE_ROWS, features)
        assert state["adversarial_values"].shape == (REFERENCE_ROWS, features)
        assert state["clean_probabilities"].shape == (REFERENCE_ROWS, classes)
        assert state["adversarial_probabilities"].shape == (REFERENCE_ROWS, classes)
        assert state["adversarial_shap_importance"].shape == (
            REFERENCE_ROWS,
            features,
        )
        assert state["adversarial_lime_importance"].shape == (
            REFERENCE_ROWS,
            features,
        )

        finite_arrays = [
            "adversarial_values",
            "finite_difference_gradient",
            "clean_probabilities",
            "adversarial_probabilities",
            "adversarial_shap_importance",
            "adversarial_lime_importance",
            "attack_loss_clean",
            "attack_loss_adversarial",
            "attack_loss_delta",
            "target_probability_drop",
            "shap_jaccard_5",
            "shap_jaccard_10",
            "lime_jaccard_5",
            "lime_jaccard_10",
        ]
        if family == "neural":
            finite_arrays.append("adversarial_neural_values")
        for name in finite_arrays:
            assert np.isfinite(state[name]).all(), name

        direction = np.asarray(state["attack_direction"], dtype=np.int8)
        gradient = np.asarray(state["finite_difference_gradient"], dtype=np.float32)
        continuous = np.asarray(state["continuous_indices"], dtype=np.int64)
        categorical = np.asarray(state["categorical_indices"], dtype=np.int64)
        assert set(np.unique(direction)).issubset({-1, 0, 1})
        assert np.array_equal(
            direction[:, continuous],
            np.sign(gradient[:, continuous]).astype(np.int8),
        )
        if categorical.size:
            assert np.all(direction[:, categorical] == 0)

        clean_values = np.asarray(state["clean_values"], dtype=np.float32)
        if family == "classical":
            expected_adversarial = (
                clean_values.astype(np.float64)
                + epsilon * direction.astype(np.float64)
            ).astype(np.float32)
        else:
            expected_adversarial = (
                clean_values
                + np.float32(epsilon) * direction.astype(np.float32)
            ).astype(np.float32)
        assert np.array_equal(state["adversarial_values"], expected_adversarial)
        delta = (
            np.asarray(state["adversarial_values"], dtype=np.float64)
            - clean_values.astype(np.float64)
        )
        continuous_linf = float(np.max(np.abs(delta[:, continuous])))
        categorical_maximum_difference = (
            float(np.max(np.abs(delta[:, categorical])))
            if categorical.size
            else 0.0
        )
        assert categorical_maximum_difference == 0.0

        clean_probabilities = np.asarray(
            state["clean_probabilities"], dtype=np.float32
        )
        adversarial_probabilities = np.asarray(
            state["adversarial_probabilities"], dtype=np.float32
        )
        assert np.all(clean_probabilities >= 0.0)
        assert np.all(adversarial_probabilities >= 0.0)
        assert np.all(clean_probabilities <= 1.0)
        assert np.all(adversarial_probabilities <= 1.0)
        probability_sum_error = float(
            max(
                np.max(np.abs(clean_probabilities.sum(axis=1) - 1.0)),
                np.max(np.abs(adversarial_probabilities.sum(axis=1) - 1.0)),
            )
        )
        assert probability_sum_error <= 2.0e-6

        clean_predictions = np.argmax(clean_probabilities, axis=1).astype(np.int16)
        adversarial_predictions = np.argmax(
            adversarial_probabilities, axis=1
        ).astype(np.int16)
        reference_classes = np.asarray(state["reference_classes"], dtype=np.int64)
        assert np.array_equal(state["clean_predictions"], clean_predictions)
        assert np.array_equal(
            state["adversarial_predictions"], adversarial_predictions
        )
        assert np.array_equal(state["attack_target_classes"], clean_predictions)
        expected_changed = (clean_predictions != adversarial_predictions).astype(
            np.uint8
        )
        expected_clean_correct = (clean_predictions == reference_classes).astype(
            np.uint8
        )
        expected_adversarial_correct = (
            adversarial_predictions == reference_classes
        ).astype(np.uint8)
        assert np.array_equal(state["prediction_changed"], expected_changed)
        assert np.array_equal(state["clean_correct"], expected_clean_correct)
        assert np.array_equal(
            state["adversarial_correct"], expected_adversarial_correct
        )

        row_indices = np.arange(REFERENCE_ROWS)
        target_classes = clean_predictions.astype(np.int64)
        expected_probability_drop = (
            clean_probabilities[row_indices, target_classes]
            - adversarial_probabilities[row_indices, target_classes]
        ).astype(np.float64)
        expected_loss_delta = (
            np.asarray(state["attack_loss_adversarial"], dtype=np.float64)
            - np.asarray(state["attack_loss_clean"], dtype=np.float64)
        )
        float32_derived_difference = max(
            float32_derived_difference,
            maximum_numeric_difference(
                state["target_probability_drop"], expected_probability_drop
            ),
            maximum_numeric_difference(
                state["attack_loss_delta"], expected_loss_delta
            ),
        )

        expected_metrics: dict[str, list[float]] = {
            "shap_spearman": [],
            "shap_jaccard_5": [],
            "shap_jaccard_10": [],
            "lime_spearman": [],
            "lime_jaccard_5": [],
            "lime_jaccard_10": [],
        }
        expected_statuses: dict[str, list[str]] = {
            "shap_spearman_status": [],
            "lime_spearman_status": [],
        }
        for method in ["shap", "lime"]:
            clean_importance = np.asarray(
                state[f"clean_{method}_importance"], dtype=np.float32
            )
            adversarial_importance = np.asarray(
                state[f"adversarial_{method}_importance"], dtype=np.float32
            )
            for position in range(REFERENCE_ROWS):
                spearman_value, spearman_status = extended_spearman(
                    clean_importance[position],
                    adversarial_importance[position],
                )
                expected_metrics[f"{method}_spearman"].append(spearman_value)
                expected_statuses[f"{method}_spearman_status"].append(
                    spearman_status
                )
                expected_metrics[f"{method}_jaccard_5"].append(
                    jaccard(
                        clean_importance[position],
                        adversarial_importance[position],
                        5,
                    )
                )
                expected_metrics[f"{method}_jaccard_10"].append(
                    jaccard(
                        clean_importance[position],
                        adversarial_importance[position],
                        10,
                    )
                )

        for name, values in expected_metrics.items():
            values_array = np.asarray(values, dtype=np.float64)
            difference = maximum_numeric_difference(state[name], values_array)
            strict_metric_difference = max(
                strict_metric_difference,
                difference,
            )
            assert difference <= STRICT_TOLERANCE, (name, difference)
        for name, values in expected_statuses.items():
            assert np.array_equal(state[name], np.asarray(values, dtype=str)), name

        prediction_changes = int(np.asarray(state["prediction_changed"]).sum())
        positive_loss_delta = int(
            (np.asarray(state["attack_loss_delta"], dtype=np.float64) > 0.0).sum()
        )
        undefined_shap = int(np.isnan(state["shap_spearman"]).sum())
        undefined_lime = int(np.isnan(state["lime_spearman"]).sum())
        warning_count = int(np.asarray(state["warning_counts"]).sum())
        assert warning_count == 0

        for field, actual in [
            ("prediction_changes", prediction_changes),
            ("positive_loss_delta", positive_loss_delta),
            ("undefined_shap_spearman", undefined_shap),
            ("undefined_lime_spearman", undefined_lime),
            ("warning_count", warning_count),
        ]:
            assert int(getattr(inventory_row, field)) == actual, field
        assert int(inventory_row.finite_shap_spearman) == (
            REFERENCE_ROWS - undefined_shap
        )
        assert int(inventory_row.finite_lime_spearman) == (
            REFERENCE_ROWS - undefined_lime
        )
        assert float32_derived_difference <= FLOAT32_ARITHMETIC_TOLERANCE

        total_strict_metric_difference = max(
            total_strict_metric_difference,
            strict_metric_difference,
        )
        total_float32_derived_difference = max(
            total_float32_derived_difference,
            float32_derived_difference,
        )
        total_probability_sum_error = max(
            total_probability_sum_error, probability_sum_error
        )
        total_prediction_changes += prediction_changes
        total_positive_loss_delta += positive_loss_delta
        total_undefined_shap += undefined_shap
        total_undefined_lime += undefined_lime
        total_warning_count += warning_count
    except Exception as error:
        status = "failed"
        error_text = f"{type(error).__name__}: {error}"

    audit_records.append(
        {
            "dataset": dataset,
            "model": model,
            "family": family,
            "epsilon": epsilon,
            "status": status,
            "attack_rows": REFERENCE_ROWS if status == "passed" else 0,
            "adversarial_explanations": (
                2 * REFERENCE_ROWS if status == "passed" else 0
            ),
            "prediction_changes": prediction_changes,
            "positive_loss_delta": positive_loss_delta,
            "undefined_shap_spearman": undefined_shap,
            "undefined_lime_spearman": undefined_lime,
            "warning_count": warning_count,
            "maximum_strict_metric_difference": strict_metric_difference,
            "maximum_float32_derived_difference": float32_derived_difference,
            "maximum_probability_sum_error": probability_sum_error,
            "maximum_continuous_linf": continuous_linf,
            "maximum_categorical_difference": categorical_maximum_difference,
            "error": error_text,
        }
    )

audit_frame = pd.DataFrame(audit_records).sort_values(
    ["dataset", "model", "epsilon"], ignore_index=True
)
passed_count = int(audit_frame["status"].eq("passed").sum())
failed_count = int(audit_frame["status"].eq("failed").sum())

assert len(audit_frame) == 54
assert passed_count == 54, audit_frame.loc[
    audit_frame["status"].eq("failed"),
    ["dataset", "model", "epsilon", "error"],
].to_dict("records")
assert failed_count == 0
assert int(audit_frame["attack_rows"].sum()) == 10_800
assert int(audit_frame["adversarial_explanations"].sum()) == 21_600
assert total_prediction_changes == int(inventory["prediction_changes"].sum())
assert total_positive_loss_delta == int(inventory["positive_loss_delta"].sum())
assert total_undefined_shap == int(inventory["undefined_shap_spearman"].sum())
assert total_undefined_lime == int(inventory["undefined_lime_spearman"].sum())
assert total_warning_count == int(inventory["warning_count"].sum()) == 0

summary_payload = {
    "analysis": "rq5_checkpoint_deep_audit",
    "schema_version": 1,
    "status": "passed",
    "audited_checkpoints": 54,
    "passed_checkpoints": passed_count,
    "failed_checkpoints": failed_count,
    "model_dataset_groups": 18,
    "attack_rows": 10_800,
    "adversarial_explanations": 21_600,
    "prediction_changes": total_prediction_changes,
    "positive_loss_delta": total_positive_loss_delta,
    "undefined_shap_spearman": total_undefined_shap,
    "undefined_lime_spearman": total_undefined_lime,
    "warning_count": total_warning_count,
    "hashed_unique_files": len(checked_files),
    "maximum_strict_metric_difference": total_strict_metric_difference,
    "maximum_float32_derived_difference": total_float32_derived_difference,
    "float32_arithmetic_tolerance": FLOAT32_ARITHMETIC_TOLERANCE,
    "maximum_probability_sum_error": total_probability_sum_error,
    "rq5_protocol_sha256": EXPECTED_PROTOCOL_SHA256,
    "rq5_registry_sha256": EXPECTED_REGISTRY_SHA256,
    "bootstrap_draw_file_sha256": EXPECTED_DRAW_FILE_SHA256,
    "bootstrap_draw_array_sha256": EXPECTED_DRAW_ARRAY_SHA256,
    "classical_inventory_sha256": file_sha256(CLASSICAL_INVENTORY_PATH),
    "neural_inventory_sha256": file_sha256(NEURAL_INVENTORY_PATH),
    "classical_summary_sha256": file_sha256(CLASSICAL_SUMMARY_PATH),
    "neural_summary_sha256": file_sha256(NEURAL_SUMMARY_PATH),
}

audit_csv_status = save_or_verify_bytes(
    AUDIT_CSV_PATH,
    dataframe_bytes(audit_frame),
)
audit_summary_status = save_or_verify_bytes(
    AUDIT_SUMMARY_PATH,
    json_bytes(summary_payload),
)
temporary_files = list(RQ5_ROOT.rglob("*.tmp"))
assert not temporary_files

try:
    display(audit_frame.groupby(["dataset", "model", "family"], as_index=False).agg(
        checkpoints=("epsilon", "size"),
        attack_rows=("attack_rows", "sum"),
        prediction_changes=("prediction_changes", "sum"),
        positive_loss_delta=("positive_loss_delta", "sum"),
        undefined_shap=("undefined_shap_spearman", "sum"),
        undefined_lime=("undefined_lime_spearman", "sum"),
        warning_count=("warning_count", "sum"),
        maximum_strict_metric_difference=(
            "maximum_strict_metric_difference",
            "max",
        ),
        maximum_float32_derived_difference=(
            "maximum_float32_derived_difference",
            "max",
        ),
    ))
except NameError:
    print(audit_frame.to_string(index=False))

audit_elapsed = time.perf_counter() - audit_start
print("\nRQ5 ADVERSARIAL XAI DERIN BUTUNLUK DENETIMI")
print("Denetlenen checkpoint:", len(audit_frame))
print("Gecen checkpoint:", passed_count)
print("Basarisiz checkpoint:", failed_count)
print("Denetlenen saldiri satiri:", int(audit_frame["attack_rows"].sum()))
print(
    "Denetlenen adversarial aciklama:",
    int(audit_frame["adversarial_explanations"].sum()),
)
print("Prediction degisimi:", total_prediction_changes)
print("Pozitif loss delta:", total_positive_loss_delta)
print("Tanimsiz SHAP Spearman:", total_undefined_shap)
print("Tanimsiz LIME Spearman:", total_undefined_lime)
print("Toplam uyari:", total_warning_count)
print("Hashlenen benzersiz dosya:", len(checked_files))
print("Siki metrik maksimum farki:", total_strict_metric_difference)
print(
    "Float32 turetilmis maksimum fark:",
    total_float32_derived_difference,
)
print("Float32 aritmetik toleransi:", FLOAT32_ARITHMETIC_TOLERANCE)
print("Maksimum probability toplam hatasi:", total_probability_sum_error)
print("Denetim suresi (saniye):", round(audit_elapsed, 3))
print("Audit CSV durumu:", audit_csv_status)
print("Audit ozet durumu:", audit_summary_status)
print("Audit CSV SHA256:", file_sha256(AUDIT_CSV_PATH))
print("Audit ozet SHA256:", file_sha256(AUDIT_SUMMARY_PATH))
print("Gecici dosya:", len(temporary_files))
print(
    "\n54/54 RQ5 checkpoint ve 10.800 saldiri satiri; kaynak temiz "
    "aciklamalar, saldiri geometrisi ve satir metriklerine kadar "
    "yeniden uretilerek dogrulandi."
)
