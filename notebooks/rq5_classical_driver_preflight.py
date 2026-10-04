"""RQ5 classical adversarial-XAI checkpoint driver and DT preflight.

Run from the active notebook with:
    %run -i notebooks/rq5_classical_driver_preflight.py

The active kernel must already contain the fold-safe ``LIME_DATASETS`` object.
The preflight writes the first two rows of the real Edge-IIoT/DT/epsilon=0.01
checkpoint. A later full run resumes from those rows.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from catboost import Pool
from IPython.display import display
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr


# -----------------------------------------------------------------------------
# Locked protocol constants
# -----------------------------------------------------------------------------

RQ5D_PROJECT_ROOT = Path(__file__).resolve().parents[1]
RQ5D_RUN_ROOT = RQ5D_PROJECT_ROOT / "revision_runs" / "xai_full_v1"
RQ5D_ROOT = RQ5D_RUN_ROOT / "rq5_adversarial_v1"
RQ5D_PROTOCOL_ROOT = RQ5D_ROOT / "protocol"
RQ5D_CHECKPOINT_ROOT = RQ5D_ROOT / "checkpoints_v1"
RQ5D_REGISTRY_PATH = (
    RQ5D_PROTOCOL_ROOT / "rq5_adversarial_input_registry.csv"
)
RQ5D_PROTOCOL_PATH = RQ5D_PROTOCOL_ROOT / "rq5_adversarial_protocol.json"
RQ5D_MAIN_SHAP_REGISTRY_PATH = (
    RQ5D_RUN_ROOT
    / "shap_main500_v1"
    / "protocol"
    / "main_shap_input_registry.csv"
)
RQ5D_BACKGROUND_ROOT = RQ5D_RUN_ROOT / "background_transforms"

RQ5D_EXPECTED_PROTOCOL_SHA256 = (
    "d6ba8bf1e400f34ce8f359e4d0e26ded1fc778de181497f711025294dc101db4"
)
RQ5D_EXPECTED_REGISTRY_SHA256 = (
    "63a30ea3da634c9434d5fbab5757844c6d210327fba593ca63d6f113b5352887"
)
RQ5D_REFERENCE_ROWS = 200
RQ5D_EPSILONS = (0.01, 0.05, 0.10)
RQ5D_LIME_NUM_SAMPLES = 32_000
RQ5D_LIME_ROW_SEED_BASE = 20260829
RQ5D_TREE_MODELS = {"RF", "ET", "DT"}
RQ5D_CLASSICAL_MODELS = {"RF", "ET", "DT", "XGB", "LGBM", "CB", "LR"}


# -----------------------------------------------------------------------------
# Preconditions and immutable source verification
# -----------------------------------------------------------------------------

def rq5d_verified_notebook_cell(notebook, cell_index, required_fragments):
    cells = notebook["cells"]
    assert 0 <= cell_index < len(cells)
    cell = cells[cell_index]
    assert cell.get("cell_type") == "code"
    source = "".join(cell.get("source", []))
    missing = [
        fragment for fragment in required_fragments if fragment not in source
    ]
    assert not missing, {"cell": cell_index, "missing": missing}
    return source


if "LIME_DATASETS" not in globals():
    print("LIME_DATASETS RAM'de degil; PC-sonrasi otomatik kurtarma basliyor.")
    rq5d_notebook_path = (
        RQ5D_PROJECT_ROOT / "notebooks" / "09_fold_safe_xai_rerun.ipynb"
    )
    assert rq5d_notebook_path.exists()
    with rq5d_notebook_path.open("r", encoding="utf-8") as handle:
        rq5d_recovery_notebook = json.load(handle)

    if "prepared_datasets" not in globals():
        print("Tam veri nesneleri yeniden RAM'e yukleniyor.")
        rq5d_preparation_source = rq5d_verified_notebook_cell(
            rq5d_recovery_notebook,
            58,
            [
                "def find_single_code_cell(",
                "def prepare_edgeiiot(",
                "def prepare_cicids2017(",
                "prepared_datasets = {",
            ],
        )
        exec(rq5d_preparation_source, globals())
    else:
        print("Hazirlanmis tam veri nesneleri RAM'den yeniden kullaniliyor.")

    assert "prepared_datasets" in globals()
    assert set(prepared_datasets) == {"edgeiiot", "cicids2017"}

    print("Fold-safe LIME training girdileri yeniden kuruluyor.")
    rq5d_lime_input_source = rq5d_verified_notebook_cell(
        rq5d_recovery_notebook,
        89,
        [
            "def load_lime_outer_fold(",
            "LIME_DATASETS = {}",
            "load_lime_outer_fold(",
        ],
    )
    exec(rq5d_lime_input_source, globals())

rq5d_missing_objects = [
    name for name in ["LIME_DATASETS"] if name not in globals()
]
print("Eksik Python nesnesi:", rq5d_missing_objects)
assert not rq5d_missing_objects
assert set(LIME_DATASETS) == {"edgeiiot", "cicids2017"}


def rq5d_file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rq5d_project_path(value):
    path = Path(str(value))
    return path if path.is_absolute() else RQ5D_PROJECT_ROOT / path


assert RQ5D_PROTOCOL_PATH.exists()
assert RQ5D_REGISTRY_PATH.exists()
assert RQ5D_MAIN_SHAP_REGISTRY_PATH.exists()
assert rq5d_file_sha256(RQ5D_REGISTRY_PATH) == RQ5D_EXPECTED_REGISTRY_SHA256

with RQ5D_PROTOCOL_PATH.open("r", encoding="utf-8") as handle:
    RQ5D_PROTOCOL = json.load(handle)

assert RQ5D_PROTOCOL["protocol_sha256"] == RQ5D_EXPECTED_PROTOCOL_SHA256
assert RQ5D_PROTOCOL["checkpointing"]["row_level_resume"] is True
assert RQ5D_PROTOCOL["explanations"]["lime"]["num_samples"] == 32_000

RQ5D_REGISTRY = pd.read_csv(RQ5D_REGISTRY_PATH)
RQ5D_MAIN_SHAP_REGISTRY = pd.read_csv(RQ5D_MAIN_SHAP_REGISTRY_PATH)
assert len(RQ5D_REGISTRY) == 18
assert not RQ5D_REGISTRY.duplicated(["dataset", "model"]).any()


# -----------------------------------------------------------------------------
# Atomic persistence
# -----------------------------------------------------------------------------

def rq5d_atomic_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def rq5d_atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ) + "\n"
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def rq5d_epsilon_token(epsilon):
    return f"{float(epsilon):.2f}".replace(".", "p")


def rq5d_output_paths(dataset, model_name, epsilon):
    root = (
        RQ5D_CHECKPOINT_ROOT
        / dataset
        / model_name
        / f"epsilon_{rq5d_epsilon_token(epsilon)}"
    )
    return {
        "root": root,
        "checkpoint": root / "rq5_adversarial_checkpoint.npz",
        "metadata": root / "metadata.json",
    }


# -----------------------------------------------------------------------------
# LIME and explanation metrics
# -----------------------------------------------------------------------------

def rq5d_build_lime_explainer(lime_data):
    categorical_indices = [
        int(value) for value in lime_data["categorical_indices"]
    ]
    categorical_names = {
        index: ["0", "1"] for index in categorical_indices
    }
    return LimeTabularExplainer(
        training_data=np.asarray(lime_data["X_train"], dtype=np.float64),
        feature_names=list(lime_data["feature_names"]),
        class_names=list(lime_data["class_names"]),
        categorical_features=categorical_indices,
        categorical_names=categorical_names,
        mode="classification",
        discretize_continuous=True,
        feature_selection="none",
        sample_around_instance=False,
        random_state=RQ5D_LIME_ROW_SEED_BASE,
    )


def rq5d_reset_lime_random_state(explainer, random_seed):
    random_state = np.random.RandomState(int(random_seed))
    explainer.random_state = random_state
    explainer.base.random_state = random_state
    if hasattr(explainer, "discretizer"):
        explainer.discretizer.random_state = random_state


def rq5d_explain_lime(
    explainer,
    instance,
    predict_proba,
    class_count,
    feature_count,
    random_seed,
):
    rq5d_reset_lime_random_state(explainer, random_seed)
    explanation = explainer.explain_instance(
        data_row=np.asarray(instance, dtype=np.float64),
        predict_fn=predict_proba,
        labels=tuple(range(class_count)),
        top_labels=None,
        num_features=feature_count,
        num_samples=RQ5D_LIME_NUM_SAMPLES,
        distance_metric="euclidean",
    )
    assert sorted(int(key) for key in explanation.local_exp) == list(
        range(class_count)
    )
    weights = np.zeros((class_count, feature_count), dtype=np.float64)
    occurrences = np.zeros((class_count, feature_count), dtype=np.int16)
    for class_index in range(class_count):
        for feature_index, weight in explanation.local_exp[class_index]:
            feature_index = int(feature_index)
            weights[class_index, feature_index] = float(weight)
            occurrences[class_index, feature_index] += 1
    assert np.all(occurrences == 1)
    importance = np.mean(np.abs(weights), axis=0).astype(np.float32)
    assert importance.shape == (feature_count,)
    assert np.isfinite(importance).all()
    return importance


def rq5d_extended_spearman(first, second):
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


def rq5d_top_k(values, k):
    values = np.asarray(values, dtype=np.float64)
    indices = np.arange(values.size)
    return set(np.lexsort((indices, -np.abs(values)))[:k].tolist())


def rq5d_jaccard(first, second, k):
    first_set = rq5d_top_k(first, k)
    second_set = rq5d_top_k(second, k)
    return len(first_set & second_set) / len(first_set | second_set)


# -----------------------------------------------------------------------------
# SHAP normalization and classical backends
# -----------------------------------------------------------------------------

def rq5d_raw_signature(values):
    if isinstance(values, (list, tuple)):
        shapes = [
            tuple(np.asarray(value.values if hasattr(value, "values") else value).shape)
            for value in values
        ]
        return f"list[{len(values)}]:{shapes}"
    if hasattr(values, "values"):
        values = values.values
    return str(tuple(np.asarray(values).shape))


def rq5d_normalize_multiclass_shap(values, n_samples, n_features, n_classes):
    if isinstance(values, (list, tuple)):
        arrays = [
            np.asarray(value.values if hasattr(value, "values") else value)
            for value in values
        ]
        if len(arrays) == n_classes and all(
            array.shape == (n_samples, n_features) for array in arrays
        ):
            array = np.stack(arrays, axis=-1)
        else:
            array = np.asarray(arrays)
    else:
        array = np.asarray(values.values if hasattr(values, "values") else values)

    if array.ndim == 2:
        assert array.shape == (n_samples, n_features), array.shape
        normalized = np.abs(array)
    elif array.ndim == 3:
        if array.shape == (n_samples, n_features, n_classes):
            tensor = array
        elif array.shape == (n_classes, n_samples, n_features):
            tensor = np.transpose(array, (1, 2, 0))
        elif array.shape == (n_samples, n_classes, n_features):
            tensor = np.transpose(array, (0, 2, 1))
        else:
            raise ValueError(f"Beklenmeyen SHAP sekli: {array.shape}")
        normalized = np.mean(np.abs(tensor), axis=2)
    else:
        raise ValueError(f"Desteklenmeyen SHAP sekli: {array.shape}")

    normalized = np.asarray(normalized, dtype=np.float32)
    assert normalized.shape == (n_samples, n_features)
    assert np.isfinite(normalized).all()
    return normalized


def rq5d_normalize_native(values, n_samples, n_features, n_classes):
    array = np.asarray(values)
    stride = n_features + 1
    if array.ndim == 2:
        if array.shape == (n_samples, stride * n_classes):
            tensor = array.reshape(n_samples, n_classes, stride)
        elif array.shape == (n_samples, stride):
            result = np.abs(array[:, :-1]).astype(np.float32)
            assert result.shape == (n_samples, n_features)
            return result
        else:
            raise ValueError(f"Beklenmeyen native SHAP sekli: {array.shape}")
    elif array.ndim == 3:
        if array.shape == (n_samples, n_classes, stride):
            tensor = array
        elif array.shape == (n_samples, stride, n_classes):
            tensor = np.transpose(array, (0, 2, 1))
        else:
            raise ValueError(f"Beklenmeyen native SHAP sekli: {array.shape}")
    else:
        raise ValueError(f"Desteklenmeyen native SHAP sekli: {array.shape}")
    result = np.mean(np.abs(tensor[:, :, :-1]), axis=1).astype(np.float32)
    assert result.shape == (n_samples, n_features)
    assert np.isfinite(result).all()
    return result


def rq5d_explain_classical_shap(runtime, values):
    model_name = runtime["model_name"]
    model = runtime["model"]
    values = np.asarray(values, dtype=np.float64)
    n_samples, n_features = values.shape
    n_classes = runtime["class_count"]

    if model_name in RQ5D_TREE_MODELS:
        raw = runtime["shap_explainer"].shap_values(
            values,
            check_additivity=False,
        )
        normalized = rq5d_normalize_multiclass_shap(
            raw, n_samples, n_features, n_classes
        )
    elif model_name == "XGB":
        raw = model.get_booster().predict(
            xgb.DMatrix(values),
            pred_contribs=True,
            strict_shape=True,
        )
        normalized = rq5d_normalize_native(
            raw, n_samples, n_features, n_classes
        )
    elif model_name == "LGBM":
        raw = model.predict(values, pred_contrib=True)
        normalized = rq5d_normalize_native(
            raw, n_samples, n_features, n_classes
        )
    elif model_name == "CB":
        raw = model.get_feature_importance(Pool(values), type="ShapValues")
        normalized = rq5d_normalize_native(
            raw, n_samples, n_features, n_classes
        )
    elif model_name == "LR":
        raw = runtime["shap_explainer"].shap_values(values)
        normalized = rq5d_normalize_multiclass_shap(
            raw, n_samples, n_features, n_classes
        )
    else:
        raise ValueError(model_name)
    return normalized, rq5d_raw_signature(raw)


# -----------------------------------------------------------------------------
# Runtime loading and source pairing
# -----------------------------------------------------------------------------

RQ5D_EXPLAINER_CACHE = globals().get("RQ5D_EXPLAINER_CACHE", {})
RQ5D_RUNTIME_CACHE = globals().get("RQ5D_RUNTIME_CACHE", {})


def rq5d_registry_row(dataset, model_name):
    match = RQ5D_REGISTRY.loc[
        (RQ5D_REGISTRY["dataset"] == dataset)
        & (RQ5D_REGISTRY["model"] == model_name)
    ]
    assert len(match) == 1
    return match.iloc[0]


def rq5d_get_runtime(dataset, model_name):
    cache_key = (dataset, model_name)
    if cache_key in RQ5D_RUNTIME_CACHE:
        return RQ5D_RUNTIME_CACHE[cache_key]

    assert model_name in RQ5D_CLASSICAL_MODELS
    row = rq5d_registry_row(dataset, model_name)
    assert row["family"] == "classical"

    source_paths = {
        "attack_plan": rq5d_project_path(row["attack_plan_path"]),
        "model": rq5d_project_path(row["model_path"]),
        "clean_shap": rq5d_project_path(row["shap_checkpoint_path"]),
        "clean_lime": rq5d_project_path(row["lime_checkpoint_path"]),
    }
    expected_hashes = {
        "attack_plan": str(row["attack_plan_sha256"]),
        "model": str(row["model_sha256"]),
        "clean_shap": str(row["shap_checkpoint_sha256"]),
        "clean_lime": str(row["lime_checkpoint_sha256"]),
    }
    for name, path in source_paths.items():
        assert path.exists(), (name, path)
        assert rq5d_file_sha256(path) == expected_hashes[name], name

    with np.load(source_paths["attack_plan"], allow_pickle=False) as saved:
        plan = {name: saved[name].copy() for name in saved.files}

    feature_names = np.asarray(plan["feature_names"], dtype=str)
    positions = np.asarray(plan["reference_positions"], dtype=np.int64)
    reference_indices = np.asarray(plan["reference_indices"], dtype=np.int64)
    reference_classes = np.asarray(plan["reference_classes"], dtype=np.int64)
    clean_values = np.asarray(plan["clean_classical"], dtype=np.float32)
    continuous_indices = np.asarray(plan["continuous_indices"], dtype=np.int64)
    categorical_indices = np.asarray(plan["categorical_indices"], dtype=np.int64)
    assert clean_values.shape == (RQ5D_REFERENCE_ROWS, len(feature_names))
    assert np.array_equal(np.asarray(plan["attack_epsilons"]), RQ5D_EPSILONS)

    lime_data = LIME_DATASETS[dataset]
    assert np.array_equal(
        np.asarray(lime_data["feature_names"], dtype=str), feature_names
    )
    assert np.array_equal(
        np.asarray(lime_data["reference_indices"], dtype=np.int64)[positions],
        reference_indices,
    )
    assert np.array_equal(
        np.asarray(lime_data["reference_classes"], dtype=np.int64)[positions],
        reference_classes,
    )
    assert np.array_equal(
        np.asarray(lime_data["X_reference"], dtype=np.float32)[positions],
        clean_values,
    )
    class_count = len(lime_data["class_names"])

    with source_paths["model"].open("rb") as handle:
        model_bundle = pickle.load(handle)
    assert isinstance(model_bundle, dict)
    assert model_bundle["dataset_key"] == dataset
    assert int(model_bundle["seed"]) == 0
    assert int(model_bundle["fold"]) == 0
    assert np.array_equal(
        np.asarray(model_bundle["selected_feature_names"], dtype=str),
        feature_names,
    )
    model = model_bundle["model"]
    assert hasattr(model, "predict_proba")
    if hasattr(model, "classes_"):
        assert np.array_equal(
            np.asarray(model.classes_, dtype=np.int64),
            np.arange(class_count, dtype=np.int64),
        )

    with np.load(source_paths["clean_shap"], allow_pickle=False) as saved:
        assert np.array_equal(
            np.asarray(saved["local_feature_names"], dtype=str), feature_names
        )
        assert np.array_equal(
            np.asarray(saved["absolute_indices"], dtype=np.int64)[positions],
            reference_indices,
        )
        clean_shap = np.asarray(saved["local_shap"], dtype=np.float32)[positions]

    with np.load(source_paths["clean_lime"], allow_pickle=False) as saved:
        assert np.all(np.asarray(saved["completed"], dtype=np.uint8) == 1)
        assert int(saved["num_samples"].item()) == RQ5D_LIME_NUM_SAMPLES
        assert np.array_equal(
            np.asarray(saved["feature_names"], dtype=str), feature_names
        )
        assert np.array_equal(
            np.asarray(saved["reference_indices"], dtype=np.int64)[positions],
            reference_indices,
        )
        expected_seeds = RQ5D_LIME_ROW_SEED_BASE + positions
        assert np.array_equal(
            np.asarray(saved["random_seeds"], dtype=np.int64)[positions],
            expected_seeds,
        )
        clean_lime = np.asarray(saved["importance"], dtype=np.float32)[positions]

    background_path = (
        RQ5D_BACKGROUND_ROOT
        / dataset
        / "seed_00"
        / "fold_00"
        / "background_matrices.npz"
    )
    shap_registry_match = RQ5D_MAIN_SHAP_REGISTRY.loc[
        (RQ5D_MAIN_SHAP_REGISTRY["dataset"] == dataset)
        & (RQ5D_MAIN_SHAP_REGISTRY["model"] == model_name)
    ]
    assert len(shap_registry_match) == 1
    expected_hashes["background"] = str(
        shap_registry_match.iloc[0]["background_transform_sha256"]
    )
    source_paths["background"] = background_path
    assert rq5d_file_sha256(background_path) == expected_hashes["background"]
    with np.load(background_path, allow_pickle=False) as saved:
        assert np.array_equal(
            np.asarray(saved["selected_feature_names"], dtype=str), feature_names
        )
        background = np.asarray(saved["X_classical"], dtype=np.float32)
    assert background.shape == (100, len(feature_names))

    def predict_proba(values):
        probabilities = np.asarray(
            model.predict_proba(np.asarray(values, dtype=np.float64)),
            dtype=np.float64,
        )
        assert probabilities.ndim == 2
        assert probabilities.shape[1] == class_count
        assert np.isfinite(probabilities).all()
        assert np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-6, atol=1e-7)
        return probabilities

    if dataset not in RQ5D_EXPLAINER_CACHE:
        RQ5D_EXPLAINER_CACHE[dataset] = rq5d_build_lime_explainer(lime_data)

    runtime = {
        "dataset": dataset,
        "model_name": model_name,
        "model": model,
        "predict_proba": predict_proba,
        "lime_explainer": RQ5D_EXPLAINER_CACHE[dataset],
        "class_count": class_count,
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "reference_positions": positions,
        "reference_indices": reference_indices,
        "reference_classes": reference_classes,
        "clean_values": clean_values,
        "continuous_indices": continuous_indices,
        "categorical_indices": categorical_indices,
        "clean_shap": clean_shap,
        "clean_lime": clean_lime,
        "background": background,
        "source_paths": source_paths,
        "source_hashes": expected_hashes,
    }
    if model_name in RQ5D_TREE_MODELS:
        runtime["shap_explainer"] = shap.TreeExplainer(model)
    elif model_name == "LR":
        runtime["shap_explainer"] = shap.LinearExplainer(model, background)
    else:
        runtime["shap_explainer"] = None

    RQ5D_RUNTIME_CACHE[cache_key] = runtime
    return runtime


# -----------------------------------------------------------------------------
# Classical finite-difference FGSM
# -----------------------------------------------------------------------------

def rq5d_classical_attack_row(runtime, clean_row, epsilon):
    predict_proba = runtime["predict_proba"]
    continuous = runtime["continuous_indices"]
    feature_count = runtime["feature_count"]
    clean_row = np.asarray(clean_row, dtype=np.float64)

    clean_probabilities = predict_proba(clean_row[None, :])[0]
    target_class = int(np.argmax(clean_probabilities))
    probe = np.repeat(clean_row[None, :], 2 * len(continuous), axis=0)
    pair_indices = np.arange(len(continuous))
    probe[2 * pair_indices, continuous] += float(epsilon)
    probe[2 * pair_indices + 1, continuous] -= float(epsilon)
    probe_probabilities = predict_proba(probe)
    losses = -np.log(
        np.clip(probe_probabilities[:, target_class], 1e-12, 1.0)
    )
    gradient = np.zeros(feature_count, dtype=np.float64)
    gradient[continuous] = (
        losses[0::2] - losses[1::2]
    ) / (2.0 * float(epsilon))
    direction = np.sign(gradient).astype(np.int8)

    adversarial = clean_row.copy()
    adversarial[continuous] += float(epsilon) * direction[continuous]
    if runtime["categorical_indices"].size:
        assert np.array_equal(
            adversarial[runtime["categorical_indices"]],
            clean_row[runtime["categorical_indices"]],
        )
    expected_delta = float(epsilon) * direction.astype(np.float64)
    assert np.allclose(
        adversarial - clean_row,
        expected_delta,
        rtol=0.0,
        atol=1e-12,
    )
    assert float(np.dot(gradient, direction)) >= -1e-15

    adversarial_probabilities = predict_proba(adversarial[None, :])[0]
    clean_loss = -np.log(np.clip(clean_probabilities[target_class], 1e-12, 1.0))
    adversarial_loss = -np.log(
        np.clip(adversarial_probabilities[target_class], 1e-12, 1.0)
    )
    return {
        "adversarial": adversarial.astype(np.float32),
        "gradient": gradient.astype(np.float32),
        "direction": direction,
        "target_class": target_class,
        "clean_probabilities": clean_probabilities.astype(np.float32),
        "adversarial_probabilities": adversarial_probabilities.astype(np.float32),
        "clean_loss": float(clean_loss),
        "adversarial_loss": float(adversarial_loss),
        "loss_delta": float(adversarial_loss - clean_loss),
    }


# -----------------------------------------------------------------------------
# Checkpoint state
# -----------------------------------------------------------------------------

RQ5D_DYNAMIC_FLOAT_VECTORS = [
    "attack_loss_clean",
    "attack_loss_adversarial",
    "attack_loss_delta",
    "target_probability_drop",
    "shap_spearman",
    "shap_jaccard_5",
    "shap_jaccard_10",
    "lime_spearman",
    "lime_jaccard_5",
    "lime_jaccard_10",
    "attack_elapsed_seconds",
    "shap_elapsed_seconds",
    "lime_elapsed_seconds",
]


def rq5d_new_state(runtime, epsilon):
    rows = RQ5D_REFERENCE_ROWS
    features = runtime["feature_count"]
    classes = runtime["class_count"]
    state = {
        "schema_version": np.asarray(1, dtype=np.int64),
        "dataset": np.asarray(runtime["dataset"]),
        "model": np.asarray(runtime["model_name"]),
        "family": np.asarray("classical"),
        "epsilon": np.asarray(float(epsilon), dtype=np.float64),
        "rq5_protocol_sha256": np.asarray(RQ5D_EXPECTED_PROTOCOL_SHA256),
        "rq5_registry_sha256": np.asarray(RQ5D_EXPECTED_REGISTRY_SHA256),
        "attack_plan_sha256": np.asarray(runtime["source_hashes"]["attack_plan"]),
        "model_sha256": np.asarray(runtime["source_hashes"]["model"]),
        "clean_shap_sha256": np.asarray(runtime["source_hashes"]["clean_shap"]),
        "clean_lime_sha256": np.asarray(runtime["source_hashes"]["clean_lime"]),
        "background_sha256": np.asarray(runtime["source_hashes"]["background"]),
        "lime_num_samples": np.asarray(RQ5D_LIME_NUM_SAMPLES, dtype=np.int64),
        "feature_names": runtime["feature_names"].copy(),
        "reference_positions": runtime["reference_positions"].copy(),
        "reference_indices": runtime["reference_indices"].copy(),
        "reference_classes": runtime["reference_classes"].copy(),
        "continuous_indices": runtime["continuous_indices"].copy(),
        "categorical_indices": runtime["categorical_indices"].copy(),
        "clean_values": runtime["clean_values"].copy(),
        "clean_shap_importance": runtime["clean_shap"].copy(),
        "clean_lime_importance": runtime["clean_lime"].copy(),
        "adversarial_values": np.full((rows, features), np.nan, dtype=np.float32),
        "finite_difference_gradient": np.full((rows, features), np.nan, dtype=np.float32),
        "attack_direction": np.zeros((rows, features), dtype=np.int8),
        "clean_probabilities": np.full((rows, classes), np.nan, dtype=np.float32),
        "adversarial_probabilities": np.full((rows, classes), np.nan, dtype=np.float32),
        "clean_predictions": np.full(rows, -1, dtype=np.int16),
        "adversarial_predictions": np.full(rows, -1, dtype=np.int16),
        "attack_target_classes": np.full(rows, -1, dtype=np.int16),
        "prediction_changed": np.zeros(rows, dtype=np.uint8),
        "clean_correct": np.zeros(rows, dtype=np.uint8),
        "adversarial_correct": np.zeros(rows, dtype=np.uint8),
        "adversarial_shap_importance": np.full((rows, features), np.nan, dtype=np.float32),
        "adversarial_lime_importance": np.full((rows, features), np.nan, dtype=np.float32),
        "shap_spearman_status": np.full(rows, "", dtype="<U48"),
        "lime_spearman_status": np.full(rows, "", dtype="<U48"),
        "shap_raw_signature": np.full(rows, "", dtype="<U160"),
        "lime_random_seeds": (
            RQ5D_LIME_ROW_SEED_BASE + runtime["reference_positions"]
        ).astype(np.int64),
        "warning_counts": np.zeros(rows, dtype=np.int64),
        "completed": np.zeros(rows, dtype=np.uint8),
    }
    for name in RQ5D_DYNAMIC_FLOAT_VECTORS:
        state[name] = np.full(rows, np.nan, dtype=np.float64)
    return state


def rq5d_validate_state(state, runtime, epsilon):
    assert str(state["dataset"].item()) == runtime["dataset"]
    assert str(state["model"].item()) == runtime["model_name"]
    assert str(state["family"].item()) == "classical"
    assert float(state["epsilon"].item()) == float(epsilon)
    assert str(state["rq5_protocol_sha256"].item()) == RQ5D_EXPECTED_PROTOCOL_SHA256
    assert str(state["rq5_registry_sha256"].item()) == RQ5D_EXPECTED_REGISTRY_SHA256
    for state_name, source_name in [
        ("attack_plan_sha256", "attack_plan"),
        ("model_sha256", "model"),
        ("clean_shap_sha256", "clean_shap"),
        ("clean_lime_sha256", "clean_lime"),
        ("background_sha256", "background"),
    ]:
        assert str(state[state_name].item()) == runtime["source_hashes"][source_name]
    assert int(state["lime_num_samples"].item()) == RQ5D_LIME_NUM_SAMPLES
    for name in [
        "feature_names",
        "reference_positions",
        "reference_indices",
        "reference_classes",
        "continuous_indices",
        "categorical_indices",
    ]:
        assert np.array_equal(state[name], runtime[name])
    assert np.array_equal(state["clean_values"], runtime["clean_values"])
    assert np.array_equal(state["clean_shap_importance"], runtime["clean_shap"])
    assert np.array_equal(state["clean_lime_importance"], runtime["clean_lime"])

    completed = np.asarray(state["completed"], dtype=bool)
    assert completed.shape == (RQ5D_REFERENCE_ROWS,)
    if completed.any():
        finite_dynamic_vectors = [
            name
            for name in RQ5D_DYNAMIC_FLOAT_VECTORS
            if name not in {"shap_spearman", "lime_spearman"}
        ]
        for name in [
            "adversarial_values",
            "finite_difference_gradient",
            "clean_probabilities",
            "adversarial_probabilities",
            "adversarial_shap_importance",
            "adversarial_lime_importance",
        ] + finite_dynamic_vectors:
            assert np.isfinite(state[name][completed]).all(), name
        assert np.all(state["clean_predictions"][completed] >= 0)
        assert np.all(state["adversarial_predictions"][completed] >= 0)
        assert np.all(state["attack_target_classes"][completed] >= 0)
        assert np.all(state["shap_spearman_status"][completed] != "")
        assert np.all(state["lime_spearman_status"][completed] != "")
        assert np.all(state["shap_raw_signature"][completed] != "")

        for method in ["shap", "lime"]:
            values = state[f"{method}_spearman"][completed]
            statuses = state[f"{method}_spearman_status"][completed]
            defined = np.isin(
                statuses,
                ["standard", "joint_constant_exact_agreement"],
            )
            undefined = np.char.startswith(statuses, "undefined")
            assert np.all(defined | undefined)
            assert np.isfinite(values[defined]).all()
            assert np.isnan(values[undefined]).all()

        # The attack is formed in float64 and persisted as float32.  Recreate
        # that exact cast instead of using a fixed absolute tolerance: large
        # standardized outliers can have a float32 ULP above 2e-7.
        expected_adversarial = (
            state["clean_values"][completed].astype(np.float64)
            + float(epsilon)
            * state["attack_direction"][completed].astype(np.float64)
        ).astype(np.float32)
        assert np.array_equal(
            state["adversarial_values"][completed],
            expected_adversarial,
        )
        if runtime["categorical_indices"].size:
            assert np.array_equal(
                state["adversarial_values"][completed][:, runtime["categorical_indices"]],
                state["clean_values"][completed][:, runtime["categorical_indices"]],
            )


def rq5d_load_state(paths, runtime, epsilon):
    checkpoint_exists = paths["checkpoint"].exists()
    metadata_exists = paths["metadata"].exists()
    assert checkpoint_exists == metadata_exists, {
        "checkpoint": checkpoint_exists,
        "metadata": metadata_exists,
        "root": str(paths["root"]),
    }
    if not checkpoint_exists:
        return None, [], None
    with paths["checkpoint"].open("rb") as handle:
        with np.load(handle, allow_pickle=False) as saved:
            state = {name: saved[name].copy() for name in saved.files}
    with paths["metadata"].open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    assert metadata["checkpoint_sha256"] == rq5d_file_sha256(paths["checkpoint"])
    assert metadata["rq5_protocol_sha256"] == RQ5D_EXPECTED_PROTOCOL_SHA256
    rq5d_validate_state(state, runtime, epsilon)
    return state, list(metadata.get("warning_records", [])), metadata


def rq5d_save_state(paths, state, runtime, warning_records):
    rq5d_validate_state(state, runtime, float(state["epsilon"].item()))
    rq5d_atomic_npz(paths["checkpoint"], state)
    checkpoint_sha256 = rq5d_file_sha256(paths["checkpoint"])
    completed_rows = int(np.asarray(state["completed"], dtype=np.uint8).sum())
    metadata = {
        "schema_version": 1,
        "analysis": "rq5_adversarial_explanation_stability",
        "status": "complete" if completed_rows == RQ5D_REFERENCE_ROWS else "partial",
        "dataset": runtime["dataset"],
        "model": runtime["model_name"],
        "family": "classical",
        "epsilon": float(state["epsilon"].item()),
        "reference_rows": RQ5D_REFERENCE_ROWS,
        "completed_rows": completed_rows,
        "remaining_rows": RQ5D_REFERENCE_ROWS - completed_rows,
        "feature_count": runtime["feature_count"],
        "class_count": runtime["class_count"],
        "lime_num_samples": RQ5D_LIME_NUM_SAMPLES,
        "warning_count": int(state["warning_counts"].sum()),
        "warning_records": warning_records,
        "elapsed_seconds": float(
            np.nansum(state["attack_elapsed_seconds"])
            + np.nansum(state["shap_elapsed_seconds"])
            + np.nansum(state["lime_elapsed_seconds"])
        ),
        "rq5_protocol_sha256": RQ5D_EXPECTED_PROTOCOL_SHA256,
        "rq5_registry_sha256": RQ5D_EXPECTED_REGISTRY_SHA256,
        "source_hashes": runtime["source_hashes"],
        "checkpoint_sha256": checkpoint_sha256,
    }
    rq5d_atomic_json(paths["metadata"], metadata)
    return metadata


# -----------------------------------------------------------------------------
# Public resumable driver
# -----------------------------------------------------------------------------

def compute_or_load_rq5_classical(
    dataset,
    model_name,
    epsilon,
    target_completed_rows=RQ5D_REFERENCE_ROWS,
):
    assert dataset in {"edgeiiot", "cicids2017"}
    assert model_name in RQ5D_CLASSICAL_MODELS
    epsilon_matches = [
        value for value in RQ5D_EPSILONS if np.isclose(epsilon, value, rtol=0.0, atol=1e-12)
    ]
    assert len(epsilon_matches) == 1
    epsilon = float(epsilon_matches[0])
    target_completed_rows = int(target_completed_rows)
    assert 0 <= target_completed_rows <= RQ5D_REFERENCE_ROWS

    runtime = rq5d_get_runtime(dataset, model_name)
    paths = rq5d_output_paths(dataset, model_name, epsilon)
    loaded_state, warning_records, metadata = rq5d_load_state(
        paths, runtime, epsilon
    )
    state = loaded_state if loaded_state is not None else rq5d_new_state(runtime, epsilon)
    completed_before = int(state["completed"].sum())
    rows_needed = max(0, target_completed_rows - completed_before)
    incomplete = np.flatnonzero(state["completed"] == 0)[:rows_needed]

    if incomplete.size == 0:
        status = "loaded" if completed_before == RQ5D_REFERENCE_ROWS else "partial_loaded"
        return {
            "status": status,
            "paths": paths,
            "state": state,
            "metadata": metadata,
        }

    print(
        f"BASLIYOR {dataset} {model_name} epsilon={epsilon:.2f}: "
        f"{completed_before}/{RQ5D_REFERENCE_ROWS}"
    )
    metadata = None
    for reference_position in incomplete:
        reference_position = int(reference_position)
        clean_row = runtime["clean_values"][reference_position]
        true_class = int(runtime["reference_classes"][reference_position])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = time.perf_counter()
            attack = rq5d_classical_attack_row(runtime, clean_row, epsilon)
            attack_elapsed = time.perf_counter() - start

            start = time.perf_counter()
            shap_values, raw_signature = rq5d_explain_classical_shap(
                runtime,
                attack["adversarial"][None, :],
            )
            shap_elapsed = time.perf_counter() - start

            start = time.perf_counter()
            lime_values = rq5d_explain_lime(
                explainer=runtime["lime_explainer"],
                instance=attack["adversarial"],
                predict_proba=runtime["predict_proba"],
                class_count=runtime["class_count"],
                feature_count=runtime["feature_count"],
                random_seed=int(state["lime_random_seeds"][reference_position]),
            )
            lime_elapsed = time.perf_counter() - start

        shap_values = shap_values[0]
        shap_spearman, shap_status = rq5d_extended_spearman(
            runtime["clean_shap"][reference_position], shap_values
        )
        lime_spearman, lime_status = rq5d_extended_spearman(
            runtime["clean_lime"][reference_position], lime_values
        )
        clean_prediction = int(np.argmax(attack["clean_probabilities"]))
        adversarial_prediction = int(np.argmax(attack["adversarial_probabilities"]))
        target_class = int(attack["target_class"])

        state["adversarial_values"][reference_position] = attack["adversarial"]
        state["finite_difference_gradient"][reference_position] = attack["gradient"]
        state["attack_direction"][reference_position] = attack["direction"]
        state["clean_probabilities"][reference_position] = attack["clean_probabilities"]
        state["adversarial_probabilities"][reference_position] = attack["adversarial_probabilities"]
        state["clean_predictions"][reference_position] = clean_prediction
        state["adversarial_predictions"][reference_position] = adversarial_prediction
        state["attack_target_classes"][reference_position] = target_class
        state["prediction_changed"][reference_position] = int(
            clean_prediction != adversarial_prediction
        )
        state["clean_correct"][reference_position] = int(clean_prediction == true_class)
        state["adversarial_correct"][reference_position] = int(
            adversarial_prediction == true_class
        )
        state["attack_loss_clean"][reference_position] = attack["clean_loss"]
        state["attack_loss_adversarial"][reference_position] = attack["adversarial_loss"]
        state["attack_loss_delta"][reference_position] = attack["loss_delta"]
        state["target_probability_drop"][reference_position] = float(
            attack["clean_probabilities"][target_class]
            - attack["adversarial_probabilities"][target_class]
        )
        state["adversarial_shap_importance"][reference_position] = shap_values
        state["adversarial_lime_importance"][reference_position] = lime_values
        state["shap_spearman"][reference_position] = shap_spearman
        state["lime_spearman"][reference_position] = lime_spearman
        state["shap_spearman_status"][reference_position] = shap_status
        state["lime_spearman_status"][reference_position] = lime_status
        state["shap_jaccard_5"][reference_position] = rq5d_jaccard(
            runtime["clean_shap"][reference_position], shap_values, 5
        )
        state["shap_jaccard_10"][reference_position] = rq5d_jaccard(
            runtime["clean_shap"][reference_position], shap_values, 10
        )
        state["lime_jaccard_5"][reference_position] = rq5d_jaccard(
            runtime["clean_lime"][reference_position], lime_values, 5
        )
        state["lime_jaccard_10"][reference_position] = rq5d_jaccard(
            runtime["clean_lime"][reference_position], lime_values, 10
        )
        state["shap_raw_signature"][reference_position] = raw_signature
        state["attack_elapsed_seconds"][reference_position] = attack_elapsed
        state["shap_elapsed_seconds"][reference_position] = shap_elapsed
        state["lime_elapsed_seconds"][reference_position] = lime_elapsed
        state["warning_counts"][reference_position] = len(caught)

        for warning_item in caught:
            warning_records.append(
                {
                    "reference_position": reference_position,
                    "category": warning_item.category.__name__,
                    "message": str(warning_item.message),
                }
            )

        state["completed"][reference_position] = 1
        metadata = rq5d_save_state(paths, state, runtime, warning_records)
        completed_now = int(state["completed"].sum())
        if completed_now <= 2 or completed_now % 10 == 0 or completed_now == target_completed_rows:
            print(
                f"KAYDEDILDI {dataset} {model_name} epsilon={epsilon:.2f}: "
                f"{completed_now}/{RQ5D_REFERENCE_ROWS}"
            )

    status = (
        "saved" if int(state["completed"].sum()) == RQ5D_REFERENCE_ROWS
        else "partial_saved"
    )
    gc.collect()
    return {
        "status": status,
        "paths": paths,
        "state": state,
        "metadata": metadata,
    }


# -----------------------------------------------------------------------------
# Edge-IIoT DT, epsilon=0.01, two-row resumability preflight
# -----------------------------------------------------------------------------

rq5d_preflight_start = time.perf_counter()
rq5d_first = compute_or_load_rq5_classical(
    dataset="edgeiiot",
    model_name="DT",
    epsilon=0.01,
    target_completed_rows=2,
)
rq5d_first_sha256 = rq5d_file_sha256(rq5d_first["paths"]["checkpoint"])

rq5d_second = compute_or_load_rq5_classical(
    dataset="edgeiiot",
    model_name="DT",
    epsilon=0.01,
    target_completed_rows=2,
)
rq5d_second_sha256 = rq5d_file_sha256(rq5d_second["paths"]["checkpoint"])
rq5d_state = rq5d_second["state"]
rq5d_completed = np.asarray(rq5d_state["completed"], dtype=bool)
rq5d_runtime = rq5d_get_runtime("edgeiiot", "DT")
rq5d_delta = (
    rq5d_state["adversarial_values"][rq5d_completed].astype(np.float64)
    - rq5d_state["clean_values"][rq5d_completed].astype(np.float64)
)
rq5d_continuous = rq5d_runtime["continuous_indices"]
rq5d_categorical = rq5d_runtime["categorical_indices"]
rq5d_linf = float(np.max(np.abs(rq5d_delta[:, rq5d_continuous])))
rq5d_categorical_difference = (
    float(np.max(np.abs(rq5d_delta[:, rq5d_categorical])))
    if rq5d_categorical.size
    else 0.0
)
rq5d_positions = np.flatnonzero(rq5d_completed)[:2]
rq5d_summary = pd.DataFrame(
    {
        "row": rq5d_positions,
        "original_reference_position": rq5d_state["reference_positions"][rq5d_positions],
        "attack_target": rq5d_state["attack_target_classes"][rq5d_positions],
        "prediction_changed": rq5d_state["prediction_changed"][rq5d_positions],
        "attack_loss_delta": rq5d_state["attack_loss_delta"][rq5d_positions],
        "target_probability_drop": rq5d_state["target_probability_drop"][rq5d_positions],
        "shap_spearman": rq5d_state["shap_spearman"][rq5d_positions],
        "lime_spearman": rq5d_state["lime_spearman"][rq5d_positions],
        "shap_jaccard_5": rq5d_state["shap_jaccard_5"][rq5d_positions],
        "lime_jaccard_5": rq5d_state["lime_jaccard_5"][rq5d_positions],
    }
)
rq5d_temporary_files = list(RQ5D_ROOT.rglob("*.tmp"))

print("\nEDGE-IIoT DT RQ5 ADVERSARIAL XAI ON KOSUSU")
print("Ilk cagri:", rq5d_first["status"])
print("Ikinci cagri:", rq5d_second["status"])
print("Tamamlanan satir:", int(rq5d_completed.sum()))
print("Kalan satir:", RQ5D_REFERENCE_ROWS - int(rq5d_completed.sum()))
print("Checkpoint degismedi:", rq5d_first_sha256 == rq5d_second_sha256)
print("Continuous L-inf maksimum:", rq5d_linf)
print("Kategorik maksimum fark:", rq5d_categorical_difference)
print("SHAP sekli:", rq5d_state["adversarial_shap_importance"].shape)
print("LIME sekli:", rq5d_state["adversarial_lime_importance"].shape)
print("Sonlu SHAP Spearman:", int(np.isfinite(rq5d_state["shap_spearman"][rq5d_completed]).sum()))
print("Sonlu LIME Spearman:", int(np.isfinite(rq5d_state["lime_spearman"][rq5d_completed]).sum()))
print("Toplam uyari:", int(rq5d_state["warning_counts"].sum()))
print("Duvar suresi (saniye):", round(time.perf_counter() - rq5d_preflight_start, 3))
print("Checkpoint SHA256:", rq5d_second_sha256)
print("Gecici dosya:", len(rq5d_temporary_files))
display(rq5d_summary)

assert rq5d_second["status"] in {"partial_loaded", "loaded"}
assert int(rq5d_completed.sum()) >= 2
assert rq5d_first_sha256 == rq5d_second_sha256
assert rq5d_linf <= 0.01 + 2e-7
assert rq5d_categorical_difference == 0.0
assert int(rq5d_state["warning_counts"].sum()) == 0
assert len(rq5d_temporary_files) == 0
assert rq5d_state["adversarial_shap_importance"].shape == (200, 60)
assert rq5d_state["adversarial_lime_importance"].shape == (200, 60)

print(
    "\nRQ5 klasik surucu, adversarial SHAP/LIME ve satir-duzeyi "
    "devam ettirme on kosusu basariyla gecti."
)
