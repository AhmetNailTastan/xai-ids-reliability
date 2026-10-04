"""RQ5 neural adversarial-XAI checkpoint driver and DNN preflight.

Run in the active notebook after the classical driver:
    %run -i notebooks/rq5_neural_driver_preflight.py
"""

from __future__ import annotations

import gc
import json
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F

from IPython.display import display


# -----------------------------------------------------------------------------
# Preconditions
# -----------------------------------------------------------------------------

RQ5N_REQUIRED = [
    "LIME_DATASETS",
    "RQ5D_REGISTRY",
    "RQ5D_MAIN_SHAP_REGISTRY",
    "RQ5D_BACKGROUND_ROOT",
    "RQ5D_PROJECT_ROOT",
    "RQ5D_ROOT",
    "RQ5D_REFERENCE_ROWS",
    "RQ5D_EPSILONS",
    "RQ5D_LIME_NUM_SAMPLES",
    "RQ5D_LIME_ROW_SEED_BASE",
    "RQ5D_EXPECTED_PROTOCOL_SHA256",
    "RQ5D_EXPECTED_REGISTRY_SHA256",
    "RQ5D_EXPLAINER_CACHE",
    "rq5d_build_lime_explainer",
    "rq5d_explain_lime",
    "rq5d_extended_spearman",
    "rq5d_jaccard",
    "rq5d_normalize_multiclass_shap",
    "rq5d_raw_signature",
    "rq5d_file_sha256",
    "rq5d_project_path",
    "rq5d_output_paths",
    "rq5d_atomic_npz",
    "rq5d_atomic_json",
    "RQ5D_DYNAMIC_FLOAT_VECTORS",
]

rq5n_missing = [name for name in RQ5N_REQUIRED if name not in globals()]
print("Eksik Python nesnesi:", rq5n_missing)
assert not rq5n_missing, (
    "Once rq5_classical_driver_preflight.py dosyasini %run -i ile calistirin."
)

RQ5N_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RQ5N_MODELS = {"DNN", "LSTM"}
RQ5N_SHAP_NSAMPLES = {"DNN": 200, "LSTM": 800}
RQ5N_SHAP_SEED = 0
RQ5N_RUNTIME_CACHE = globals().get("RQ5N_RUNTIME_CACHE", {})


# -----------------------------------------------------------------------------
# Exact checkpoint architectures
# -----------------------------------------------------------------------------

class RQ5N_DNN(nn.Module):
    def __init__(self, input_dim, num_classes, dropout=0.3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, values):
        return self.network(values)


class RQ5N_LSTM(nn.Module):
    def __init__(
        self,
        input_dim,
        num_classes,
        hidden=128,
        n_layers=2,
        dropout=0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, values):
        sequence = values.unsqueeze(-1)
        _, (hidden_state, _) = self.lstm(sequence)
        return self.classifier(hidden_state[-1])


def rq5n_build_model(model_name, input_dim, num_classes):
    if model_name == "DNN":
        return RQ5N_DNN(input_dim, num_classes)
    if model_name == "LSTM":
        return RQ5N_LSTM(input_dim, num_classes)
    raise ValueError(model_name)


# -----------------------------------------------------------------------------
# Runtime and immutable sources
# -----------------------------------------------------------------------------

def rq5n_registry_row(dataset, model_name):
    match = RQ5D_REGISTRY.loc[
        (RQ5D_REGISTRY["dataset"] == dataset)
        & (RQ5D_REGISTRY["model"] == model_name)
    ]
    assert len(match) == 1
    return match.iloc[0]


def rq5n_get_runtime(dataset, model_name):
    key = (dataset, model_name)
    if key in RQ5N_RUNTIME_CACHE:
        return RQ5N_RUNTIME_CACHE[key]

    assert model_name in RQ5N_MODELS
    row = rq5n_registry_row(dataset, model_name)
    assert row["family"] == "neural"

    source_paths = {
        "attack_plan": rq5d_project_path(row["attack_plan_path"]),
        "model": rq5d_project_path(row["model_path"]),
        "clean_shap": rq5d_project_path(row["shap_checkpoint_path"]),
        "clean_lime": rq5d_project_path(row["lime_checkpoint_path"]),
    }
    source_hashes = {
        "attack_plan": str(row["attack_plan_sha256"]),
        "model": str(row["model_sha256"]),
        "clean_shap": str(row["shap_checkpoint_sha256"]),
        "clean_lime": str(row["lime_checkpoint_sha256"]),
    }
    for name, path in source_paths.items():
        assert path.exists(), (name, path)
        assert rq5d_file_sha256(path) == source_hashes[name], name

    with np.load(source_paths["attack_plan"], allow_pickle=False) as saved:
        plan = {name: saved[name].copy() for name in saved.files}

    feature_names = np.asarray(plan["feature_names"], dtype=str)
    reference_positions = np.asarray(plan["reference_positions"], dtype=np.int64)
    reference_indices = np.asarray(plan["reference_indices"], dtype=np.int64)
    reference_classes = np.asarray(plan["reference_classes"], dtype=np.int64)
    clean_values = np.asarray(plan["clean_classical"], dtype=np.float32)
    clean_neural = np.asarray(plan["clean_neural"], dtype=np.float32)
    continuous_indices = np.asarray(plan["continuous_indices"], dtype=np.int64)
    categorical_indices = np.asarray(plan["categorical_indices"], dtype=np.int64)
    feature_count = len(feature_names)
    assert clean_values.shape == (RQ5D_REFERENCE_ROWS, feature_count)
    assert clean_neural.shape == clean_values.shape

    lime_data = LIME_DATASETS[dataset]
    class_count = len(lime_data["class_names"])
    assert np.array_equal(
        np.asarray(lime_data["feature_names"], dtype=str), feature_names
    )
    assert np.array_equal(
        np.asarray(lime_data["reference_indices"], dtype=np.int64)[reference_positions],
        reference_indices,
    )
    assert np.array_equal(
        np.asarray(lime_data["reference_classes"], dtype=np.int64)[reference_positions],
        reference_classes,
    )
    assert np.array_equal(
        np.asarray(lime_data["X_reference"], dtype=np.float32)[reference_positions],
        clean_values,
    )

    scaler = lime_data["neural_scaler"]
    scaler_path = Path(lime_data["neural_scaler_path"])
    source_paths["neural_scaler"] = scaler_path
    source_hashes["neural_scaler"] = str(lime_data["neural_scaler_sha256"])
    assert rq5d_file_sha256(scaler_path) == source_hashes["neural_scaler"]
    rebuilt_clean_neural = scaler.transform(
        clean_values.astype(np.float64)
    ).astype(np.float32)
    assert np.allclose(
        rebuilt_clean_neural,
        clean_neural,
        rtol=1e-6,
        atol=1e-6,
    )

    checkpoint = torch.load(
        source_paths["model"],
        map_location="cpu",
        weights_only=False,
    )
    assert checkpoint["dataset"] == dataset
    assert checkpoint["model"] == model_name
    assert int(checkpoint["protocol_version"]) == 2
    assert int(checkpoint["num_classes"]) == class_count
    assert np.array_equal(
        np.asarray(checkpoint["selected_feature_names"], dtype=str),
        feature_names,
    )
    model = rq5n_build_model(
        model_name,
        int(checkpoint["input_dim"]),
        class_count,
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model = model.to(RQ5N_DEVICE)
    model.eval()

    with np.load(source_paths["clean_shap"], allow_pickle=False) as saved:
        assert np.array_equal(
            np.asarray(saved["local_feature_names"], dtype=str), feature_names
        )
        assert np.array_equal(
            np.asarray(saved["absolute_indices"], dtype=np.int64)[reference_positions],
            reference_indices,
        )
        clean_shap = np.asarray(saved["local_shap"], dtype=np.float32)[reference_positions]

    with np.load(source_paths["clean_lime"], allow_pickle=False) as saved:
        assert np.all(np.asarray(saved["completed"], dtype=np.uint8) == 1)
        assert int(saved["num_samples"].item()) == RQ5D_LIME_NUM_SAMPLES
        assert np.array_equal(
            np.asarray(saved["feature_names"], dtype=str), feature_names
        )
        assert np.array_equal(
            np.asarray(saved["reference_indices"], dtype=np.int64)[reference_positions],
            reference_indices,
        )
        assert np.array_equal(
            np.asarray(saved["random_seeds"], dtype=np.int64)[reference_positions],
            RQ5D_LIME_ROW_SEED_BASE + reference_positions,
        )
        clean_lime = np.asarray(saved["importance"], dtype=np.float32)[reference_positions]

    background_path = (
        RQ5D_BACKGROUND_ROOT
        / dataset
        / "seed_00"
        / "fold_00"
        / "background_matrices.npz"
    )
    shap_match = RQ5D_MAIN_SHAP_REGISTRY.loc[
        (RQ5D_MAIN_SHAP_REGISTRY["dataset"] == dataset)
        & (RQ5D_MAIN_SHAP_REGISTRY["model"] == model_name)
    ]
    assert len(shap_match) == 1
    source_paths["background"] = background_path
    source_hashes["background"] = str(
        shap_match.iloc[0]["background_transform_sha256"]
    )
    assert rq5d_file_sha256(background_path) == source_hashes["background"]
    with np.load(background_path, allow_pickle=False) as saved:
        assert np.array_equal(
            np.asarray(saved["selected_feature_names"], dtype=str), feature_names
        )
        background_neural = np.asarray(saved["X_neural"], dtype=np.float32)
    assert background_neural.shape == (100, feature_count)

    def predict_proba(values):
        values = np.asarray(values, dtype=np.float64)
        scaled = scaler.transform(values).astype(np.float32)
        batch_size = 4096 if model_name == "DNN" else 128
        outputs = []
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(scaled), batch_size):
                stop = min(start + batch_size, len(scaled))
                tensor = torch.from_numpy(
                    np.ascontiguousarray(scaled[start:stop])
                ).to(RQ5N_DEVICE)
                outputs.append(
                    torch.softmax(model(tensor), dim=1).cpu().numpy()
                )
                del tensor
        probabilities = np.concatenate(outputs, axis=0).astype(np.float64)
        assert probabilities.shape == (len(values), class_count)
        assert np.isfinite(probabilities).all()
        assert np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-6, atol=1e-7)
        return probabilities

    if dataset not in RQ5D_EXPLAINER_CACHE:
        RQ5D_EXPLAINER_CACHE[dataset] = rq5d_build_lime_explainer(lime_data)

    runtime = {
        "dataset": dataset,
        "model_name": model_name,
        "model": model,
        "scaler": scaler,
        "predict_proba": predict_proba,
        "lime_explainer": RQ5D_EXPLAINER_CACHE[dataset],
        "class_count": class_count,
        "feature_count": feature_count,
        "feature_names": feature_names,
        "reference_positions": reference_positions,
        "reference_indices": reference_indices,
        "reference_classes": reference_classes,
        "clean_values": clean_values,
        "clean_neural_values": clean_neural,
        "continuous_indices": continuous_indices,
        "categorical_indices": categorical_indices,
        "clean_shap": clean_shap,
        "clean_lime": clean_lime,
        "background_neural": background_neural,
        "source_paths": source_paths,
        "source_hashes": source_hashes,
    }
    RQ5N_RUNTIME_CACHE[key] = runtime
    return runtime


# -----------------------------------------------------------------------------
# True autograd FGSM and neural SHAP
# -----------------------------------------------------------------------------

def rq5n_attack_row(runtime, clean_row, epsilon):
    model = runtime["model"]
    scaler = runtime["scaler"]
    continuous = runtime["continuous_indices"]
    categorical = runtime["categorical_indices"]
    clean_row = np.asarray(clean_row, dtype=np.float32)

    mean = torch.as_tensor(
        np.asarray(scaler.mean_, dtype=np.float32),
        device=RQ5N_DEVICE,
    )
    scale = torch.as_tensor(
        np.asarray(scaler.scale_, dtype=np.float32),
        device=RQ5N_DEVICE,
    )
    classical = torch.tensor(
        clean_row[None, :],
        dtype=torch.float32,
        device=RQ5N_DEVICE,
        requires_grad=True,
    )
    model.zero_grad(set_to_none=True)
    model.eval()
    previous_cudnn = torch.backends.cudnn.enabled
    try:
        # cuDNN RNN backward rejects eval-mode LSTMs; the native backend does not.
        if runtime["model_name"] == "LSTM":
            torch.backends.cudnn.enabled = False
        neural = (classical - mean) / scale
        logits = model(neural)
        target = torch.argmax(logits.detach(), dim=1)
        loss = F.cross_entropy(logits, target)
        loss.backward()
        gradient = (
            classical.grad.detach()[0].cpu().numpy().astype(np.float32)
        )
        clean_probabilities = (
            torch.softmax(logits.detach(), dim=1)[0]
            .cpu()
            .numpy()
        )
        target_class = int(target.item())
    finally:
        torch.backends.cudnn.enabled = previous_cudnn
    direction = np.zeros(runtime["feature_count"], dtype=np.int8)
    direction[continuous] = np.sign(gradient[continuous]).astype(np.int8)

    adversarial = (
        clean_row
        + np.float32(epsilon) * direction.astype(np.float32)
    ).astype(np.float32)
    if categorical.size:
        assert np.array_equal(adversarial[categorical], clean_row[categorical])
    adversarial_neural = scaler.transform(
        adversarial[None, :].astype(np.float64)
    ).astype(np.float32)[0]

    adversarial_probabilities = runtime["predict_proba"](
        adversarial[None, :]
    )[0].astype(np.float32)
    clean_loss = -np.log(np.clip(clean_probabilities[target_class], 1e-12, 1.0))
    adversarial_loss = -np.log(
        np.clip(adversarial_probabilities[target_class], 1e-12, 1.0)
    )

    del mean, scale, classical, neural, logits, target, loss
    return {
        "adversarial": adversarial,
        "adversarial_neural": adversarial_neural,
        "gradient": gradient,
        "direction": direction,
        "target_class": target_class,
        "clean_probabilities": clean_probabilities.astype(np.float32),
        "adversarial_probabilities": adversarial_probabilities,
        "clean_loss": float(clean_loss),
        "adversarial_loss": float(adversarial_loss),
        "loss_delta": float(adversarial_loss - clean_loss),
    }


def rq5n_explain_shap(runtime, adversarial_neural):
    model = runtime["model"]
    model_name = runtime["model_name"]
    model.eval()
    explain_tensor = torch.from_numpy(
        np.asarray(adversarial_neural, dtype=np.float32)[None, :]
    ).to(RQ5N_DEVICE)
    background_tensor = torch.from_numpy(
        np.asarray(runtime["background_neural"], dtype=np.float32)
    ).to(RQ5N_DEVICE)
    numpy_state = np.random.get_state()
    previous_cudnn = torch.backends.cudnn.enabled
    try:
        np.random.seed(RQ5N_SHAP_SEED)
        torch.manual_seed(RQ5N_SHAP_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(RQ5N_SHAP_SEED)
        if model_name == "LSTM":
            torch.backends.cudnn.enabled = False
        explainer = shap.GradientExplainer(model, background_tensor)
        raw = explainer.shap_values(
            explain_tensor,
            nsamples=RQ5N_SHAP_NSAMPLES[model_name],
            rseed=RQ5N_SHAP_SEED,
        )
    finally:
        torch.backends.cudnn.enabled = previous_cudnn
        np.random.set_state(numpy_state)
    normalized = rq5d_normalize_multiclass_shap(
        raw,
        n_samples=1,
        n_features=runtime["feature_count"],
        n_classes=runtime["class_count"],
    )[0]
    signature = rq5d_raw_signature(raw)
    del explainer, raw, explain_tensor, background_tensor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return normalized, signature


# -----------------------------------------------------------------------------
# Neural checkpoint state
# -----------------------------------------------------------------------------

def rq5n_new_state(runtime, epsilon):
    rows = RQ5D_REFERENCE_ROWS
    features = runtime["feature_count"]
    classes = runtime["class_count"]
    state = {
        "schema_version": np.asarray(1, dtype=np.int64),
        "dataset": np.asarray(runtime["dataset"]),
        "model": np.asarray(runtime["model_name"]),
        "family": np.asarray("neural"),
        "epsilon": np.asarray(float(epsilon), dtype=np.float64),
        "rq5_protocol_sha256": np.asarray(RQ5D_EXPECTED_PROTOCOL_SHA256),
        "rq5_registry_sha256": np.asarray(RQ5D_EXPECTED_REGISTRY_SHA256),
        "attack_plan_sha256": np.asarray(runtime["source_hashes"]["attack_plan"]),
        "model_sha256": np.asarray(runtime["source_hashes"]["model"]),
        "clean_shap_sha256": np.asarray(runtime["source_hashes"]["clean_shap"]),
        "clean_lime_sha256": np.asarray(runtime["source_hashes"]["clean_lime"]),
        "background_sha256": np.asarray(runtime["source_hashes"]["background"]),
        "neural_scaler_sha256": np.asarray(runtime["source_hashes"]["neural_scaler"]),
        "lime_num_samples": np.asarray(RQ5D_LIME_NUM_SAMPLES, dtype=np.int64),
        "shap_nsamples": np.asarray(
            RQ5N_SHAP_NSAMPLES[runtime["model_name"]], dtype=np.int64
        ),
        "feature_names": runtime["feature_names"].copy(),
        "reference_positions": runtime["reference_positions"].copy(),
        "reference_indices": runtime["reference_indices"].copy(),
        "reference_classes": runtime["reference_classes"].copy(),
        "continuous_indices": runtime["continuous_indices"].copy(),
        "categorical_indices": runtime["categorical_indices"].copy(),
        "clean_values": runtime["clean_values"].copy(),
        "clean_neural_values": runtime["clean_neural_values"].copy(),
        "clean_shap_importance": runtime["clean_shap"].copy(),
        "clean_lime_importance": runtime["clean_lime"].copy(),
        "adversarial_values": np.full((rows, features), np.nan, dtype=np.float32),
        "adversarial_neural_values": np.full((rows, features), np.nan, dtype=np.float32),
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


def rq5n_validate_state(state, runtime, epsilon):
    assert str(state["dataset"].item()) == runtime["dataset"]
    assert str(state["model"].item()) == runtime["model_name"]
    assert str(state["family"].item()) == "neural"
    assert float(state["epsilon"].item()) == float(epsilon)
    assert str(state["rq5_protocol_sha256"].item()) == RQ5D_EXPECTED_PROTOCOL_SHA256
    assert str(state["rq5_registry_sha256"].item()) == RQ5D_EXPECTED_REGISTRY_SHA256
    for state_name, source_name in [
        ("attack_plan_sha256", "attack_plan"),
        ("model_sha256", "model"),
        ("clean_shap_sha256", "clean_shap"),
        ("clean_lime_sha256", "clean_lime"),
        ("background_sha256", "background"),
        ("neural_scaler_sha256", "neural_scaler"),
    ]:
        assert str(state[state_name].item()) == runtime["source_hashes"][source_name]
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
    assert np.array_equal(state["clean_neural_values"], runtime["clean_neural_values"])
    assert np.array_equal(state["clean_shap_importance"], runtime["clean_shap"])
    assert np.array_equal(state["clean_lime_importance"], runtime["clean_lime"])

    completed = np.asarray(state["completed"], dtype=bool)
    if not completed.any():
        return
    finite_dynamic = [
        name
        for name in RQ5D_DYNAMIC_FLOAT_VECTORS
        if name not in {"shap_spearman", "lime_spearman"}
    ]
    for name in [
        "adversarial_values",
        "adversarial_neural_values",
        "finite_difference_gradient",
        "clean_probabilities",
        "adversarial_probabilities",
        "adversarial_shap_importance",
        "adversarial_lime_importance",
    ] + finite_dynamic:
        assert np.isfinite(state[name][completed]).all(), name
    for method in ["shap", "lime"]:
        values = state[f"{method}_spearman"][completed]
        statuses = state[f"{method}_spearman_status"][completed]
        defined = np.isin(
            statuses, ["standard", "joint_constant_exact_agreement"]
        )
        undefined = np.char.startswith(statuses, "undefined")
        assert np.all(defined | undefined)
        assert np.isfinite(values[defined]).all()
        assert np.isnan(values[undefined]).all()
    expected_adversarial = (
        state["clean_values"][completed]
        + np.float32(epsilon)
        * state["attack_direction"][completed].astype(np.float32)
    ).astype(np.float32)
    assert np.array_equal(
        state["adversarial_values"][completed], expected_adversarial
    )
    expected_neural = runtime["scaler"].transform(
        expected_adversarial.astype(np.float64)
    ).astype(np.float32)
    assert np.array_equal(
        state["adversarial_neural_values"][completed], expected_neural
    )
    if runtime["categorical_indices"].size:
        assert np.array_equal(
            state["adversarial_values"][completed][
                :, runtime["categorical_indices"]
            ],
            state["clean_values"][completed][
                :, runtime["categorical_indices"]
            ],
        )


def rq5n_load_state(paths, runtime, epsilon):
    checkpoint_exists = paths["checkpoint"].exists()
    metadata_exists = paths["metadata"].exists()
    assert checkpoint_exists == metadata_exists
    if not checkpoint_exists:
        return None, [], None
    with np.load(paths["checkpoint"], allow_pickle=False) as saved:
        state = {name: saved[name].copy() for name in saved.files}
    with paths["metadata"].open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    assert metadata["checkpoint_sha256"] == rq5d_file_sha256(paths["checkpoint"])
    rq5n_validate_state(state, runtime, epsilon)
    return state, list(metadata.get("warning_records", [])), metadata


def rq5n_save_state(paths, state, runtime, warning_records):
    epsilon = float(state["epsilon"].item())
    rq5n_validate_state(state, runtime, epsilon)
    rq5d_atomic_npz(paths["checkpoint"], state)
    checkpoint_sha256 = rq5d_file_sha256(paths["checkpoint"])
    completed_rows = int(state["completed"].sum())
    metadata = {
        "schema_version": 1,
        "analysis": "rq5_adversarial_explanation_stability",
        "status": "complete" if completed_rows == RQ5D_REFERENCE_ROWS else "partial",
        "dataset": runtime["dataset"],
        "model": runtime["model_name"],
        "family": "neural",
        "epsilon": epsilon,
        "reference_rows": RQ5D_REFERENCE_ROWS,
        "completed_rows": completed_rows,
        "remaining_rows": RQ5D_REFERENCE_ROWS - completed_rows,
        "feature_count": runtime["feature_count"],
        "class_count": runtime["class_count"],
        "lime_num_samples": RQ5D_LIME_NUM_SAMPLES,
        "shap_nsamples": RQ5N_SHAP_NSAMPLES[runtime["model_name"]],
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
# Public resumable neural driver
# -----------------------------------------------------------------------------

def compute_or_load_rq5_neural(
    dataset,
    model_name,
    epsilon,
    target_completed_rows=RQ5D_REFERENCE_ROWS,
):
    assert dataset in {"edgeiiot", "cicids2017"}
    assert model_name in RQ5N_MODELS
    matches = [
        value
        for value in RQ5D_EPSILONS
        if np.isclose(epsilon, value, rtol=0.0, atol=1e-12)
    ]
    assert len(matches) == 1
    epsilon = float(matches[0])
    target_completed_rows = int(target_completed_rows)
    assert 0 <= target_completed_rows <= RQ5D_REFERENCE_ROWS

    runtime = rq5n_get_runtime(dataset, model_name)
    paths = rq5d_output_paths(dataset, model_name, epsilon)
    loaded, warning_records, metadata = rq5n_load_state(paths, runtime, epsilon)
    state = loaded if loaded is not None else rq5n_new_state(runtime, epsilon)
    completed_before = int(state["completed"].sum())
    rows_needed = max(0, target_completed_rows - completed_before)
    incomplete = np.flatnonzero(state["completed"] == 0)[:rows_needed]
    if incomplete.size == 0:
        status = "loaded" if completed_before == RQ5D_REFERENCE_ROWS else "partial_loaded"
        return {"status": status, "paths": paths, "state": state, "metadata": metadata}

    print(
        f"BASLIYOR {dataset} {model_name} epsilon={epsilon:.2f}: "
        f"{completed_before}/{RQ5D_REFERENCE_ROWS}"
    )
    for position in incomplete:
        position = int(position)
        clean_row = runtime["clean_values"][position]
        true_class = int(runtime["reference_classes"][position])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = time.perf_counter()
            attack = rq5n_attack_row(runtime, clean_row, epsilon)
            attack_elapsed = time.perf_counter() - start

            start = time.perf_counter()
            shap_values, signature = rq5n_explain_shap(
                runtime, attack["adversarial_neural"]
            )
            shap_elapsed = time.perf_counter() - start

            start = time.perf_counter()
            lime_values = rq5d_explain_lime(
                explainer=runtime["lime_explainer"],
                instance=attack["adversarial"],
                predict_proba=runtime["predict_proba"],
                class_count=runtime["class_count"],
                feature_count=runtime["feature_count"],
                random_seed=int(state["lime_random_seeds"][position]),
            )
            lime_elapsed = time.perf_counter() - start

        shap_spearman, shap_status = rq5d_extended_spearman(
            runtime["clean_shap"][position], shap_values
        )
        lime_spearman, lime_status = rq5d_extended_spearman(
            runtime["clean_lime"][position], lime_values
        )
        clean_prediction = int(np.argmax(attack["clean_probabilities"]))
        adversarial_prediction = int(np.argmax(attack["adversarial_probabilities"]))
        target_class = int(attack["target_class"])

        state["adversarial_values"][position] = attack["adversarial"]
        state["adversarial_neural_values"][position] = attack["adversarial_neural"]
        state["finite_difference_gradient"][position] = attack["gradient"]
        state["attack_direction"][position] = attack["direction"]
        state["clean_probabilities"][position] = attack["clean_probabilities"]
        state["adversarial_probabilities"][position] = attack["adversarial_probabilities"]
        state["clean_predictions"][position] = clean_prediction
        state["adversarial_predictions"][position] = adversarial_prediction
        state["attack_target_classes"][position] = target_class
        state["prediction_changed"][position] = int(clean_prediction != adversarial_prediction)
        state["clean_correct"][position] = int(clean_prediction == true_class)
        state["adversarial_correct"][position] = int(adversarial_prediction == true_class)
        state["attack_loss_clean"][position] = attack["clean_loss"]
        state["attack_loss_adversarial"][position] = attack["adversarial_loss"]
        state["attack_loss_delta"][position] = attack["loss_delta"]
        state["target_probability_drop"][position] = float(
            attack["clean_probabilities"][target_class]
            - attack["adversarial_probabilities"][target_class]
        )
        state["adversarial_shap_importance"][position] = shap_values
        state["adversarial_lime_importance"][position] = lime_values
        state["shap_spearman"][position] = shap_spearman
        state["lime_spearman"][position] = lime_spearman
        state["shap_spearman_status"][position] = shap_status
        state["lime_spearman_status"][position] = lime_status
        state["shap_jaccard_5"][position] = rq5d_jaccard(
            runtime["clean_shap"][position], shap_values, 5
        )
        state["shap_jaccard_10"][position] = rq5d_jaccard(
            runtime["clean_shap"][position], shap_values, 10
        )
        state["lime_jaccard_5"][position] = rq5d_jaccard(
            runtime["clean_lime"][position], lime_values, 5
        )
        state["lime_jaccard_10"][position] = rq5d_jaccard(
            runtime["clean_lime"][position], lime_values, 10
        )
        state["shap_raw_signature"][position] = signature
        state["attack_elapsed_seconds"][position] = attack_elapsed
        state["shap_elapsed_seconds"][position] = shap_elapsed
        state["lime_elapsed_seconds"][position] = lime_elapsed
        state["warning_counts"][position] = len(caught)
        for item in caught:
            warning_records.append(
                {
                    "reference_position": position,
                    "category": item.category.__name__,
                    "message": str(item.message),
                }
            )
        state["completed"][position] = 1
        metadata = rq5n_save_state(paths, state, runtime, warning_records)
        completed_now = int(state["completed"].sum())
        if completed_now <= 2 or completed_now % 10 == 0 or completed_now == target_completed_rows:
            print(
                f"KAYDEDILDI {dataset} {model_name} epsilon={epsilon:.2f}: "
                f"{completed_now}/{RQ5D_REFERENCE_ROWS}"
            )

    status = "saved" if int(state["completed"].sum()) == RQ5D_REFERENCE_ROWS else "partial_saved"
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"status": status, "paths": paths, "state": state, "metadata": metadata}


# -----------------------------------------------------------------------------
# Edge-IIoT DNN epsilon=0.01, two-row preflight
# -----------------------------------------------------------------------------

if torch.cuda.is_available():
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "Bos/toplam GPU bellegi (GB):",
        round(free_bytes / 1024**3, 2),
        "/",
        round(total_bytes / 1024**3, 2),
    )

rq5n_start = time.perf_counter()
rq5n_first = compute_or_load_rq5_neural(
    "edgeiiot", "DNN", 0.01, target_completed_rows=2
)
rq5n_first_hash = rq5d_file_sha256(rq5n_first["paths"]["checkpoint"])
rq5n_second = compute_or_load_rq5_neural(
    "edgeiiot", "DNN", 0.01, target_completed_rows=2
)
rq5n_second_hash = rq5d_file_sha256(rq5n_second["paths"]["checkpoint"])
rq5n_state = rq5n_second["state"]
rq5n_completed = np.asarray(rq5n_state["completed"], dtype=bool)
rq5n_runtime = rq5n_get_runtime("edgeiiot", "DNN")
rq5n_positions = np.flatnonzero(rq5n_completed)[:2]
rq5n_delta = (
    rq5n_state["adversarial_values"][rq5n_completed].astype(np.float64)
    - rq5n_state["clean_values"][rq5n_completed].astype(np.float64)
)
rq5n_cont = rq5n_runtime["continuous_indices"]
rq5n_cat = rq5n_runtime["categorical_indices"]
rq5n_linf = float(np.max(np.abs(rq5n_delta[:, rq5n_cont])))
rq5n_float32_tolerance = float(
    2.0 * np.finfo(np.float32).eps
)
rq5n_cat_diff = (
    float(np.max(np.abs(rq5n_delta[:, rq5n_cat]))) if rq5n_cat.size else 0.0
)
rq5n_summary = pd.DataFrame(
    {
        "row": rq5n_positions,
        "original_reference_position": rq5n_state["reference_positions"][rq5n_positions],
        "attack_target": rq5n_state["attack_target_classes"][rq5n_positions],
        "prediction_changed": rq5n_state["prediction_changed"][rq5n_positions],
        "attack_loss_delta": rq5n_state["attack_loss_delta"][rq5n_positions],
        "target_probability_drop": rq5n_state["target_probability_drop"][rq5n_positions],
        "shap_spearman": rq5n_state["shap_spearman"][rq5n_positions],
        "lime_spearman": rq5n_state["lime_spearman"][rq5n_positions],
        "shap_jaccard_5": rq5n_state["shap_jaccard_5"][rq5n_positions],
        "lime_jaccard_5": rq5n_state["lime_jaccard_5"][rq5n_positions],
    }
)
rq5n_temporary = list(RQ5D_ROOT.rglob("*.tmp"))

print("\nEDGE-IIoT DNN RQ5 NEURAL ADVERSARIAL XAI ON KOSUSU")
print("Ilk cagri:", rq5n_first["status"])
print("Ikinci cagri:", rq5n_second["status"])
print("Tamamlanan satir:", int(rq5n_completed.sum()))
print("Kalan satir:", RQ5D_REFERENCE_ROWS - int(rq5n_completed.sum()))
print("Checkpoint degismedi:", rq5n_first_hash == rq5n_second_hash)
print("Continuous L-inf maksimum:", rq5n_linf)
print("Float32 L-inf toleransi:", rq5n_float32_tolerance)
print("Kategorik maksimum fark:", rq5n_cat_diff)
print("SHAP sekli:", rq5n_state["adversarial_shap_importance"].shape)
print("LIME sekli:", rq5n_state["adversarial_lime_importance"].shape)
print("Sonlu SHAP Spearman:", int(np.isfinite(rq5n_state["shap_spearman"][rq5n_completed]).sum()))
print("Sonlu LIME Spearman:", int(np.isfinite(rq5n_state["lime_spearman"][rq5n_completed]).sum()))
print("Toplam uyari:", int(rq5n_state["warning_counts"].sum()))
print("Duvar suresi (saniye):", round(time.perf_counter() - rq5n_start, 3))
print("Checkpoint SHA256:", rq5n_second_hash)
print("cuDNN etkin:", torch.backends.cudnn.enabled)
print("Gecici dosya:", len(rq5n_temporary))
display(rq5n_summary)

assert rq5n_second["status"] in {"partial_loaded", "loaded"}
assert int(rq5n_completed.sum()) >= 2
assert rq5n_first_hash == rq5n_second_hash
assert rq5n_linf <= 0.01 + rq5n_float32_tolerance
assert rq5n_cat_diff == 0.0
assert int(rq5n_state["warning_counts"].sum()) == 0
assert len(rq5n_temporary) == 0
assert torch.backends.cudnn.enabled

print(
    "\nRQ5 neural true-FGSM, adversarial SHAP/LIME ve satir-duzeyi "
    "devam ettirme on kosusu basariyla gecti."
)
