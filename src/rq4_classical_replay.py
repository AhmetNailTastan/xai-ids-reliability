"""Recompute RQ4 classical deletion curves from locked input arrays.

The historical notebook omitted its classical driver definition. This module
provides an independent, read-only implementation of the recorded protocol.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def stable_feature_order(importance: np.ndarray, *, descending: bool) -> np.ndarray:
    importance = np.asarray(importance, dtype=np.float64)
    if importance.ndim != 1 or not np.isfinite(importance).all():
        raise ValueError("importance must be a finite vector")
    positions = np.arange(importance.size, dtype=np.int64)
    return np.lexsort((positions, -importance if descending else importance))


def predict_probabilities(model, values: np.ndarray, class_count: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    batches = []
    for start in range(0, len(values), 4096):
        batch = np.asarray(model.predict_proba(values[start : start + 4096]))
        if batch.shape != (min(4096, len(values) - start), class_count):
            raise ValueError(f"unexpected probability shape: {batch.shape}")
        batches.append(batch.astype(np.float32))
    result = np.concatenate(batches, axis=0)
    if not np.isfinite(result).all() or not np.allclose(result.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("invalid class probabilities")
    return result


def metric_record(labels: np.ndarray, predictions: np.ndarray, class_count: int) -> dict:
    classes = np.arange(class_count, dtype=np.int64)
    return {
        "f1_macro": float(f1_score(labels, predictions, labels=classes, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(labels, predictions, labels=classes, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(labels, predictions)),
    }


def evaluate_curve(
    model,
    values: np.ndarray,
    fill_values: np.ndarray,
    feature_order: np.ndarray,
    clean_probabilities: np.ndarray,
    clean_predictions: np.ndarray,
    class_count: int,
    k_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    masked = np.repeat(values[None, :, :], len(k_values), axis=0)
    for position, k in enumerate(k_values):
        columns = feature_order[: int(k)]
        masked[position][:, columns] = fill_values[columns]
    probabilities = predict_probabilities(model, masked.reshape(-1, values.shape[1]), class_count)
    probabilities = probabilities.reshape(len(k_values), len(values), class_count)
    predictions = np.argmax(probabilities, axis=2).astype(np.int16)
    selected = clean_predictions[None, :, None]
    selected = np.broadcast_to(selected, (len(k_values), len(values), 1))
    masked_confidence = np.take_along_axis(probabilities, selected, axis=2)[:, :, 0]
    clean_confidence = clean_probabilities[np.arange(len(values)), clean_predictions]
    probability_drop = (clean_confidence[None, :] - masked_confidence).astype(np.float32)
    return predictions, probability_drop


def recompute_group(
    *,
    dataset: str,
    model_name: str,
    model,
    values: np.ndarray,
    labels: np.ndarray,
    fill_values: np.ndarray,
    shap_importance: np.ndarray,
    lime_importance: np.ndarray,
    random_orders: np.ndarray,
    k_values: np.ndarray,
    class_count: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    values = np.asarray(values, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    fill_values = np.asarray(fill_values, dtype=np.float32)
    random_orders = np.asarray(random_orders, dtype=np.int16)
    k_values = np.asarray(k_values, dtype=np.int64)
    if values.ndim != 2 or len(labels) != len(values):
        raise ValueError("reference rows and labels do not align")
    if fill_values.shape != (values.shape[1],):
        raise ValueError("fill vector does not match feature count")
    if random_orders.shape[1:] != (values.shape[1],):
        raise ValueError("random feature orders do not match feature count")
    if not np.array_equal(k_values, np.arange(1, len(k_values) + 1)):
        raise ValueError("k values must be consecutive from one")
    positions = np.arange(values.shape[1])
    for order in random_orders:
        if not np.array_equal(np.sort(order), positions):
            raise ValueError("random order is not a feature permutation")

    clean_probabilities = predict_probabilities(model, values, class_count)
    clean_predictions = np.argmax(clean_probabilities, axis=1).astype(np.int16)
    clean_metrics = metric_record(labels, clean_predictions, class_count)
    orders = {
        "shap_top": stable_feature_order(shap_importance, descending=True),
        "shap_bottom": stable_feature_order(shap_importance, descending=False),
        "lime_top": stable_feature_order(lime_importance, descending=True),
        "lime_bottom": stable_feature_order(lime_importance, descending=False),
    }
    arrays = {
        "clean_probabilities": clean_probabilities,
        "clean_predictions": clean_predictions,
        "shap_global_importance": np.asarray(shap_importance, dtype=np.float32),
        "lime_global_importance": np.asarray(lime_importance, dtype=np.float32),
        "fill_values": fill_values,
        "random_orders": random_orders,
    }
    arrays.update({f"{name}_order": order for name, order in orders.items()})
    records = []

    def add_curve(method: str, ranking: str, repeat: int, order: np.ndarray, key: str) -> None:
        predictions, probability_drop = evaluate_curve(
            model, values, fill_values, order, clean_probabilities,
            clean_predictions, class_count, k_values,
        )
        arrays[f"{key}_predictions"] = predictions
        arrays[f"{key}_probability_drop"] = probability_drop
        for position, k in enumerate(k_values):
            masked = metric_record(labels, predictions[position], class_count)
            records.append({
                "dataset": dataset,
                "model": model_name,
                "family": "classical",
                "method": method,
                "ranking": ranking,
                "repeat": repeat,
                "clean_f1_macro": clean_metrics["f1_macro"],
                "clean_f1_weighted": clean_metrics["f1_weighted"],
                "clean_accuracy": clean_metrics["accuracy"],
                "k": int(k),
                "masked_f1_macro": masked["f1_macro"],
                "delta_f1_macro": clean_metrics["f1_macro"] - masked["f1_macro"],
                "masked_f1_weighted": masked["f1_weighted"],
                "delta_f1_weighted": clean_metrics["f1_weighted"] - masked["f1_weighted"],
                "masked_accuracy": masked["accuracy"],
                "delta_accuracy": clean_metrics["accuracy"] - masked["accuracy"],
                "probability_drop_mean": float(np.mean(probability_drop[position], dtype=np.float64)),
            })

    for key, method, ranking in (
        ("shap_top", "SHAP", "top"),
        ("shap_bottom", "SHAP", "bottom"),
        ("lime_top", "LIME", "top"),
        ("lime_bottom", "LIME", "bottom"),
    ):
        add_curve(method, ranking, -1, orders[key], key)

    random_predictions = []
    random_probability_drop = []
    for repeat, order in enumerate(random_orders):
        key = f"random_{repeat}"
        add_curve("RANDOM", "random", repeat, order, key)
        random_predictions.append(arrays.pop(f"{key}_predictions"))
        random_probability_drop.append(arrays.pop(f"{key}_probability_drop"))
    arrays["random_predictions"] = np.stack(random_predictions)
    arrays["random_probability_drop"] = np.stack(random_probability_drop)
    metrics = pd.DataFrame(records).sort_values(
        ["dataset", "model", "method", "ranking", "repeat", "k"], kind="mergesort"
    ).reset_index(drop=True)
    return metrics, arrays
