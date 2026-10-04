"""Resume the locked 100-row multi-checkpoint RQ4 sensitivity experiment.

The reference model remains the published 500-row result. These new runs use
the preselected seed 1-4, fold 0 test rows and are reported separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch
import xgboost as xgb
from catboost import Pool
from lime.lime_tabular import LimeTabularExplainer

import v9_rq4_heldout as base


ROOT = base.ROOT
PROTOCOL = ROOT / "revision_runs" / "v10_rq1_multicheckpoint_protocol"
OUTPUT = ROOT / "revision_runs" / "z1_rq4_multicheckpoint_v1"
BACKGROUND = (base.XAI / "background_sensitivity_full_v1" /
              "fold_specific_backgrounds")
SEEDS = (1, 2, 3, 4)
LIME_SAMPLES = 32_000
LIME_SEED = 20260829
SHAP_SAMPLES = {"DNN": 200, "LSTM": 800}
RANDOM_REPEATS = 30
K_VALUES = range(1, 21)


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def locked_inputs() -> tuple[pd.DataFrame, dict, dict]:
    protocol_path = PROTOCOL / "protocol.json"
    registry_path = PROTOCOL / "selection_registry.csv"
    manifest_path = PROTOCOL / "source_manifest.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert base.sha256(protocol_path) == manifest["protocol_sha256"]
    assert base.sha256(registry_path) == protocol["selection_registry_sha256"]
    assert base.sha256(registry_path) == manifest["selection_registry_sha256"]
    assert base.sha256(PROTOCOL / "class_allocation.csv") == protocol["class_allocation_sha256"]
    assert tuple(protocol["additional_seeds"]) == SEEDS and protocol["fold"] == 0
    assert protocol["rows_per_dataset_seed"] == 100
    assert protocol["lime_num_samples"] == LIME_SAMPLES
    addendum_path = OUTPUT / "background_addendum.json"
    assert addendum_path.exists(), "Run --lock-background before explaining"
    addendum = json.loads(addendum_path.read_text(encoding="utf-8"))
    assert addendum["original_protocol_sha256"] == manifest["protocol_sha256"]
    for relative, expected in addendum["background_sources"].items():
        assert base.sha256(ROOT / relative) == expected, relative
    registry = pd.read_csv(registry_path)
    assert len(registry) == 800
    return registry, protocol, manifest


def lock_background_addendum() -> None:
    original_path = PROTOCOL / "protocol.json"
    original_hash = base.sha256(original_path)
    sources = {}
    for dataset in ("cicids2017", "edgeiiot"):
        for seed in SEEDS:
            folder = BACKGROUND / dataset / f"seed_{seed:02d}" / "fold_00"
            npz_path = folder / "fold_background.npz"
            metadata_path = folder / "fold_background.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            assert metadata["dataset"] == dataset and metadata["seed"] == seed
            assert metadata["fold"] == 0 and metadata["background_rows"] == 100
            assert metadata["train_overlap"] == 100 and metadata["test_overlap"] == 0
            assert base.sha256(npz_path) == metadata["npz_sha256"]
            with np.load(npz_path, allow_pickle=True) as saved:
                assert saved["train_overlap"].item() == 100
                assert saved["test_overlap"].item() == 0
            for path in (npz_path, metadata_path):
                sources[str(path.relative_to(ROOT))] = base.sha256(path)
    addendum = {
        "status": "locked_before_extra_checkpoint_explanations",
        "original_protocol_sha256": original_hash,
        "background_rule": "Reuse existing fold-specific 100-row training-only backgrounds",
        "background_sources": sources,
        "rq2_common_backgrounds_rejected": "They contain outer-test rows in seeds 1-4",
    }
    target = OUTPUT / "background_addendum.json"
    if target.exists():
        assert json.loads(target.read_text(encoding="utf-8")) == addendum
        print("LOADED background addendum", base.sha256(target), flush=True)
    else:
        atomic_json(target, addendum)
        print("LOCKED background addendum", base.sha256(target), flush=True)


def source_hash(path: Path, manifest: dict) -> str:
    relative = str(path.relative_to(ROOT))
    digest = base.sha256(path)
    if relative in manifest["source_files"]:
        assert digest == manifest["source_files"][relative], relative
    return digest


def classwise(raw, features: int, classes: int, native: bool) -> np.ndarray:
    if isinstance(raw, (list, tuple)):
        raw = np.stack([np.asarray(v.values if hasattr(v, "values") else v)
                        for v in raw], axis=-1)
    elif hasattr(raw, "values"):
        raw = raw.values
    value = np.asarray(raw)
    if native:
        stride = features + 1
        if value.shape == (1, stride * classes):
            value = value.reshape(1, classes, stride)
        elif value.shape == (1, stride, classes):
            value = value.transpose(0, 2, 1)
        assert value.shape == (1, classes, stride), value.shape
        value = value[:, :, :-1]
    else:
        if value.shape == (classes, 1, features):
            value = value.transpose(1, 0, 2)
        elif value.shape == (1, features, classes):
            value = value.transpose(0, 2, 1)
        assert value.shape == (1, classes, features), value.shape
    result = np.asarray(value[0], dtype=np.float32)
    assert result.shape == (classes, features) and np.isfinite(result).all()
    return result


def build_context(data: dict, dataset: str, seed: int, model_name: str,
                  registry: pd.DataFrame, manifest: dict) -> dict:
    split_path = base.SOURCE / dataset / f"seed_{seed:02d}" / "fold_00" / "preprocessing.pkl"
    model_path = ((base.NEURAL / dataset / f"seed_{seed:02d}" / "fold_00" /
                   model_name / "checkpoint.pt") if model_name in SHAP_SAMPLES else
                  (base.SOURCE / dataset / f"seed_{seed:02d}" / "fold_00" /
                   "models" / f"{model_name}.pkl"))
    background_path = (BACKGROUND / dataset / f"seed_{seed:02d}" / "fold_00" /
                       "fold_background.npz")
    hashes = {str(path.relative_to(ROOT)): source_hash(path, manifest)
              for path in (split_path, model_path, background_path)}
    with split_path.open("rb") as stream:
        split = pickle.load(stream)
    assert split["seed"] == seed and split["fold"] == 0
    train_indices = np.asarray(split["train_idx"], dtype=np.int64)
    test_indices = np.asarray(split["test_idx"], dtype=np.int64)
    selected = (registry.loc[registry.dataset.eq(dataset) & registry.seed.eq(seed)]
                .sort_values("reference_position"))
    assert len(selected) == 100
    reference_indices = selected.absolute_index.to_numpy(dtype=np.int64)
    labels = np.asarray(data["y"], dtype=np.int16)
    groups = np.asarray(data["groups"])
    assert np.array_equal(labels[reference_indices], selected.class_index.to_numpy(dtype=np.int16))
    assert np.isin(reference_indices, test_indices).all()
    assert not np.isin(reference_indices, train_indices).any()
    feature_names = np.asarray(split["selected_feature_names"], dtype=str)
    transform = lambda rows: np.asarray(split["variance_filter"].transform(
        split["preprocessor"].transform(data["X_raw"].iloc[rows])), dtype=np.float32)
    x_train = transform(train_indices)
    x_test = transform(test_indices)
    x_ref = transform(reference_indices)
    position = pd.Index(test_indices).get_indexer(reference_indices)
    assert np.all(position >= 0) and np.array_equal(x_test[position], x_ref)
    assert np.isfinite(x_train).all() and np.isfinite(x_test).all()
    with np.load(background_path, allow_pickle=True) as saved:
        background_classical = np.asarray(saved["X_classical"], dtype=np.float32)
        background_neural = np.asarray(saved["X_neural"], dtype=np.float32)
        background_indices = np.asarray(saved["absolute_indices"], dtype=np.int64)
        background_names = np.asarray(saved["selected_feature_names"], dtype=str)
    assert np.array_equal(background_names, feature_names)
    assert np.isin(background_indices, train_indices).all()
    assert not np.isin(background_indices, test_indices).any()
    assert background_classical.shape == (100, len(feature_names))
    assert np.array_equal(transform(background_indices), background_classical)
    classes = int(np.unique(labels).size)
    assert np.array_equal(np.unique(labels), np.arange(classes))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_name in SHAP_SAMPLES:
        scaler_path = (base.NEURAL / dataset / f"seed_{seed:02d}" /
                       "fold_00" / "neural_scaler.pkl")
        hashes[str(scaler_path.relative_to(ROOT))] = source_hash(scaler_path, manifest)
        with scaler_path.open("rb") as stream:
            scaler = pickle.load(stream)
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        assert np.array_equal(np.asarray(checkpoint["selected_feature_names"], dtype=str),
                              feature_names)
        architecture = base.DNN if model_name == "DNN" else base.LSTM
        model = architecture(len(feature_names), classes).to(device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        model_input = lambda values: scaler.transform(
            np.asarray(values, dtype=np.float64)).astype(np.float32)
        assert np.allclose(model_input(background_classical), background_neural,
                           atol=1e-6, rtol=1e-6)
        fill = model_input(np.asarray(scaler.mean_, dtype=np.float32)[None, :])[0]
        shap_background = background_neural
    else:
        with model_path.open("rb") as stream:
            model_bundle = pickle.load(stream)
        assert np.array_equal(np.asarray(model_bundle["selected_feature_names"], dtype=str),
                              feature_names)
        model = model_bundle["model"]
        model_input = lambda values: np.asarray(values, dtype=np.float32)
        fill = np.asarray(x_train.mean(axis=0, dtype=np.float64), dtype=np.float32)
        shap_background = background_classical
    assert np.isfinite(fill).all()
    numeric_names = {str(column) for name, _, columns in split["preprocessor"].transformers_
                     if name == "numeric" for column in columns}
    categorical = [i for i, name in enumerate(feature_names) if name not in numeric_names]
    if categorical:
        assert np.all(np.isin(x_train[:, categorical], [0.0, 1.0]))
    categorical_names = {i: ["0", "1"] for i in categorical}
    explainer_lime = LimeTabularExplainer(
        training_data=np.asarray(x_train, dtype=np.float64),
        feature_names=list(feature_names), class_names=[str(i) for i in range(classes)],
        categorical_features=categorical, categorical_names=categorical_names,
        mode="classification", discretize_continuous=True,
        feature_selection="none", sample_around_instance=False, random_state=LIME_SEED)

    def proba(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        if model_name not in SHAP_SAMPLES:
            parts = [np.asarray(model.predict_proba(values[start:start + 2048]), dtype=np.float64)
                     for start in range(0, len(values), 2048)]
        else:
            scaled = model_input(values)
            batch_size = 128 if model_name == "LSTM" else 2048
            with torch.inference_mode():
                parts = [torch.softmax(model(torch.from_numpy(np.ascontiguousarray(
                    scaled[start:start + batch_size])).to(device)), dim=1)
                    .cpu().numpy().astype(np.float64)
                    for start in range(0, len(scaled), batch_size)]
        result = np.concatenate(parts)
        assert result.shape == (len(values), classes) and np.isfinite(result).all()
        return result

    def predict_model(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        if model_name not in SHAP_SAMPLES:
            return np.argmax(proba(values), axis=1).astype(np.int16)
        batch_size = 128 if model_name == "LSTM" else 2048
        with torch.inference_mode():
            parts = [torch.argmax(model(torch.from_numpy(np.ascontiguousarray(
                values[start:start + batch_size])).to(device)), dim=1)
                .cpu().numpy().astype(np.int16)
                for start in range(0, len(values), batch_size)]
        return np.concatenate(parts)

    shap_explainer = None
    if model_name in ("RF", "ET", "DT"):
        shap_explainer = shap.TreeExplainer(model)
    elif model_name == "LR":
        shap_explainer = shap.LinearExplainer(model, shap_background)
    elif model_name in SHAP_SAMPLES:
        background_tensor = torch.from_numpy(np.ascontiguousarray(shap_background)).to(device)
        previous_cudnn = torch.backends.cudnn.enabled
        try:
            if model_name == "LSTM":
                torch.backends.cudnn.enabled = False
            shap_explainer = shap.GradientExplainer(model, background_tensor)
        finally:
            torch.backends.cudnn.enabled = previous_cudnn
    return locals()


def explain_shap(ctx: dict, row: int) -> np.ndarray:
    model_name = ctx["model_name"]
    model = ctx["model"]
    features = len(ctx["feature_names"])
    classes = ctx["classes"]
    values = ctx["x_ref"][row:row + 1]
    if model_name in SHAP_SAMPLES:
        state_np = np.random.get_state()
        cudnn_enabled = torch.backends.cudnn.enabled
        try:
            np.random.seed(row)
            torch.manual_seed(row)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(row)
            if model_name == "LSTM":
                torch.backends.cudnn.enabled = False
            scaled = ctx["model_input"](values)
            raw = ctx["shap_explainer"].shap_values(
                torch.from_numpy(np.ascontiguousarray(scaled)).to(ctx["device"]),
                nsamples=SHAP_SAMPLES[model_name], rseed=row)
        finally:
            torch.backends.cudnn.enabled = cudnn_enabled
            np.random.set_state(state_np)
        return classwise(raw, features, classes, native=False)
    if model_name in ("RF", "ET", "DT"):
        raw = ctx["shap_explainer"].shap_values(values, check_additivity=False)
        return classwise(raw, features, classes, native=False)
    if model_name == "LR":
        raw = ctx["shap_explainer"].shap_values(values)
        return classwise(raw, features, classes, native=False)
    if model_name == "XGB":
        raw = model.get_booster().predict(xgb.DMatrix(values), pred_contribs=True,
                                          strict_shape=True)
    elif model_name == "LGBM":
        raw = model.predict(values, pred_contrib=True)
    elif model_name == "CB":
        raw = model.get_feature_importance(Pool(values), type="ShapValues")
    else:
        raise ValueError(model_name)
    return classwise(raw, features, classes, native=True)


def explain_lime(ctx: dict, row: int) -> np.ndarray:
    explainer = ctx["explainer_lime"]
    random_state = np.random.RandomState(LIME_SEED + row)
    explainer.random_state = random_state
    explainer.base.random_state = random_state
    if hasattr(explainer, "discretizer"):
        explainer.discretizer.random_state = random_state
    explanation = explainer.explain_instance(
        data_row=np.asarray(ctx["x_ref"][row], dtype=np.float64),
        predict_fn=ctx["proba"], labels=tuple(range(ctx["classes"])),
        top_labels=None, num_features=len(ctx["feature_names"]),
        num_samples=LIME_SAMPLES, distance_metric="euclidean")
    assert set(explanation.local_exp) == set(range(ctx["classes"]))
    result = np.zeros((ctx["classes"], len(ctx["feature_names"])), dtype=np.float32)
    for class_index, entries in explanation.local_exp.items():
        assert len(entries) == len(ctx["feature_names"])
        for index, weight in entries:
            result[int(class_index), int(index)] = float(weight)
    assert np.isfinite(result).all()
    return result


def explanation_paths(ctx: dict) -> tuple[Path, Path]:
    folder = OUTPUT / ctx["dataset"] / f"seed_{ctx['seed']:02d}" / ctx["model_name"]
    return folder / "explanations.npz", folder / "explanations_manifest.json"


def explain(ctx: dict, protocol_hash: str, max_new_rows: int | None) -> None:
    path, metadata_path = explanation_paths(ctx)
    rows, classes, features = 100, ctx["classes"], len(ctx["feature_names"])
    expected = {"protocol_sha256": protocol_hash, "sources": ctx["hashes"],
                "reference_indices": ctx["reference_indices"].tolist(),
                "feature_names": ctx["feature_names"].tolist(),
                "device": str(ctx["device"]),
                "shap_nsamples": SHAP_SAMPLES.get(ctx["model_name"]),
                "lime_num_samples": LIME_SAMPLES,
                "shap_row_seed": "reference_position",
                "lime_row_seed_base": LIME_SEED}
    if path.exists():
        assert metadata_path.exists()
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert all(metadata[key] == value for key, value in expected.items())
        assert base.sha256(path) == metadata["checkpoint_sha256"]
        with np.load(path, allow_pickle=False) as saved:
            state = {key: saved[key].copy() for key in saved.files}
    else:
        assert not metadata_path.exists()
        state = {"shap_signed": np.full((rows, classes, features), np.nan, dtype=np.float32),
                 "lime_signed": np.full((rows, classes, features), np.nan, dtype=np.float32),
                 "shap_completed": np.zeros(rows, dtype=bool),
                 "lime_completed": np.zeros(rows, dtype=bool),
                 "shap_seconds": np.zeros(rows, dtype=np.float64),
                 "lime_seconds": np.zeros(rows, dtype=np.float64),
                 "reference_indices": ctx["reference_indices"],
                 "reference_classes": ctx["labels"][ctx["reference_indices"]],
                 "feature_names": ctx["feature_names"]}
    assert np.array_equal(state["reference_indices"], ctx["reference_indices"])
    assert np.array_equal(state["feature_names"], ctx["feature_names"])
    count = 0
    for row in range(rows):
        was_complete = bool(state["shap_completed"][row] and state["lime_completed"][row])
        if not was_complete and max_new_rows is not None and count >= max_new_rows:
            return
        for method, function in (("shap", explain_shap), ("lime", explain_lime)):
            if state[f"{method}_completed"][row]:
                continue
            began = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                values = function(ctx, row)
            state[f"{method}_signed"][row] = values
            state[f"{method}_completed"][row] = True
            state[f"{method}_seconds"][row] = time.perf_counter() - began
            assert np.isfinite(state[f"{method}_signed"][state[f"{method}_completed"]]).all()
            atomic_npz(path, **state)
            metadata = dict(expected)
            metadata.update({"checkpoint_sha256": base.sha256(path),
                             "shap_rows": int(state["shap_completed"].sum()),
                             "lime_rows": int(state["lime_completed"].sum()),
                             "warning_count_last_row": len(caught),
                             "warning_last_row": [str(item.message) for item in caught],
                             "total_shap_seconds": float(state["shap_seconds"].sum()),
                             "total_lime_seconds": float(state["lime_seconds"].sum())})
            atomic_json(metadata_path, metadata)
            if row < 2 or (row + 1) % 10 == 0 or row == rows - 1:
                print(ctx["dataset"], ctx["seed"], ctx["model_name"], method,
                      row + 1, "/100", round(state[f"{method}_seconds"][row], 2),
                      "seconds", flush=True)
        if not was_complete:
            count += 1


def fidelity(ctx: dict, protocol_hash: str, ranking_target: str = "all_class") -> None:
    assert ranking_target in ("all_class", "true_class")
    explanation_path, explanation_manifest = explanation_paths(ctx)
    assert explanation_path.exists() and explanation_manifest.exists()
    e_meta = json.loads(explanation_manifest.read_text(encoding="utf-8"))
    assert e_meta["protocol_sha256"] == protocol_hash
    assert base.sha256(explanation_path) == e_meta["checkpoint_sha256"]
    folder = explanation_path.parent
    prefix = "heldout" if ranking_target == "all_class" else "heldout_true_class"
    metrics_path = folder / f"{prefix}_k1_20.csv"
    predictions_path = folder / f"{prefix}_k5_predictions.npz"
    manifest_path = folder / f"{prefix}_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert old["protocol_sha256"] == protocol_hash
        assert old["explanations_sha256"] == base.sha256(explanation_path)
        assert old["metrics_sha256"] == base.sha256(metrics_path)
        assert old["predictions_sha256"] == base.sha256(predictions_path)
        print("LOADED fidelity", ctx["dataset"], ctx["seed"], ctx["model_name"])
        return
    with np.load(explanation_path, allow_pickle=False) as saved:
        assert saved["shap_completed"].all() and saved["lime_completed"].all()
        if ranking_target == "all_class":
            importance = {name: np.mean(np.abs(saved[f"{name}_signed"].astype(np.float64)),
                                             axis=1).mean(axis=0)
                          for name in ("shap", "lime")}
        else:
            reference_classes = saved["reference_classes"].astype(np.int64)
            rows = np.arange(len(reference_classes))
            importance = {name: np.mean(np.abs(
                saved[f"{name}_signed"][rows, reference_classes].astype(np.float64)), axis=0)
                for name in ("shap", "lime")}
    features = len(ctx["feature_names"])
    indices = np.arange(features)
    orders = {name: np.lexsort((indices, -values)) for name, values in importance.items()}
    bottom_orders = {name: np.lexsort((indices, values)) for name, values in importance.items()}
    group_seed = int.from_bytes(hashlib.sha256(
        f"z1-rq4-random|{ctx['dataset']}|{ctx['seed']}|{ctx['model_name']}".encode()
    ).digest()[:8], "little")
    random_orders = np.stack([np.random.default_rng(group_seed + i).permutation(features)
                              for i in range(RANDOM_REPEATS)])
    reference_mask = np.isin(ctx["test_indices"], ctx["reference_indices"])
    groups = ctx["groups"][ctx["test_indices"]]
    overlap_mask = np.isin(groups, ctx["groups"][ctx["reference_indices"]])
    heldout = ~(reference_mask | overlap_mask)
    assert np.any(heldout) and not np.any(reference_mask & heldout)
    x = ctx["model_input"](ctx["x_test"][heldout])
    y = ctx["labels"][ctx["test_indices"][heldout]]
    heldout_indices = ctx["test_indices"][heldout]
    group_hashes = groups[heldout]
    assert len(np.unique(y)) == ctx["classes"]
    clean = ctx["predict_model"](x)
    clean_f1 = base.metric(y, clean, ctx["classes"])["f1_macro"]
    random_baseline = None
    random_baseline_hash = None
    if ranking_target == "true_class":
        all_class_path = folder / "heldout_k1_20.csv"
        all_class_manifest = json.loads((folder / "heldout_manifest.json").read_text(
            encoding="utf-8"))
        random_baseline_hash = base.sha256(all_class_path)
        assert all_class_manifest["metrics_sha256"] == random_baseline_hash
        assert all_class_manifest["random_orders_sha256"] == hashlib.sha256(
            random_orders.tobytes()).hexdigest()
        assert all_class_manifest["heldout_rows"] == len(y)
        random_frame = pd.read_csv(all_class_path)
        random_frame = random_frame.loc[random_frame.condition.eq("random")]
        assert len(random_frame) == len(K_VALUES) * RANDOM_REPEATS
        assert np.allclose(random_frame.clean_f1_macro, clean_f1, atol=1e-12,
                           rtol=0)
        random_baseline = random_frame.set_index(["k", "repeat"])
    entries = []
    primary_predictions = {"labels": y, "clean": clean,
                           "test_indices": heldout_indices,
                           "feature_group_hashes": group_hashes}
    for k in K_VALUES:
        for name, order in (("shap_top", orders["shap"]),
                            ("shap_bottom", bottom_orders["shap"]),
                            ("lime_top", orders["lime"]),
                            ("lime_bottom", bottom_orders["lime"])):
            masked = x.copy()
            masked[:, order[:k]] = ctx["fill"][order[:k]]
            predicted = ctx["predict_model"](masked)
            score = base.metric(y, predicted, ctx["classes"])["f1_macro"]
            entries.append((ctx["dataset"], ctx["seed"], ctx["model_name"], k,
                            name, -1, len(y), clean_f1, score, clean_f1 - score))
            if k == 5:
                primary_predictions[name] = predicted
        for repeat, order in enumerate(random_orders):
            if random_baseline is None:
                masked = x.copy()
                masked[:, order[:k]] = ctx["fill"][order[:k]]
                predicted = ctx["predict_model"](masked)
                score = base.metric(y, predicted, ctx["classes"])["f1_macro"]
            else:
                score = float(random_baseline.loc[(k, repeat), "masked_f1_macro"])
            entries.append((ctx["dataset"], ctx["seed"], ctx["model_name"], k,
                            "random", repeat, len(y), clean_f1, score, clean_f1 - score))
        print(ctx["dataset"], ctx["seed"], ctx["model_name"], "k", k, flush=True)
    frame = pd.DataFrame(entries, columns=["dataset", "seed", "model", "k", "condition",
                                           "repeat", "heldout_rows", "clean_f1_macro",
                                           "masked_f1_macro", "delta_f1_macro"])
    assert len(frame) == 680
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(metrics_path, index=False, float_format="%.17g")
    atomic_npz(predictions_path, **primary_predictions)
    manifest = {"protocol_sha256": protocol_hash, "explanations_sha256":
                base.sha256(explanation_path), "metrics_sha256": base.sha256(metrics_path),
                "predictions_sha256": base.sha256(predictions_path),
                "ranking_rows": 100, "heldout_rows": len(y),
                "excluded_group_overlap_rows": int((overlap_mask & ~reference_mask).sum()),
                "primary_k": 5, "random_repeats": RANDOM_REPEATS,
                "rankings": {name: order.tolist() for name, order in orders.items()},
                "bottom_rankings": {name: order.tolist() for name, order in bottom_orders.items()},
                "random_orders_sha256": hashlib.sha256(random_orders.tobytes()).hexdigest(),
                "feature_names": ctx["feature_names"].tolist(),
                "fill_values": ctx["fill"].tolist(),
                "masking_space": "neural_scaled" if ctx["model_name"] in SHAP_SAMPLES else
                "classical_model_input", "device": str(ctx["device"])}
    if ranking_target == "true_class":
        amendment_path = OUTPUT / "ranking_target_amendment.json"
        amendment = json.loads(amendment_path.read_text(encoding="utf-8"))
        assert amendment["original_protocol_sha256"] == protocol_hash
        manifest["ranking_target"] = ranking_target
        manifest["amendment_sha256"] = base.sha256(amendment_path)
        manifest["random_baseline_reused_sha256"] = random_baseline_hash
    atomic_json(manifest_path, manifest)
    print("SAVED fidelity", ranking_target, ctx["dataset"], ctx["seed"], ctx["model_name"],
          "rows", len(y), flush=True)


def lock_ranking_target_amendment(protocol_hash: str) -> None:
    original_rq4 = (base.XAI / "rq4_fidelity_v1" / "checkpoints_v1" /
                    "edgeiiot" / "seed_00" / "fold_00" / "LR" /
                    "fidelity_checkpoint.npz")
    source_shap = (base.XAI / "shap_main500_v1" / "edgeiiot" /
                   "seed_00" / "fold_00" / "LR" / "shap_values.npz")
    source_lime = (base.XAI / "lime_all_class_v1" / "main_checkpoints_v1" /
                   "edgeiiot" / "seed_00" / "fold_00" / "LR" /
                   "lime_checkpoint.npz")
    with np.load(original_rq4, allow_pickle=False) as rank, \
         np.load(source_shap, allow_pickle=False) as shap_source, \
         np.load(source_lime, allow_pickle=False) as lime_source:
        assert np.array_equal(rank["shap_global_importance"],
                              shap_source["local_global_importance"])
        assert np.array_equal(rank["lime_global_importance"],
                              lime_source["global_importance"])
        assert np.array_equal(shap_source["class_indices"],
                              lime_source["reference_classes"])
    amendment = {
        "status": "postpilot_correction_before_remaining_63_checkpoints",
        "original_protocol_sha256": protocol_hash,
        "reason": "Published RQ4 rankings use true-class local SHAP/LIME values; locked Z1 text specified all-class aggregation from RQ1.",
        "all_class_output": "Retained unchanged as originally locked exploratory sensitivity.",
        "true_class_output": "Additional RQ4-comparable ranking analysis; amendment occurred after Edge-IIoT seed 1 completed and must not be called fully prespecified.",
        "source_hashes": {str(path.relative_to(ROOT)): base.sha256(path)
                          for path in (original_rq4, source_shap, source_lime)},
    }
    target = OUTPUT / "ranking_target_amendment.json"
    if target.exists():
        assert json.loads(target.read_text(encoding="utf-8")) == amendment
        print("LOADED ranking amendment", base.sha256(target), flush=True)
    else:
        atomic_json(target, amendment)
        print("LOCKED ranking amendment", base.sha256(target), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cicids2017", "edgeiiot"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--model", choices=base.MODELS)
    parser.add_argument("--max-new-rows", type=int)
    parser.add_argument("--phase", choices=("explain", "fidelity", "target-fidelity", "both"), default="both")
    parser.add_argument("--lock-background", action="store_true")
    parser.add_argument("--lock-ranking-amendment", action="store_true")
    args = parser.parse_args()
    if args.lock_background:
        lock_background_addendum()
        return
    if args.lock_ranking_amendment:
        _, _, manifest = locked_inputs()
        lock_ranking_target_amendment(manifest["protocol_sha256"])
        return
    assert args.dataset is not None and args.seed is not None
    registry, protocol, manifest = locked_inputs()
    data = base.source_data(args.dataset)
    models = (args.model,) if args.model else base.MODELS
    for model_name in models:
        began = time.perf_counter()
        ctx = build_context(data, args.dataset, args.seed, model_name, registry, manifest)
        if args.phase in ("explain", "both"):
            explain(ctx, manifest["protocol_sha256"], args.max_new_rows)
        if args.phase in ("fidelity", "target-fidelity", "both"):
            explanation_path, _ = explanation_paths(ctx)
            with np.load(explanation_path, allow_pickle=False) as saved:
                complete = bool(saved["shap_completed"].all() and saved["lime_completed"].all())
            if complete:
                if args.phase in ("fidelity", "both"):
                    fidelity(ctx, manifest["protocol_sha256"])
                if args.phase in ("target-fidelity", "both"):
                    fidelity(ctx, manifest["protocol_sha256"], "true_class")
            else:
                print("PARTIAL explanations; fidelity deferred", args.dataset, args.seed,
                      model_name, flush=True)
        print("DONE", args.dataset, args.seed, model_name,
              "seconds", round(time.perf_counter() - began, 2), flush=True)


if __name__ == "__main__":
    main()
