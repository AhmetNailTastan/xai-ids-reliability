"""Post hoc Edge-IIoTset RQ4 check with group-valid one-hot replacement.

This does not preserve a five-coordinate intervention: selecting a one-hot
coordinate replaces its entire source category group. It therefore tests the
masking policy, not a directly comparable feature-deletion estimand.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


MODELS = ("CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB")
K = 5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def categorical_groups(preprocessor, feature_names: np.ndarray) -> dict[str, np.ndarray]:
    """Recover surviving one-hot columns from the fitted fold encoder."""
    transformers = [(transformer, columns) for name, transformer, columns
                    in preprocessor.transformers_ if name == "categorical"]
    assert len(transformers) == 1
    encoder, columns = transformers[0]
    columns = list(columns)
    encoded = encoder.get_feature_names_out(columns)
    assert len(encoded) == sum(len(categories) for categories in encoder.categories_)
    lookup = {str(name): index for index, name in enumerate(feature_names)}
    groups = {}
    start = 0
    for column, categories in zip(columns, encoder.categories_, strict=True):
        names = encoded[start:start + len(categories)]
        positions = [lookup[str(name)] for name in names if str(name) in lookup]
        assert positions, column
        groups[str(column)] = np.asarray(positions, dtype=np.int64)
        start += len(categories)
    assert start == len(encoded)
    all_positions = np.concatenate(list(groups.values()))
    assert len(np.unique(all_positions)) == len(all_positions)
    return groups


def group_valid_mask(values: np.ndarray, selected: np.ndarray, means: np.ndarray,
                     groups: dict[str, np.ndarray]) -> tuple[np.ndarray, dict]:
    """Use training means for numeric columns and modal one-hot groups."""
    values = np.asarray(values, dtype=np.float32)
    selected = np.asarray(selected, dtype=np.int64)
    means = np.asarray(means, dtype=np.float32)
    assert values.ndim == 2 and means.shape == (values.shape[1],)
    assert len(selected) == K and len(np.unique(selected)) == K
    assert np.all((selected >= 0) & (selected < values.shape[1]))
    membership = {int(index): name for name, indices in groups.items() for index in indices}
    masked = values.copy()
    touched = []
    numeric = []
    for index in selected:
        index = int(index)
        if index in membership:
            name = membership[index]
            if name not in touched:
                touched.append(name)
        else:
            numeric.append(index)
            masked[:, index] = means[index]
    columns = list(numeric)
    for name in touched:
        group = groups[name]
        modal = int(group[np.argmax(means[group])])
        masked[:, group] = 0.0
        masked[:, modal] = 1.0
        columns.extend(group.tolist())
        assert np.isin(masked[:, group], [0.0, 1.0]).all()
        assert np.equal(masked[:, group].sum(axis=1), 1.0).all()
    detail = {
        "selected_categorical_coordinates": K - len(numeric),
        "selected_categorical_groups": len(touched),
        "replaced_columns": len(set(columns)),
        "changed_columns_per_row_mean": float(np.count_nonzero(masked != values, axis=1).mean()),
    }
    return masked, detail


def macro_f1_draws(y_true: np.ndarray, predictions: np.ndarray,
                   draws: np.ndarray, classes: int) -> np.ndarray:
    """Recompute macro-F1 within each paired evaluation-row resample."""
    y_true = np.asarray(y_true, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    draws = np.asarray(draws, dtype=np.int64)
    assert y_true.shape == predictions.shape == (draws.shape[1],)
    assert np.all((y_true >= 0) & (y_true < classes))
    assert np.all((predictions >= 0) & (predictions < classes))
    output = np.empty(len(draws), dtype=np.float64)
    for start in range(0, len(draws), 200):
        chunk = draws[start:start + 200]
        n = len(chunk)
        pair_codes = y_true[chunk] * classes + predictions[chunk]
        offsets = np.arange(n, dtype=np.int64)[:, None] * classes * classes
        confusion = np.bincount((pair_codes + offsets).ravel(),
                                minlength=n * classes * classes).reshape(n, classes, classes)
        true_counts = confusion.sum(axis=2)
        predicted_counts = confusion.sum(axis=1)
        twice_tp = 2 * np.diagonal(confusion, axis1=1, axis2=2)
        denominator = true_counts + predicted_counts
        per_class = np.divide(twice_tp, denominator,
                              out=np.zeros_like(twice_tp, dtype=np.float64),
                              where=denominator != 0)
        output[start:start + n] = per_class.mean(axis=1)
    return output


def load_heldout_context(research_root: Path) -> dict:
    """Rebuild the original outer test split using the historical data reader."""
    sys.path.insert(0, str(research_root / "notebooks"))
    import v9_rq4_heldout as historical

    data = historical.edge_data()  # Verifies the raw dataset hash.
    split_path = (research_root / "revision_runs" / "classical_full_v1" /
                  "edgeiiot" / "seed_00" / "fold_00" / "preprocessing.pkl")
    with split_path.open("rb") as stream:
        split = pickle.load(stream)  # Only load the author's trusted local artifact.
    test_indices = np.asarray(split["test_idx"], dtype=np.int64)
    values = np.asarray(split["variance_filter"].transform(
        split["preprocessor"].transform(data["X_raw"].iloc[test_indices])), dtype=np.float32)
    labels = np.asarray(data["y"], dtype=np.int16)[test_indices]
    group_hashes = np.asarray(data["groups"])[test_indices]
    assert values.shape == (len(test_indices), len(split["selected_feature_names"]))
    return {"test_indices": test_indices, "values": values, "labels": labels,
            "group_hashes": group_hashes, "feature_names": split["selected_feature_names"]}


def heldout_group_bootstrap(y_true: np.ndarray, original_shap: np.ndarray,
                            original_lime: np.ndarray, valid_shap: np.ndarray,
                            valid_lime: np.ndarray, group_hashes: np.ndarray,
                            classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Use the exact paired feature-group draw rule from the held-out RQ4 check."""
    group_values, inverse = np.unique(group_hashes, return_inverse=True)
    assert len(group_values) < 65536
    rng = np.random.default_rng(20260928)
    series = (original_shap, original_lime, valid_shap, valid_lime)
    cell_codes = [y_true.astype(np.int32) * classes + prediction.astype(np.int32)
                  for prediction in series]
    outputs = np.empty((2, 10000), dtype=np.float64)
    for start in range(0, 10000, 50):
        size = min(50, 10000 - start)
        draws = rng.integers(0, len(group_values), size=(size, len(group_values)), dtype=np.uint16)
        offsets = np.arange(size, dtype=np.int64)[:, None]
        weights = np.bincount(
            (draws.astype(np.int64) + offsets * len(group_values)).ravel(),
            minlength=size * len(group_values),
        ).reshape(size, len(group_values))[:, inverse]
        f1 = []
        for code in cell_codes:
            confusion = np.bincount(
                (code[None, :] + offsets * classes * classes).ravel(),
                weights=weights.ravel(), minlength=size * classes * classes,
            ).reshape(size, classes, classes)
            tp = np.diagonal(confusion, axis1=1, axis2=2)
            denominator = confusion.sum(axis=1) + confusion.sum(axis=2)
            per_class = np.divide(2 * tp, denominator, out=np.zeros_like(tp),
                                  where=denominator != 0)
            f1.append(per_class.mean(axis=1))
        outputs[0, start:start + size] = f1[1] - f1[0]
        outputs[1, start:start + size] = f1[3] - f1[2]
    assert np.isfinite(outputs).all()
    return outputs[0], outputs[1]


def predictor(research_root: Path, model_name: str, feature_names: np.ndarray,
              classes: int, metadata: dict):
    import torch

    fold = research_root / "revision_runs"
    if model_name not in ("DNN", "LSTM"):
        path = fold / "classical_full_v1" / "edgeiiot" / "seed_00" / "fold_00" / "models" / f"{model_name}.pkl"
        assert sha256(path) == metadata["source_hashes"]["model"]
        with path.open("rb") as stream:
            bundle = pickle.load(stream)  # Only load the author's trusted local checkpoint.
        assert np.array_equal(bundle["selected_feature_names"], feature_names)
        model = bundle["model"]

        def predict(values):
            output = np.asarray(model.predict_proba(values), dtype=np.float64)
            assert output.shape == (len(values), classes)
            return np.argmax(output, axis=1).astype(np.int16)

        return predict, None

    checkpoint_path = fold / "neural_full_v1" / "edgeiiot" / "seed_00" / "fold_00" / model_name / "checkpoint.pt"
    scaler_path = checkpoint_path.parents[1] / "neural_scaler.pkl"
    assert sha256(checkpoint_path) == metadata["source_hashes"]["model"]
    with scaler_path.open("rb") as stream:
        scaler = pickle.load(stream)  # Only load the author's trusted local scaler.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["dataset"] == "edgeiiot" and checkpoint["model"] == model_name
    assert np.array_equal(checkpoint["selected_feature_names"], feature_names)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
    from v9_rq4_heldout import DNN, LSTM

    architecture = DNN if model_name == "DNN" else LSTM
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = architecture(len(feature_names), classes).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    def predict(values):
        values = np.asarray(values, dtype=np.float32)
        batch_size = 128 if model_name == "LSTM" else 2048
        output = []
        with torch.inference_mode():
            for start in range(0, len(values), batch_size):
                batch = torch.from_numpy(np.ascontiguousarray(values[start:start + batch_size])).to(device)
                output.append(torch.argmax(model(batch), dim=1).cpu().numpy().astype(np.int16))
        return np.concatenate(output)

    return predict, scaler


def analyze_one(research_root: Path, model_name: str, draws: np.ndarray,
                heldout_context: dict | None = None, output: Path | None = None) -> dict:
    fold = research_root / "revision_runs"
    xai = fold / "xai_full_v1"
    checkpoint_dir = xai / "rq4_fidelity_v1" / "checkpoints_v1" / "edgeiiot" / "seed_00" / "fold_00" / model_name
    checkpoint_path = checkpoint_dir / "fidelity_checkpoint.npz"
    metadata = json.loads((checkpoint_dir / "metadata.json").read_text(encoding="utf-8"))
    assert sha256(checkpoint_path) == metadata["checkpoint_sha256"]
    reference_path = xai / "reference_transforms" / "edgeiiot" / "seed_00" / "fold_00" / "reference_matrices.npz"
    assert sha256(reference_path) == metadata["source_hashes"]["reference"]
    preprocessor_path = fold / "classical_full_v1" / "edgeiiot" / "seed_00" / "fold_00" / "preprocessing.pkl"
    with preprocessor_path.open("rb") as stream:
        split = pickle.load(stream)  # Only load the author's trusted local preprocessing artifact.
    with np.load(checkpoint_path) as saved, np.load(reference_path) as reference:
        assert bool(saved["completed"].item())
        feature_names = saved["feature_names"]
        assert np.array_equal(feature_names, reference["selected_feature_names"])
        assert np.array_equal(saved["reference_indices"], reference["absolute_indices"])
        assert np.array_equal(saved["reference_classes"], reference["class_indices"])
        x_classical = reference["X_classical"].astype(np.float32)
        x_model = reference["X_neural" if model_name in ("DNN", "LSTM") else "X_classical"].astype(np.float32)
        y_true = saved["reference_classes"].astype(np.int16)
        classes = saved["clean_probabilities"].shape[1]
        groups = categorical_groups(split["preprocessor"], feature_names)
        all_categorical = np.concatenate(list(groups.values()))
        assert len(all_categorical) == 30 and len(feature_names) == 60
        assert np.isin(x_classical[:, all_categorical], [0.0, 1.0]).all()
        predict, scaler = predictor(research_root, model_name, feature_names, classes, metadata)
        assert np.array_equal(predict(x_model), saved["clean_predictions"]), model_name
        training_means = (np.asarray(scaler.mean_, dtype=np.float32) if scaler is not None
                          else saved["fill_values"].astype(np.float32))
        if scaler is not None:
            np.testing.assert_allclose(scaler.transform(x_classical), x_model, atol=2e-6, rtol=2e-6)
        clean_f1 = f1_score(y_true, saved["clean_predictions"], average="macro", zero_division=0)
        metrics = pd.read_csv(checkpoint_dir / "fidelity_metrics.csv")
        row = {"dataset": "edgeiiot", "model": model_name, "reference_rows": len(y_true),
               "primary_k": K, "clean_f1_macro": clean_f1,
               "source_checkpoint_sha256": metadata["checkpoint_sha256"],
               "source_reference_sha256": metadata["source_hashes"]["reference"]}
        masked_predictions = {}
        original_by_method = {}
        for method in ("shap", "lime"):
            selected = saved[f"{method}_top_order"][:K]
            original = x_model.copy()
            original[:, selected] = saved["fill_values"][selected]
            original_pred = predict(original)
            assert np.array_equal(original_pred, saved[f"{method}_top_predictions"][K - 1]), (model_name, method)
            original_by_method[method] = original_pred
            reported = metrics.loc[(metrics.method.eq(method.upper())) &
                                   (metrics.ranking.eq("top")) & (metrics.k.eq(K))]
            assert len(reported) == 1
            original_delta = clean_f1 - f1_score(y_true, original_pred,
                                                average="macro", zero_division=0)
            np.testing.assert_allclose(original_delta, reported.delta_f1_macro.iloc[0], atol=1e-12, rtol=0)
            masked, detail = group_valid_mask(x_classical, selected, training_means, groups)
            if scaler is not None:
                masked = scaler.transform(masked.astype(np.float64)).astype(np.float32)
            valid_predictions = predict(masked)
            masked_predictions[method] = valid_predictions
            categorical_selected = [int(i) for i in selected if int(i) in all_categorical]
            physical_original = (scaler.inverse_transform(original) if scaler is not None
                                 else original)
            fractional = (np.any(~(np.isclose(physical_original[:, categorical_selected], 0, atol=1e-8) |
                                   np.isclose(physical_original[:, categorical_selected], 1, atol=1e-8)), axis=1)
                          if categorical_selected else np.zeros(len(y_true), dtype=bool))
            row[f"{method}_selected_categorical_coordinates"] = detail["selected_categorical_coordinates"]
            row[f"{method}_selected_categorical_groups"] = detail["selected_categorical_groups"]
            row[f"{method}_replaced_columns"] = detail["replaced_columns"]
            row[f"{method}_changed_columns_per_row_mean"] = detail["changed_columns_per_row_mean"]
            row[f"{method}_original_fractional_rows"] = int(np.count_nonzero(fractional))
            row[f"{method}_original_delta_f1_macro"] = original_delta
            row[f"{method}_group_valid_delta_f1_macro"] = clean_f1 - f1_score(
                y_true, valid_predictions, average="macro", zero_division=0)
        contrast = row["shap_group_valid_delta_f1_macro"] - row["lime_group_valid_delta_f1_macro"]
        row["original_shap_minus_lime"] = row["shap_original_delta_f1_macro"] - row["lime_original_delta_f1_macro"]
        row["group_valid_shap_minus_lime"] = contrast
        clean_boot = macro_f1_draws(y_true, saved["clean_predictions"], draws, classes)
        original_shap_boot = macro_f1_draws(y_true, original_by_method["shap"], draws, classes)
        original_lime_boot = macro_f1_draws(y_true, original_by_method["lime"], draws, classes)
        # Match the locked archive's float32 per-series estimates before subtraction.
        original_boot = ((clean_boot - original_shap_boot).astype(np.float32) -
                         (clean_boot - original_lime_boot).astype(np.float32)).astype(np.float32)
        original_low, original_high = np.quantile(original_boot, [0.025, 0.975])
        published = pd.read_csv(xai / "rq4_fidelity_v1" / "clustered_bootstrap" /
                                "results" / "paired_contrast_ci.csv")
        published = published.loc[(published.dataset.eq("edgeiiot")) &
                                  (published.model.eq(model_name)) &
                                  (published.contrast.eq("SHAP_top_minus_LIME_top")) &
                                  (published.metric.eq("delta_f1_macro"))]
        assert len(published) == 1
        np.testing.assert_allclose([row["original_shap_minus_lime"], original_low, original_high],
                                   published[["observed", "ci_lower", "ci_upper"]].iloc[0].to_numpy(dtype=float),
                                   atol=1e-12, rtol=0)
        row["original_difference_ci_lower"] = float(original_low)
        row["original_difference_ci_upper"] = float(original_high)
        shap_boot = macro_f1_draws(y_true, masked_predictions["shap"], draws, classes)
        lime_boot = macro_f1_draws(y_true, masked_predictions["lime"], draws, classes)
        differences = ((clean_boot - shap_boot).astype(np.float32) -
                       (clean_boot - lime_boot).astype(np.float32)).astype(np.float32)
        low, high = np.quantile(differences, [0.025, 0.975])
        row["group_valid_difference_ci_lower"] = float(low)
        row["group_valid_difference_ci_upper"] = float(high)
        row["group_valid_direction"] = ("SHAP" if low > 0 else "LIME" if high < 0 else "inconclusive")
        if heldout_context is not None:
            assert output is not None
            assert np.array_equal(feature_names, heldout_context["feature_names"])
            test_indices = heldout_context["test_indices"]
            lookup = pd.Index(test_indices).get_indexer(saved["reference_indices"])
            assert len(np.unique(lookup)) == 500 and np.all(lookup >= 0)
            keep = np.ones(len(test_indices), dtype=bool)
            keep[lookup] = False
            group_hashes = heldout_context["group_hashes"]
            keep &= ~np.isin(group_hashes, group_hashes[lookup])
            heldout_values = heldout_context["values"][keep]
            heldout_labels = heldout_context["labels"][keep]
            heldout_groups = group_hashes[keep]
            old_path = fold / "v10_rq4_heldout_corrected_v1" / "edgeiiot" / model_name / "predictions.npz"
            old_metadata = json.loads(old_path.with_name("metrics.json").read_text(encoding="utf-8"))
            assert sha256(old_path) == old_metadata["predictions_sha256"]
            with np.load(old_path) as old:
                assert np.array_equal(test_indices[keep], old["test_indices"])
                assert np.array_equal(heldout_labels, old["labels"])
                assert np.array_equal(heldout_groups, old["feature_group_hashes"])
                model_values = (scaler.transform(heldout_values.astype(np.float64)).astype(np.float32)
                                if scaler is not None else heldout_values)
                assert np.array_equal(predict(model_values), old["clean"])
                original_heldout = {}
                valid_heldout = {}
                for method in ("shap", "lime"):
                    selected = saved[f"{method}_top_order"][:K]
                    original_mask = model_values.copy()
                    original_mask[:, selected] = saved["fill_values"][selected]
                    original_pred = predict(original_mask)
                    assert np.array_equal(original_pred, old[f"{method}_top_order"])
                    original_heldout[method] = original_pred
                    valid_mask, _ = group_valid_mask(heldout_values, selected, training_means, groups)
                    if scaler is not None:
                        valid_mask = scaler.transform(valid_mask.astype(np.float64)).astype(np.float32)
                    valid_heldout[method] = predict(valid_mask)
                clean_heldout_f1 = f1_score(heldout_labels, old["clean"],
                                            average="macro", labels=np.arange(classes), zero_division=0)
            original_heldout_contrast = (
                f1_score(heldout_labels, original_heldout["lime"], average="macro",
                         labels=np.arange(classes), zero_division=0) -
                f1_score(heldout_labels, original_heldout["shap"], average="macro",
                         labels=np.arange(classes), zero_division=0))
            np.testing.assert_allclose(original_heldout_contrast,
                                       old_metadata["shap_minus_lime_delta_f1_macro"], atol=1e-12, rtol=0)
            valid_shap_f1 = f1_score(heldout_labels, valid_heldout["shap"],
                                     average="macro", labels=np.arange(classes), zero_division=0)
            valid_lime_f1 = f1_score(heldout_labels, valid_heldout["lime"],
                                     average="macro", labels=np.arange(classes), zero_division=0)
            old_boot, valid_boot = heldout_group_bootstrap(
                heldout_labels, original_heldout["shap"], original_heldout["lime"],
                valid_heldout["shap"], valid_heldout["lime"], heldout_groups, classes)
            original_archive = fold / "v10_rq4_heldout_corrected_v1" / "rq4_heldout_k5_bootstrap_estimates.npz"
            with np.load(original_archive) as archive:
                np.testing.assert_allclose(old_boot, archive[f"edgeiiot_{model_name}"], atol=1e-14, rtol=0)
            valid_low, valid_high = np.quantile(valid_boot, [0.025, 0.975])
            row.update({
                "heldout_rows": len(heldout_labels),
                "heldout_feature_groups": len(np.unique(heldout_groups)),
                "heldout_clean_f1_macro": clean_heldout_f1,
                "heldout_original_shap_minus_lime": original_heldout_contrast,
                "heldout_group_valid_shap_delta_f1_macro": clean_heldout_f1 - valid_shap_f1,
                "heldout_group_valid_lime_delta_f1_macro": clean_heldout_f1 - valid_lime_f1,
                "heldout_group_valid_shap_minus_lime": valid_lime_f1 - valid_shap_f1,
                "heldout_group_valid_ci_lower": float(valid_low),
                "heldout_group_valid_ci_upper": float(valid_high),
                "heldout_group_valid_direction": ("SHAP" if valid_low > 0 else
                                                  "LIME" if valid_high < 0 else "inconclusive"),
                "heldout_original_predictions_sha256": old_metadata["predictions_sha256"],
            })
            predictions_path = output / f"edgeiiot_{model_name}_group_valid_heldout_predictions.npz"
            predictions_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(predictions_path, test_indices=test_indices[keep],
                                labels=heldout_labels, feature_group_hashes=heldout_groups,
                                shap=valid_heldout["shap"], lime=valid_heldout["lime"])
            row["heldout_group_valid_predictions_sha256"] = sha256(predictions_path)
        return row


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False, newline="") as stream:
        temporary = Path(stream.name)
        frame.to_csv(stream, index=False, float_format="%.17g")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--heldout", action="store_true",
                        help="Also evaluate on non-overlapping held-out feature groups")
    args = parser.parse_args()
    root = args.research_root.resolve()
    output = (args.output or root / "revision_runs" / "rq4_categorical_mask_sensitivity_v1").resolve()
    draw_path = (root / "revision_runs" / "xai_full_v1" / "rq1_perturbation_v1" /
                 "shap_stability_analysis_v1" / "clustered_bootstrap" / "reference_cluster_draws.npz")
    with np.load(draw_path) as saved:
        draws = saved["draw_indices"]
    assert draws.shape == (10000, 500)
    heldout_context = load_heldout_context(root) if args.heldout else None
    rows = []
    for model_name in args.models:
        row = analyze_one(root, model_name, draws, heldout_context, output)
        rows.append(row)
        print(model_name, "original", f"{row['original_shap_minus_lime']:.6f}",
              "group-valid", f"{row['group_valid_shap_minus_lime']:.6f}",
              row["group_valid_direction"],
              ("held-out " + f"{row['heldout_group_valid_shap_minus_lime']:.6f} " +
               row["heldout_group_valid_direction"] if args.heldout else ""), flush=True)
    results_path = output / "edgeiiot_group_valid_k5.csv"
    atomic_csv(results_path, pd.DataFrame(rows))
    manifest = {
        "analysis": "post_hoc_group_valid_rq4_masking_sensitivity",
        "scope": "edgeiiot_seed_00_fold_00_500_reference_rows_k5",
        "models": args.models,
        "bootstrap_draws_sha256": sha256(draw_path),
        "bootstrap_repetitions": len(draws),
        "result_sha256": sha256(results_path),
        "result_rows": len(rows),
        "interpretation": "Replacing a selected one-hot coordinate changes its entire raw-category group; this is not the original five-coordinate estimand.",
        "heldout": args.heldout,
        "source_root": str(root),
    }
    output.joinpath("manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Saved", results_path)


if __name__ == "__main__":
    main()
