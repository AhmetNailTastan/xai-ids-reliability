"""Audit and summarize the locked 100-row RQ4 checkpoint sensitivity runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import v9_rq4_heldout as base
import v9_rq4_heldout_bootstrap as prior
import z1_rq4_multicheckpoint as run


ROOT = base.ROOT
OUTPUT = run.OUTPUT
REFERENCE = (ROOT / "revision_runs" / "v10_rq4_heldout_corrected_v1" /
             "rq4_heldout_k5_clustered_ci.csv")
REPETITIONS = 10_000
CHUNK = 50
COLUMNS = ("dataset", "seed", "model", "ranking_rows", "heldout_rows",
           "feature_groups", "clean_f1_macro", "shap_top_delta_f1_macro",
           "lime_top_delta_f1_macro", "shap_minus_lime", "ci_lower", "ci_upper",
           "favored_method", "structural_tie", "bootstrap_repetitions",
           "explanations_sha256", "curves_sha256", "predictions_sha256")


def group_dir(dataset: str, seed: int, model: str) -> Path:
    return OUTPUT / dataset / f"seed_{seed:02d}" / model


def verify_group(dataset: str, seed: int, model: str,
                 ranking_target: str = "all_class") -> tuple[dict, dict]:
    folder = group_dir(dataset, seed, model)
    prefix = "heldout" if ranking_target == "all_class" else "heldout_true_class"
    explanation_path = folder / "explanations.npz"
    explanation_manifest = folder / "explanations_manifest.json"
    curves_path = folder / f"{prefix}_k1_20.csv"
    predictions_path = folder / f"{prefix}_k5_predictions.npz"
    heldout_manifest = folder / f"{prefix}_manifest.json"
    e_meta = json.loads(explanation_manifest.read_text(encoding="utf-8"))
    h_meta = json.loads(heldout_manifest.read_text(encoding="utf-8"))
    hashes = {"explanations_sha256": base.sha256(explanation_path),
              "curves_sha256": base.sha256(curves_path),
              "predictions_sha256": base.sha256(predictions_path)}
    assert hashes["explanations_sha256"] == e_meta["checkpoint_sha256"]
    assert hashes["explanations_sha256"] == h_meta["explanations_sha256"]
    assert hashes["curves_sha256"] == h_meta["metrics_sha256"]
    assert hashes["predictions_sha256"] == h_meta["predictions_sha256"]
    original_hash = base.sha256(run.PROTOCOL / "protocol.json")
    assert e_meta["protocol_sha256"] == h_meta["protocol_sha256"] == original_hash
    assert e_meta["reference_indices"] == list(map(int, e_meta["reference_indices"]))
    assert h_meta["ranking_rows"] == 100 and h_meta["primary_k"] == 5
    if ranking_target == "true_class":
        assert h_meta["ranking_target"] == ranking_target
        assert h_meta["amendment_sha256"] == base.sha256(
            OUTPUT / "ranking_target_amendment.json")
        if "random_baseline_reused_sha256" in h_meta:
            assert h_meta["random_baseline_reused_sha256"] == base.sha256(
                folder / "heldout_k1_20.csv")
    for relative, expected in e_meta["sources"].items():
        assert base.sha256(ROOT / relative) == expected, relative
    with np.load(explanation_path, allow_pickle=False) as saved:
        assert saved["shap_completed"].all() and saved["lime_completed"].all()
        assert len(saved["reference_indices"]) == 100
        assert np.array_equal(saved["reference_indices"], e_meta["reference_indices"])
        assert np.array_equal(saved["feature_names"], h_meta["feature_names"])
        indices = np.arange(len(saved["feature_names"]))
        for method in ("shap", "lime"):
            signed = saved[f"{method}_signed"].astype(np.float64)
            assert signed.shape[0] == 100 and np.isfinite(signed).all()
            if ranking_target == "all_class":
                importance = np.mean(np.abs(signed), axis=1).mean(axis=0)
            else:
                class_indices = saved["reference_classes"].astype(np.int64)
                importance = np.mean(np.abs(
                    signed[np.arange(100), class_indices]), axis=0)
            assert np.array_equal(np.lexsort((indices, -importance)),
                                  h_meta["rankings"][method])
            assert np.array_equal(np.lexsort((indices, importance)),
                                  h_meta["bottom_rankings"][method])
    curves = pd.read_csv(curves_path)
    assert len(curves) == 680
    assert set(curves.k) == set(range(1, 21))
    assert curves.groupby("k").size().eq(34).all()
    assert curves.heldout_rows.nunique() == 1
    if ranking_target == "true_class":
        all_class = pd.read_csv(folder / "heldout_k1_20.csv")
        keys = ["k", "condition", "repeat"]
        target_random = curves.loc[curves.condition.eq("random")].set_index(keys)
        all_random = all_class.loc[all_class.condition.eq("random")].set_index(keys)
        assert target_random.index.equals(all_random.index)
        assert np.allclose(target_random["masked_f1_macro"],
                           all_random["masked_f1_macro"], atol=1e-12, rtol=0)
    with np.load(predictions_path, allow_pickle=False) as saved:
        labels = saved["labels"].astype(np.int16)
        shap_pred = saved["shap_top"].astype(np.int16)
        lime_pred = saved["lime_top"].astype(np.int16)
        clean_pred = saved["clean"].astype(np.int16)
        groups = saved["feature_group_hashes"].copy()
        test_indices = saved["test_indices"].copy()
    assert len(labels) == h_meta["heldout_rows"] == len(groups) == len(test_indices)
    assert len(np.unique(test_indices)) == len(labels)
    assert len(np.unique(groups)) > 0
    classes = int(np.unique(labels).size)
    assert np.array_equal(np.unique(labels), np.arange(classes))
    clean_f1 = f1_score(labels, clean_pred, average="macro", labels=np.arange(classes))
    shap_f1 = f1_score(labels, shap_pred, average="macro", labels=np.arange(classes))
    lime_f1 = f1_score(labels, lime_pred, average="macro", labels=np.arange(classes))
    for condition, value in (("shap_top", shap_f1), ("lime_top", lime_f1)):
        row = curves.loc[curves.k.eq(5) & curves.condition.eq(condition)]
        assert len(row) == 1
        assert abs(float(row.iloc[0].clean_f1_macro) - clean_f1) < 1e-12
        assert abs(float(row.iloc[0].masked_f1_macro) - value) < 1e-12
        assert abs(float(row.iloc[0].delta_f1_macro) - (clean_f1 - value)) < 1e-12
    assert np.isfinite(curves[["clean_f1_macro", "masked_f1_macro",
                               "delta_f1_macro"]].to_numpy()).all()
    evidence = {"labels": labels, "shap": shap_pred, "lime": lime_pred,
                "groups": groups, "classes": classes,
                "clean_f1": clean_f1, "shap_f1": shap_f1, "lime_f1": lime_f1}
    return hashes, evidence


def bootstrap(dataset: str, seed: int, model: str, evidence: dict,
              hashes: dict, ranking_target: str = "all_class") -> dict:
    folder = group_dir(dataset, seed, model)
    prefix = "paired_k5" if ranking_target == "all_class" else "paired_true_class_k5"
    result_path = folder / f"{prefix}_bootstrap.npz"
    manifest_path = folder / f"{prefix}_bootstrap.json"
    if manifest_path.exists():
        saved_meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert saved_meta["input_sha256"] == hashes
        assert saved_meta["estimates_sha256"] == base.sha256(result_path)
        with np.load(result_path, allow_pickle=False) as saved:
            estimates = saved["shap_minus_lime"]
        assert estimates.shape == (REPETITIONS,) and np.isfinite(estimates).all()
        return saved_meta["row"]
    labels, shap_pred, lime_pred, groups = (evidence[key]
                                           for key in ("labels", "shap", "lime", "groups"))
    classes = evidence["classes"]
    group_values, inverse = np.unique(groups, return_inverse=True)
    assert len(group_values) < 65_536
    count = len(group_values)
    shap_code = labels.astype(np.int32) * classes + shap_pred
    lime_code = labels.astype(np.int32) * classes + lime_pred
    class_cells = classes * classes
    rng = np.random.default_rng(20260928 + (0 if dataset == "cicids2017" else 10) + seed)
    estimates = np.empty(REPETITIONS, dtype=np.float64)
    for start in range(0, REPETITIONS, CHUNK):
        size = min(CHUNK, REPETITIONS - start)
        offsets = np.arange(size, dtype=np.int64)[:, None]
        draws = rng.integers(0, count, size=(size, count), dtype=np.uint16)
        weights = np.bincount((draws.astype(np.int64) + offsets * count).ravel(),
                              minlength=size * count).reshape(size, count)
        row_weights = weights[:, inverse]
        confusion_shap = np.bincount(
            (shap_code[None, :] + offsets * class_cells).ravel(),
            weights=row_weights.ravel(), minlength=size * class_cells,
        ).reshape(size, classes, classes)
        confusion_lime = np.bincount(
            (lime_code[None, :] + offsets * class_cells).ravel(),
            weights=row_weights.ravel(), minlength=size * class_cells,
        ).reshape(size, classes, classes)
        estimates[start:start + size] = (
            prior.macro_f1_from_confusion(confusion_lime) -
            prior.macro_f1_from_confusion(confusion_shap))
    assert np.isfinite(estimates).all()
    observed = evidence["lime_f1"] - evidence["shap_f1"]
    low, high = np.quantile(estimates, [0.025, 0.975])
    direction = "SHAP" if low > 0 else "LIME" if high < 0 else "inconclusive"
    row = dict(zip(COLUMNS, (dataset, seed, model, 100, len(labels), count,
                             evidence["clean_f1"], evidence["clean_f1"] - evidence["shap_f1"],
                             evidence["clean_f1"] - evidence["lime_f1"], observed,
                             float(low), float(high), direction,
                             bool(np.all(estimates == 0)), REPETITIONS,
                             hashes["explanations_sha256"], hashes["curves_sha256"],
                             hashes["predictions_sha256"])))
    run.atomic_npz(result_path, shap_minus_lime=estimates)
    run.atomic_json(manifest_path, {"input_sha256": hashes,
                                    "estimates_sha256": base.sha256(result_path),
                                    "bootstrap_seed": 20260928 + (0 if dataset == "cicids2017" else 10) + seed,
                                    "bootstrap_repetitions": REPETITIONS,
                                    "unit": "unique_heldout_feature_vector_group",
                                    "row": row})
    print("SAVED", dataset, seed, model, direction,
          f"{observed:+.5f}", f"[{low:+.5f}, {high:+.5f}]", flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--ranking-target", choices=("all_class", "true_class"),
                        default="all_class")
    args = parser.parse_args()
    prefix = "" if args.ranking_target == "all_class" else "true_class_"
    reference = pd.read_csv(REFERENCE)
    assert len(reference) == 18
    rows = []
    missing = []
    for dataset in ("cicids2017", "edgeiiot"):
        for seed in run.SEEDS:
            for model in base.MODELS:
                folder = group_dir(dataset, seed, model)
                manifest_name = ("heldout_manifest.json" if args.ranking_target == "all_class"
                                 else "heldout_true_class_manifest.json")
                if not (folder / manifest_name).exists():
                    missing.append((dataset, seed, model))
                    continue
                hashes, evidence = verify_group(dataset, seed, model,
                                                args.ranking_target)
                rows.append(bootstrap(dataset, seed, model, evidence, hashes,
                                      args.ranking_target))
    if missing and not args.allow_partial:
        raise AssertionError(f"Missing {len(missing)} checkpoints: {missing}")
    if not rows:
        print("No complete checkpoints")
        return
    result = pd.DataFrame(rows, columns=COLUMNS)
    result.insert(0, "ranking_target", args.ranking_target)
    if args.ranking_target == "all_class":
        result = result.merge(reference[["dataset", "model", "shap_minus_lime_observed",
                                          "favored_method"]], on=["dataset", "model"],
                              validate="many_to_one", suffixes=("", "_reference"))
        result = result.rename(columns={"shap_minus_lime_observed": "reference_500_row_difference",
                                        "favored_method_reference": "reference_500_row_direction"})
        result["same_direction_as_reference"] = (result.favored_method ==
                                                  result.reference_500_row_direction)
    aggregations = dict(
        completed_checkpoints=("seed", "size"),
        minimum_difference=("shap_minus_lime", "min"),
        maximum_difference=("shap_minus_lime", "max"),
        shap_favored=("favored_method", lambda s: int((s == "SHAP").sum())),
        lime_favored=("favored_method", lambda s: int((s == "LIME").sum())),
        inconclusive=("favored_method", lambda s: int((s == "inconclusive").sum())),
    )
    if args.ranking_target == "all_class":
        aggregations["same_as_reference"] = ("same_direction_as_reference", "sum")
    summary = (result.groupby(["dataset", "model"], sort=True)
               .agg(**aggregations).reset_index())
    if not missing:
        assert len(result) == 72 and summary.completed_checkpoints.eq(4).all()
    target = OUTPUT / f"{prefix}checkpoint_k5_ci.csv"
    summary_path = OUTPUT / f"{prefix}checkpoint_direction_summary.csv"
    result.to_csv(target, index=False, float_format="%.17g")
    summary.to_csv(summary_path, index=False, float_format="%.17g")
    run.atomic_json(OUTPUT / f"{prefix}analysis_manifest.json", {
        "status": "complete" if not missing else "partial",
        "completed_checkpoints": len(result), "missing_checkpoints": missing,
        "ranking_rows_new": 100, "ranking_rows_reference": 500,
        "ranking_target": args.ranking_target,
        "attribution_target_erratum_sha256": base.sha256(
            OUTPUT / "attribution_target_erratum.json"),
        "ranking_amendment_sha256": (base.sha256(OUTPUT / "ranking_target_amendment.json")
                                      if args.ranking_target == "true_class" else None),
        "interpretation": (
            "RQ4-compatible all-class aggregation; descriptive multi-checkpoint sensitivity, "
            "not a matched 500-row replication"
            if args.ranking_target == "all_class" else
            "Post-pilot exploratory true-class attribution target; not directly comparable "
            "with the original RQ4 all-class ranking"
        ),
        "checkpoint_csv_sha256": base.sha256(target),
        "summary_csv_sha256": base.sha256(summary_path),
        "reference_csv_sha256": (base.sha256(REFERENCE)
                                    if args.ranking_target == "all_class" else None),
        "background_addendum_sha256": base.sha256(OUTPUT / "background_addendum.json"),
    })
    print("ANALYSIS", len(result), "/72 checkpoints", len(missing), "missing")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
