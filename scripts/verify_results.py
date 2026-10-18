"""Verify paper result assets and out-of-sample analysis summaries."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "results"
EXPECTED_MANIFEST_SHA256 = "2bc82334f010d2414617794a0403eabaec47aec674c177b65524aa1494d5a916"
EXPECTED_CSV_ROWS = {
    "figure_sources/rq1_all_instance_metrics.csv": 324,
    "figure_sources/rq3_model_vertex_metrics.csv": 7200,
    "figure_sources/rq3_table_05.csv": 5,
    "figure_sources/rq4_deletion_curves.csv": 2880,
    "figure_sources/rq5_all_instance_metrics.csv": 972,
    "oos_sensitivity/rq2_oos_pairwise_descriptive.csv": 72,
    "oos_sensitivity/rq3_oos_correlation_descriptive.csv": 5,
    "oos_sensitivity/rq3_oos_vertex_descriptive.csv": 828,
    "oos_sensitivity/rq5_perturbed_coordinates.csv": 18,
    "rq3_oos_inference/rq3_oos_seed_bootstrap_ci.csv": 20,
    "rq3_oos_inference/rq3_oos_leave_one_seed_out.csv": 180,
    "rq3_oos_inference/rq3_oos_nine_seed_vertices.csv": 810,
    "rq4_mask_sensitivity/edgeiiot_group_valid_k5.csv": 9,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        rank = (start + 1 + stop) / 2
        for index in order[start:stop]:
            ranks[index] = rank
        start = stop
    return ranks


def correlation_from_vertices(rows: list[dict[str, str]], estimand: str) -> float:
    ordered = sorted(rows, key=lambda row: (row["dataset"], row["model"],
                                              int(row["seed"]), int(row["fold"])))
    x = [float(row["f1_macro"]) for row in ordered]
    y = [float(row["oos_stability"]) for row in ordered]
    if estimand.startswith("within_algorithm_centered"):
        for start in range(0, len(rows), 45):
            x_mean = statistics.mean(x[start:start + 45])
            y_mean = statistics.mean(y[start:start + 45])
            x[start:start + 45] = [value - x_mean for value in x[start:start + 45]]
            y[start:start + 45] = [value - y_mean for value in y[start:start + 45]]
    if estimand.endswith("spearman"):
        x, y = average_ranks(x), average_ranks(y)
    return statistics.correlation(x, y)


def verify(root: Path = ROOT) -> dict[str, int]:
    root = root.resolve()
    manifest_path = root / "asset_manifest.json"
    if sha256(manifest_path) != EXPECTED_MANIFEST_SHA256:
        raise ValueError("Paper asset manifest SHA-256 mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assets = manifest["files"]
    if len(assets) != 18 or len({asset["path"] for asset in assets}) != 18:
        raise ValueError("Paper asset inventory is incomplete or duplicated")

    for asset in assets:
        relative = Path(asset["path"])
        path = (root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(root):
            raise ValueError(f"Unsafe asset path: {relative}")
        if not path.is_file() or path.stat().st_size != asset["bytes"]:
            raise ValueError(f"Missing or wrong-size paper asset: {relative}")
        if sha256(path) != asset["sha256"]:
            raise ValueError(f"Paper asset SHA-256 mismatch: {relative}")

    for name, expected in EXPECTED_CSV_ROWS.items():
        actual = len(csv_rows(root / name))
        if actual != expected:
            raise ValueError(f"Expected {expected} rows in {name}; found {actual}")

    rq2 = csv_rows(root / "oos_sensitivity/rq2_oos_pairwise_descriptive.csv")
    if len({(row["dataset"], row["model"], row["metric"]) for row in rq2}) != 72:
        raise ValueError("RQ2 both-OOS metric keys are duplicated")
    if any(
        int(row["reference_rows"]) != 100
        or int(row["oos_pairs_per_row"]) != 45
        or int(row["oos_pair_row_values"]) != 4500
        or int(row["oos_finite_values"]) != 4500
        for row in rq2
    ):
        raise ValueError("RQ2 both-OOS pair support differs from the manuscript")
    rq2_primary = defaultdict(list)
    for row in rq2:
        if row["metric"] == "union_instance_spearman":
            rq2_primary[row["dataset"]].append(float(row["oos_mean"]))
    for dataset, (expected_mean, expected_sd) in {
        "edgeiiot": (0.945, 0.069),
        "cicids2017": (0.914, 0.093),
    }.items():
        values = rq2_primary[dataset]
        if len(values) != 9 or (
            round(statistics.mean(values), 3), round(statistics.stdev(values), 3)
        ) != (expected_mean, expected_sd):
            raise ValueError(f"RQ2 Table 2 both-OOS summary differs for {dataset}")

    rq3 = csv_rows(root / "oos_sensitivity/rq3_oos_correlation_descriptive.csv")
    expected_vertices = {
        "edgeiiot_all_models": 414,
        "cicids2017_all_models": 414,
        "edgeiiot_without_lr": 368,
        "cicids2017_without_lr": 368,
        "combined_without_lr": 736,
    }
    if {row["scope_name"]: int(row["model_vertices"]) for row in rq3} != expected_vertices:
        raise ValueError("RQ3 both-OOS vertex support differs from the manuscript")
    rq3_by_scope = {row["scope_name"]: row for row in rq3}
    for scope, (expected_marginal, expected_centered) in {
        "edgeiiot_all_models": (-0.330, 0.005),
        "cicids2017_all_models": (-0.298, 0.028),
    }.items():
        row = rq3_by_scope[scope]
        actual = (
            round(float(row["marginal_pearson_r"]), 3),
            round(float(row["within_algorithm_centered_pearson_r"]), 3),
        )
        if actual != (expected_marginal, expected_centered):
            raise ValueError(f"RQ3 both-OOS manuscript values differ for {scope}")
    vertices = csv_rows(root / "oos_sensitivity/rq3_oos_vertex_descriptive.csv")
    group_counts = Counter((row["dataset"], row["model"]) for row in vertices)
    if len(group_counts) != 18 or set(group_counts.values()) != {46}:
        raise ValueError("RQ3 both-OOS vertex groups differ from the manuscript")

    inference_root = root / "rq3_oos_inference"
    inference = csv_rows(inference_root / "rq3_oos_seed_bootstrap_ci.csv")
    new_vertices = csv_rows(inference_root / "rq3_oos_nine_seed_vertices.csv")
    loo = csv_rows(inference_root / "rq3_oos_leave_one_seed_out.csv")
    new_counts = Counter((row["dataset"], row["model"]) for row in new_vertices)
    if len(new_counts) != 18 or set(new_counts.values()) != {45}:
        raise ValueError("RQ3 nine-seed held-out vertices are incomplete")
    if {int(row["seed"]) for row in new_vertices} != set(range(1, 10)):
        raise ValueError("RQ3 held-out seed set differs from the manuscript")
    if any(int(row["seed_clusters"]) != 9 or int(row["bootstrap_repetitions"]) != 10000
           for row in inference):
        raise ValueError("RQ3 held-out bootstrap design differs from the manuscript")
    by_scope = {(row["scope_name"], row["estimand"]): row for row in inference}
    if len(by_scope) != 20:
        raise ValueError("RQ3 held-out scope grid is duplicated")
    for (scope, estimand), row in by_scope.items():
        if scope == "combined_without_lr":
            subset = [item for item in new_vertices if item["model"] != "LR"]
        else:
            dataset = scope.split("_", 1)[0]
            subset = [item for item in new_vertices if item["dataset"] == dataset
                      and ("without_lr" not in scope or item["model"] != "LR")]
        observed = correlation_from_vertices(subset, estimand)
        if abs(observed - float(row["observed_correlation"])) > 1e-12:
            raise ValueError(f"RQ3 vertex correlation differs: {scope} {estimand}")
    for scope, (expected_marginal, expected_centered) in {
        "edgeiiot_all_models": (-0.331, 0.015),
        "cicids2017_all_models": (-0.296, 0.025),
    }.items():
        marginal = by_scope[(scope, "marginal_pearson")]
        centered = by_scope[(scope, "within_algorithm_centered_pearson")]
        if round(float(marginal["observed_correlation"]), 3) != expected_marginal:
            raise ValueError(f"RQ3 held-out marginal result differs for {scope}")
        if round(float(centered["observed_correlation"]), 3) != expected_centered:
            raise ValueError(f"RQ3 held-out centered result differs for {scope}")
        if not (float(centered["ci_lower"]) < 0 < float(centered["ci_upper"])):
            raise ValueError(f"RQ3 centered interval does not include zero for {scope}")
    if len({(row["scope_name"], row["estimand"], row["omitted_seed"]) for row in loo}) != 180:
        raise ValueError("RQ3 leave-one-seed-out keys are duplicated")

    rq4_mask = csv_rows(root / "rq4_mask_sensitivity/edgeiiot_group_valid_k5.csv")
    expected_models = {"CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB"}
    if {row["model"] for row in rq4_mask} != expected_models:
        raise ValueError("RQ4 categorical-mask sensitivity model coverage differs")
    if any(row["dataset"] != "edgeiiot" or int(row["reference_rows"]) != 500
           or int(row["primary_k"]) != 5 or int(row["heldout_rows"]) != 12739
           or int(row["heldout_feature_groups"]) != 12734 for row in rq4_mask):
        raise ValueError("RQ4 categorical-mask sensitivity evaluation support differs")
    if any(int(row[f"{method}_original_fractional_rows"]) != (0 if row["model"] == "LR" else 500)
           for row in rq4_mask for method in ("shap", "lime")):
        raise ValueError("RQ4 fractional one-hot diagnostic differs")
    for row in rq4_mask:
        original = float(row["original_shap_minus_lime"])
        valid = float(row["group_valid_shap_minus_lime"])
        heldout = float(row["heldout_group_valid_shap_minus_lime"])
        if abs(original - (float(row["shap_original_delta_f1_macro"]) -
                           float(row["lime_original_delta_f1_macro"]))) > 1e-12:
            raise ValueError(f"RQ4 original method contrast differs for {row['model']}")
        if abs(valid - (float(row["shap_group_valid_delta_f1_macro"]) -
                        float(row["lime_group_valid_delta_f1_macro"]))) > 1e-12:
            raise ValueError(f"RQ4 group-valid method contrast differs for {row['model']}")
        if abs(heldout - (float(row["heldout_group_valid_shap_delta_f1_macro"]) -
                          float(row["heldout_group_valid_lime_delta_f1_macro"]))) > 1e-12:
            raise ValueError(f"RQ4 held-out group-valid contrast differs for {row['model']}")
        for prefix in ("group_valid", "heldout_group_valid"):
            low = float(row[f"{prefix}_ci_lower"] if prefix == "heldout_group_valid"
                        else row["group_valid_difference_ci_lower"])
            high = float(row[f"{prefix}_ci_upper"] if prefix == "heldout_group_valid"
                         else row["group_valid_difference_ci_upper"])
            direction = "SHAP" if low > 0 else "LIME" if high < 0 else "inconclusive"
            if row[f"{prefix}_direction"] != direction:
                raise ValueError(f"RQ4 {prefix} interval direction differs for {row['model']}")
    xgb = next(row for row in rq4_mask if row["model"] == "XGB")
    if not (float(xgb["original_shap_minus_lime"]) < 0 <
            float(xgb["group_valid_shap_minus_lime"]) and
            float(xgb["heldout_group_valid_shap_minus_lime"]) > 0):
        raise ValueError("RQ4 XGB masking-policy reversal differs from the manuscript")

    return {"assets": len(assets), "csvs": len(EXPECTED_CSV_ROWS), "figures": 4}


if __name__ == "__main__":
    print("Paper result assets verified:", verify())
