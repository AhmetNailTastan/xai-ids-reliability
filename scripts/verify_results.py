"""Verify paper result assets and the descriptive OOS summary schema."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "results"
EXPECTED_MANIFEST_SHA256 = "ac9baa5046108eb2d2983ea2a97a438d3e3989d3490c1bc2e9b17f3e2ad89c05"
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


def verify(root: Path = ROOT) -> dict[str, int]:
    root = root.resolve()
    manifest_path = root / "asset_manifest.json"
    if sha256(manifest_path) != EXPECTED_MANIFEST_SHA256:
        raise ValueError("Paper asset manifest SHA-256 mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assets = manifest["files"]
    if len(assets) != 14 or len({asset["path"] for asset in assets}) != 14:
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

    return {"assets": len(assets), "csvs": len(EXPECTED_CSV_ROWS), "figures": 4}


if __name__ == "__main__":
    print("Paper result assets verified:", verify())
