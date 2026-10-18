"""Rebuild RQ3 both-held-out correlations under a seed-cluster bootstrap.

The reference explanations were sampled from seed 0 / fold 0. That anchor
contributes only one held-out vertex, while each of seeds 1-9 contributes five.
This analysis excludes the asymmetric anchor and resamples the nine complete
seed clusters. Intervals are conditional on the 100 fixed reference rows and
are exploratory with only nine independent seed clusters.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


DATASETS = ("edgeiiot", "cicids2017")
MODELS = ("CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB")
SCOPES = (
    ("edgeiiot_all_models", ("edgeiiot",), True),
    ("edgeiiot_without_lr", ("edgeiiot",), False),
    ("cicids2017_all_models", ("cicids2017",), True),
    ("cicids2017_without_lr", ("cicids2017",), False),
    ("combined_without_lr", DATASETS, False),
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def test_membership(source: Path, dataset: str, rows: np.ndarray, hashes: dict) -> np.ndarray:
    membership = np.zeros((50, len(rows)), dtype=bool)
    for seed in range(10):
        for fold in range(5):
            path = (source / "revision_runs/classical_full_v1" / dataset
                    / f"seed_{seed:02d}" / f"fold_{fold:02d}" / "preprocessing.pkl")
            hashes[str(path.relative_to(source))] = file_sha256(path)
            # These are trusted, locally generated research checkpoints.
            with path.open("rb") as stream:
                bundle = pickle.load(stream)
            if (bundle["seed"], bundle["fold"], bundle["dataset_key"]) != (seed, fold, dataset):
                raise ValueError(f"Split identity mismatch: {path}")
            membership[seed * 5 + fold] = np.isin(rows, bundle["test_idx"])
    if not np.all(membership.sum(axis=0) == 10):
        raise ValueError(f"Expected one held-out fold per seed: {dataset}")
    if not np.all(membership[0]) or membership[1:5].any():
        raise ValueError(f"Reference rows do not belong to seed-0/fold-0: {dataset}")
    return membership


def pair_matrices(pairs: np.ndarray, values: np.ndarray, membership: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum and count jointly held-out finite similarities for each model dyad."""
    if pairs.shape != (1225, 2) or values.shape != (1225, membership.shape[1]):
        raise ValueError("Unexpected pairwise matrix shape")
    expected = np.asarray(list(itertools.combinations(range(50), 2)))
    if not np.array_equal(pairs, expected):
        raise ValueError("Unexpected pair order")
    sums = np.zeros((50, 50), dtype=np.float64)
    counts = np.zeros((50, 50), dtype=np.int64)
    for pair_index, (left, right) in enumerate(pairs):
        eligible = membership[left] & membership[right] & np.isfinite(values[pair_index])
        count = int(eligible.sum())
        if count:
            total = float(values[pair_index, eligible].sum(dtype=np.float64))
            sums[left, right] = sums[right, left] = total
            counts[left, right] = counts[right, left] = count
    return sums, counts


def weighted_vertex_stability(sums: np.ndarray, counts: np.ndarray, seed_counts: np.ndarray) -> np.ndarray:
    """Rebuild each vertex after weighting its eligible neighbors by seed."""
    if sums.shape != (45, 45) or counts.shape != (45, 45) or seed_counts.shape[1] != 9:
        raise ValueError("Expected nine complete seeds with five folds each")
    by_seed_sum = sums.reshape(45, 9, 5).sum(axis=2)
    by_seed_count = counts.reshape(45, 9, 5).sum(axis=2)
    numerator = seed_counts @ by_seed_sum.T
    denominator = seed_counts @ by_seed_count.T
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def pearson_rows(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean(axis=1, keepdims=True)
    denominator = np.sqrt(np.sum(left * left, axis=1) * np.sum(right * right, axis=1))
    return np.divide(np.sum(left * right, axis=1), denominator,
                     out=np.full(len(left), np.nan), where=denominator > 0)


def correlation_rows(left: np.ndarray, right: np.ndarray, centered: bool, method: str,
                     group_count: int) -> np.ndarray:
    if centered:
        left = left.reshape(len(left), group_count, -1)
        right = right.reshape(len(right), group_count, -1)
        left = (left - left.mean(axis=2, keepdims=True)).reshape(len(left), -1)
        right = (right - right.mean(axis=2, keepdims=True)).reshape(len(right), -1)
    if method == "spearman":
        left = rankdata(left, axis=1, method="average")
        right = rankdata(right, axis=1, method="average")
    return pearson_rows(left, right)


def group_inputs(source: Path, hashes: dict) -> tuple[dict, pd.DataFrame]:
    perf_path = (source / "revision_runs/xai_full_v1/rq3_f1_xai_correlation_v1"
                 / "protocol/rq3_model_performance_registry.csv")
    hashes[str(perf_path.relative_to(source))] = file_sha256(perf_path)
    performance = pd.read_csv(perf_path)
    if len(performance) != 900:
        raise ValueError("Incomplete performance registry")
    vertex_path = source / "revision_runs/v9_source_sensitivity_v1/rq3_oos_vertex_descriptive.csv"
    hashes[str(vertex_path.relative_to(source))] = file_sha256(vertex_path)
    reference_vertices = pd.read_csv(vertex_path)
    if len(reference_vertices) != 828:
        raise ValueError("Incomplete OOS vertex reference")

    groups = {}
    for dataset in DATASETS:
        first = (source / "revision_runs/xai_full_v1/rq2_pairwise/results"
                 / dataset / "DT/pairwise_metrics.npz")
        with np.load(first, allow_pickle=False) as saved:
            rows = saved["absolute_indices"].copy()
        if len(rows) != 100 or len(np.unique(rows)) != 100:
            raise ValueError(f"Unexpected reference rows: {dataset}")
        membership = test_membership(source, dataset, rows, hashes)
        for model in MODELS:
            path = (source / "revision_runs/xai_full_v1/rq2_pairwise/results"
                    / dataset / model / "pairwise_metrics.npz")
            hashes[str(path.relative_to(source))] = file_sha256(path)
            with np.load(path, allow_pickle=False) as saved:
                if not np.array_equal(saved["absolute_indices"], rows):
                    raise ValueError(f"Reference row mismatch: {dataset} {model}")
                if not np.array_equal(saved["model_seeds"], np.repeat(np.arange(10), 5)):
                    raise ValueError(f"Model seed order mismatch: {dataset} {model}")
                if not np.array_equal(saved["model_folds"], np.tile(np.arange(5), 10)):
                    raise ValueError(f"Model fold order mismatch: {dataset} {model}")
                sums, counts = pair_matrices(saved["pair_indices"],
                                             saved["union_instance_spearman"], membership)
            full_sum = sums.sum(axis=1)
            full_count = counts.sum(axis=1)
            reference = (reference_vertices.query("dataset == @dataset and model == @model")
                         .sort_values(["seed", "fold"]))
            active = np.flatnonzero(full_count)
            if len(reference) != 46 or not np.array_equal(active, np.r_[0, np.arange(5, 50)]):
                raise ValueError(f"Unexpected OOS vertex support: {dataset} {model}")
            if not np.array_equal(reference.oos_pair_row_values.to_numpy(), full_count[active]):
                raise ValueError(f"OOS pair counts disagree: {dataset} {model}")
            difference = np.max(np.abs(reference.oos_stability.to_numpy()
                                       - full_sum[active] / full_count[active]))
            if difference > 1e-12:
                raise ValueError(f"OOS vertex reconstruction differs by {difference}: {dataset} {model}")
            perf = (performance.query("dataset == @dataset and model == @model")
                    .sort_values(["seed", "fold"]))
            if len(perf) != 50 or not np.array_equal(perf.seed.to_numpy(), np.repeat(np.arange(10), 5)):
                raise ValueError(f"Performance identity mismatch: {dataset} {model}")
            nine_sums = sums[5:, 5:]
            nine_counts = counts[5:, 5:]
            static_count = nine_counts.sum(axis=1)
            if np.any(static_count <= 0):
                raise ValueError(f"Nine-seed OOS vertex has no neighbors: {dataset} {model}")
            groups[(dataset, model)] = {
                "sums": nine_sums,
                "counts": nine_counts,
                "performance": perf.f1_macro.to_numpy(dtype=np.float64)[5:],
                "observed": nine_sums.sum(axis=1) / static_count,
                "oos_reference_rows": membership[5:].sum(axis=1),
                "oos_pair_row_values": static_count,
                "maximum_reconstruction_difference": float(difference),
            }
    return groups, performance


def analyse(groups: dict, repetitions: int, random_seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rng = np.random.default_rng(random_seed)
    draws = rng.integers(0, 9, size=(repetitions, 9), dtype=np.uint8)
    seed_counts = (draws[:, :, None] == np.arange(9, dtype=np.uint8)).sum(axis=1).astype(np.float64)
    expanded = (draws[:, :, None] * 5 + np.arange(5, dtype=np.uint8)).reshape(repetitions, 45)
    boot_x = {}
    boot_y = {}
    for key, source in groups.items():
        values = weighted_vertex_stability(source["sums"], source["counts"], seed_counts)
        selected = np.take_along_axis(values, expanded, axis=1)
        if not np.isfinite(selected).all():
            raise ValueError(f"Undefined selected OOS vertex under seed resampling: {key}")
        boot_y[key] = selected
        boot_x[key] = source["performance"][expanded]

    result_rows = []
    loo_rows = []
    estimates = {}
    for scope_name, datasets, include_lr in SCOPES:
        keys = [(dataset, model) for dataset in datasets for model in MODELS
                if include_lr or model != "LR"]
        observed_x = np.concatenate([groups[key]["performance"] for key in keys])[None, :]
        observed_y = np.concatenate([groups[key]["observed"] for key in keys])[None, :]
        for centered in (False, True):
            for method in ("pearson", "spearman"):
                name = ("within_algorithm_centered" if centered else "marginal") + "_" + method
                observed = correlation_rows(observed_x.copy(), observed_y.copy(), centered,
                                            method, len(keys))[0]
                samples = np.empty(repetitions, dtype=np.float64)
                for start in range(0, repetitions, 250):
                    stop = min(start + 250, repetitions)
                    left = np.concatenate([boot_x[key][start:stop] for key in keys], axis=1)
                    right = np.concatenate([boot_y[key][start:stop] for key in keys], axis=1)
                    samples[start:stop] = correlation_rows(left, right, centered, method, len(keys))
                if not np.isfinite(samples).all():
                    raise ValueError(f"Undefined bootstrap correlation: {scope_name} {name}")
                lower, upper = np.quantile(samples, (0.025, 0.975))
                result_rows.append({
                    "scope_name": scope_name, "estimand": name, "model_groups": len(keys),
                    "vertices_per_group": 45, "seed_clusters": 9,
                    "bootstrap_repetitions": repetitions, "observed_correlation": float(observed),
                    "ci_lower": float(lower), "ci_upper": float(upper),
                    "ci_excludes_zero": bool(lower > 0 or upper < 0),
                    "interpretation": "exploratory_seed_cluster_interval_conditional_on_100_reference_rows",
                })
                estimates[f"{scope_name}__{name}"] = samples

                for omitted in range(9):
                    weights = np.ones((1, 9), dtype=np.float64)
                    weights[0, omitted] = 0
                    keep = np.flatnonzero(np.repeat(weights[0] > 0, 5))
                    loo_x = np.concatenate([groups[key]["performance"][keep] for key in keys])[None, :]
                    loo_y = np.concatenate([
                        weighted_vertex_stability(groups[key]["sums"], groups[key]["counts"], weights)[0, keep]
                        for key in keys
                    ])[None, :]
                    value = correlation_rows(loo_x, loo_y, centered, method, len(keys))[0]
                    loo_rows.append({"scope_name": scope_name, "estimand": name,
                                     "omitted_seed": omitted + 1, "correlation": float(value)})
    return pd.DataFrame(result_rows), pd.DataFrame(loo_rows), {
        "draws": draws, "seed_counts": seed_counts.astype(np.uint8), "estimates": estimates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True,
                        help="Private research workspace containing saved pairwise and split checkpoints")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261005)
    args = parser.parse_args()
    if args.repetitions < 100:
        parser.error("At least 100 bootstrap draws are required")
    source = args.source_root.resolve()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    groups, _ = group_inputs(source, hashes)
    results, leave_one_out, draws = analyse(groups, args.repetitions, args.seed)
    vertices = pd.DataFrame([
        {
            "dataset": dataset, "model": model, "seed": seed, "fold": fold,
            "f1_macro": float(group["performance"][(seed - 1) * 5 + fold]),
            "oos_stability": float(group["observed"][(seed - 1) * 5 + fold]),
            "oos_reference_rows": int(group["oos_reference_rows"][(seed - 1) * 5 + fold]),
            "oos_pair_row_values": int(group["oos_pair_row_values"][(seed - 1) * 5 + fold]),
        }
        for (dataset, model), group in sorted(groups.items())
        for seed in range(1, 10) for fold in range(5)
    ])
    results_path = output / "rq3_oos_seed_bootstrap_ci.csv"
    loo_path = output / "rq3_oos_leave_one_seed_out.csv"
    vertices_path = output / "rq3_oos_nine_seed_vertices.csv"
    npz_path = output / "rq3_oos_bootstrap_estimates.npz"
    results.to_csv(results_path, index=False, float_format="%.17g")
    leave_one_out.to_csv(loo_path, index=False, float_format="%.17g")
    vertices.to_csv(vertices_path, index=False, float_format="%.17g")
    np.savez_compressed(npz_path, draws=draws["draws"], seed_counts=draws["seed_counts"],
                        **draws["estimates"])
    manifest = {
        "scope": "Exploratory both-held-out RQ3 seed-cluster bootstrap; nine non-anchor seeds",
        "limitations": ["Fixed 100 reference rows", "Only nine seed clusters",
                        "No simultaneous multiplicity adjustment", "No independent dataset validation"],
        "source_files_sha256": hashes,
        "output_files_sha256": {path.name: file_sha256(path)
                                for path in (results_path, loo_path, vertices_path, npz_path)},
        "maximum_reference_vertex_reconstruction_difference": max(
            group["maximum_reconstruction_difference"] for group in groups.values()),
        "bootstrap_repetitions": args.repetitions,
        "random_seed": args.seed,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(results.to_string(index=False))
    print(f"Saved {len(results)} intervals and {len(leave_one_out)} leave-one-seed checks to {output}")


if __name__ == "__main__":
    main()
