"""Read-only RQ2 out-of-sample and RQ5 perturbation-geometry checks."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
XAI = ROOT / "revision_runs" / "xai_full_v1"
SPLITS = ROOT / "revision_runs" / "classical_full_v1"
OUTPUT = ROOT / "revision_runs" / "v9_source_sensitivity_v1"
DATASETS = ("cicids2017", "edgeiiot")
MODELS = ("CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_membership(dataset: str, absolute_indices: np.ndarray, sources: dict) -> np.ndarray:
    membership = np.zeros((50, len(absolute_indices)), dtype=bool)
    for seed in range(10):
        for fold in range(5):
            path = SPLITS / dataset / f"seed_{seed:02d}" / f"fold_{fold:02d}" / "preprocessing.pkl"
            sources[str(path.relative_to(ROOT))] = sha256(path)
            with path.open("rb") as stream:
                bundle = pickle.load(stream)
            assert bundle["seed"] == seed and bundle["fold"] == fold
            assert bundle["dataset_key"] == dataset
            test_idx = np.asarray(bundle["test_idx"], dtype=np.int64)
            assert len(test_idx) == len(np.unique(test_idx))
            membership[seed * 5 + fold] = np.isin(absolute_indices, test_idx)
    assert np.all(membership.sum(axis=0) == 10)
    return membership


def rq2_oos(sources: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = []
    vertices = []
    for dataset in DATASETS:
        first = XAI / "rq2_pairwise" / "results" / dataset / "DT" / "pairwise_metrics.npz"
        with np.load(first, allow_pickle=False) as saved:
            absolute_indices = saved["absolute_indices"].copy()
        membership = split_membership(dataset, absolute_indices, sources)
        for model in MODELS:
            path = XAI / "rq2_pairwise" / "results" / dataset / model / "pairwise_metrics.npz"
            sources[str(path.relative_to(ROOT))] = sha256(path)
            with np.load(path, allow_pickle=False) as saved:
                assert np.array_equal(saved["absolute_indices"], absolute_indices)
                seeds = saved["model_seeds"]
                folds = saved["model_folds"]
                pairs = saved["pair_indices"]
                assert len(seeds) == 50 and pairs.shape == (1225, 2)
                expected_membership = membership[seeds * 5 + folds]
                assert np.array_equal(expected_membership, membership)
                both_oos = expected_membership[pairs[:, 0]] & expected_membership[pairs[:, 1]]
                assert np.all(both_oos.sum(axis=0) == 45)
                valid_pairs = int(both_oos.sum())
                for metric in ("union_instance_spearman", "union_jaccard_5",
                               "intersection_instance_spearman", "intersection_jaccard_5"):
                    values = saved[metric].astype(np.float64)
                    oos_values = values[both_oos]
                    all_values = values.ravel()
                    summary.append({
                        "dataset": dataset, "model": model, "metric": metric,
                        "reference_rows": len(absolute_indices), "oos_pairs_per_row": 45,
                        "oos_pair_row_values": valid_pairs,
                        "oos_finite_values": int(np.isfinite(oos_values).sum()),
                        "all_finite_values": int(np.isfinite(all_values).sum()),
                        "oos_mean": float(np.nanmean(oos_values)),
                        "all_pairs_mean": float(np.nanmean(all_values)),
                        "oos_minus_all": float(np.nanmean(oos_values) - np.nanmean(all_values)),
                    })
                    if metric != "union_instance_spearman":
                        continue
                    sums = np.zeros(50, dtype=np.float64)
                    counts = np.zeros(50, dtype=np.int64)
                    for row in range(len(absolute_indices)):
                        selected = both_oos[:, row] & np.isfinite(values[:, row])
                        endpoints = pairs[selected].ravel()
                        scores = np.repeat(values[selected, row], 2)
                        np.add.at(sums, endpoints, scores)
                        np.add.at(counts, endpoints, 1)
                    assert np.array_equal(counts > 0, expected_membership.any(axis=1))
                    for vertex in range(50):
                        if counts[vertex] == 0:
                            continue
                        vertices.append({
                            "dataset": dataset, "model": model,
                            "seed": int(seeds[vertex]), "fold": int(folds[vertex]),
                            "oos_reference_rows": int(expected_membership[vertex].sum()),
                            "oos_pair_row_values": int(counts[vertex]),
                            "oos_stability": float(sums[vertex] / counts[vertex]),
                        })
            print("RQ2 OOS:", dataset, model)
    return pd.DataFrame(summary), pd.DataFrame(vertices)


def rq3_oos_correlations(vertices: pd.DataFrame, sources: dict) -> pd.DataFrame:
    path = XAI / "rq3_f1_xai_correlation_v1" / "protocol" / "rq3_model_performance_registry.csv"
    sources[str(path.relative_to(ROOT))] = sha256(path)
    performance = pd.read_csv(path)
    data = vertices.merge(
        performance[["dataset", "model", "seed", "fold", "f1_macro"]],
        on=["dataset", "model", "seed", "fold"], validate="one_to_one",
    )
    assert len(data) == 828 and data["f1_macro"].notna().all()
    scopes = (
        ("edgeiiot_all_models", ("edgeiiot",), True),
        ("edgeiiot_without_lr", ("edgeiiot",), False),
        ("cicids2017_all_models", ("cicids2017",), True),
        ("cicids2017_without_lr", ("cicids2017",), False),
        ("combined_without_lr", DATASETS, False),
    )
    rows = []
    for scope, datasets, include_lr in scopes:
        selected = data.loc[data.dataset.isin(datasets)].copy()
        if not include_lr:
            selected = selected.loc[selected.model.ne("LR")].copy()
        groups = selected.groupby(["dataset", "model"])
        centered_f1 = selected.f1_macro - groups.f1_macro.transform("mean")
        centered_stability = selected.oos_stability - groups.oos_stability.transform("mean")
        assert selected.oos_reference_rows.min() > 0
        rows.append({
            "scope_name": scope,
            "model_vertices": len(selected),
            "minimum_oos_rows_per_vertex": int(selected.oos_reference_rows.min()),
            "maximum_oos_rows_per_vertex": int(selected.oos_reference_rows.max()),
            "marginal_pearson_r": float(pearsonr(selected.f1_macro, selected.oos_stability).statistic),
            "marginal_spearman_r": float(spearmanr(selected.f1_macro, selected.oos_stability).statistic),
            "within_algorithm_centered_pearson_r": float(pearsonr(centered_f1, centered_stability).statistic),
            "within_algorithm_centered_spearman_r": float(spearmanr(centered_f1, centered_stability).statistic),
        })
    return pd.DataFrame(rows)


def rq5_geometry(sources: dict) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            path = (XAI / "rq5_adversarial_v1" / "checkpoints_v1" / dataset
                    / model / "epsilon_0p10" / "rq5_adversarial_checkpoint.npz")
            sources[str(path.relative_to(ROOT))] = sha256(path)
            with np.load(path, allow_pickle=False) as saved:
                continuous = saved["continuous_indices"]
                categorical = saved["categorical_indices"]
                direction = saved["attack_direction"]
                clean = saved["clean_values"]
                adversarial = saved["adversarial_values"]
                assert saved["completed"].sum() == 200
                assert np.array_equal(clean[:, categorical], adversarial[:, categorical])
                changed = clean[:, continuous] != adversarial[:, continuous]
                directed = direction[:, continuous] != 0
                assert not np.any(changed & ~directed)
                if model not in ("DNN", "LSTM"):
                    gradient = saved["finite_difference_gradient"][:, continuous]
                    assert np.isfinite(gradient).all()
                    assert np.array_equal(direction[:, continuous], np.sign(gradient).astype(np.int8))
                    zero_gradient = float(np.mean(gradient == 0))
                else:
                    zero_gradient = float("nan")
                rows.append({
                    "dataset": dataset, "model": model,
                    "family": str(saved["family"].item()), "epsilon": 0.1,
                    "rows": 200, "continuous_features": len(continuous),
                    "zero_gradient_coordinate_fraction": zero_gradient,
                    "nonzero_direction_coordinate_fraction": float(np.mean(directed)),
                    "changed_coordinate_fraction": float(np.mean(changed)),
                    "all_zero_direction_rows": int((~directed.any(axis=1)).sum()),
                    "all_unchanged_rows": int((~changed.any(axis=1)).sum()),
                    "rounded_to_unchanged_coordinates": int(np.count_nonzero(directed & ~changed)),
                })
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources: dict[str, str] = {}
    rq2, vertices = rq2_oos(sources)
    correlations = rq3_oos_correlations(vertices, sources)
    geometry = rq5_geometry(sources)
    products = {
        "rq2_oos_pairwise_descriptive.csv": rq2,
        "rq3_oos_vertex_descriptive.csv": vertices,
        "rq3_oos_correlation_descriptive.csv": correlations,
        "rq5_perturbed_coordinates.csv": geometry,
    }
    for name, frame in products.items():
        path = OUTPUT / name
        frame.to_csv(path, index=False, float_format="%.17g")
        assert len(pd.read_csv(path)) == len(frame)
        print(name, len(frame), sha256(path))
    manifest = {
        "scope": "Descriptive source-based sensitivity only; not a replacement for original clustered inference",
        "sources": sources,
        "products": {name: sha256(OUTPUT / name) for name in products},
        "rq2_oos_pairs_per_row": 45,
        "rq3_vertex_count": len(vertices),
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("RQ2 OOS Spearman:")
    print(rq2.loc[rq2.metric.eq("union_instance_spearman"),
                  ["dataset", "model", "oos_mean", "all_pairs_mean", "oos_minus_all"]].to_string(index=False))
    print("RQ5 geometry:")
    print(geometry[["dataset", "model", "zero_gradient_coordinate_fraction",
                    "changed_coordinate_fraction", "all_unchanged_rows"]].to_string(index=False))
    print("RQ3 exploratory OOS correlation:")
    print(correlations.to_string(index=False))


if __name__ == "__main__":
    main()
