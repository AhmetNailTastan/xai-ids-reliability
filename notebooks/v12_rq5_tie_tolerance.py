"""Exploratory RQ5 rank sensitivity to near-zero attribution noise."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
RQ5 = ROOT / "revision_runs" / "xai_full_v1" / "rq5_adversarial_v1"
OUTPUT = ROOT / "revision_runs" / "v12_rq5_tie_tolerance_v1"
MODELS = ("CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB")
RELATIVE_ZERO_THRESHOLD = 1e-6


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extended_spearman(first: np.ndarray, second: np.ndarray) -> float:
    if np.ptp(first) == 0 and np.ptp(second) == 0 and np.array_equal(first, second):
        return 1.0
    if np.ptp(first) == 0 or np.ptp(second) == 0:
        return float("nan")
    return float(spearmanr(first, second).correlation)


def scores(first: np.ndarray, second: np.ndarray, zero_near_zero: bool) -> np.ndarray:
    output = np.empty(len(first), dtype=np.float64)
    for index, (left, right) in enumerate(zip(first, second)):
        left = left.astype(np.float64)
        right = right.astype(np.float64)
        if zero_near_zero:
            left = np.where(np.abs(left) <= RELATIVE_ZERO_THRESHOLD * np.max(np.abs(left)),
                            0.0, left)
            right = np.where(np.abs(right) <= RELATIVE_ZERO_THRESHOLD * np.max(np.abs(right)),
                             0.0, right)
        output[index] = extended_spearman(left, right)
    return output


def main() -> None:
    draws_path = RQ5 / "protocol" / "rq5_reference_cluster_draws.npz"
    table_path = RQ5 / "reporting_v1" / "table_14_rq5_adversarial_xai.csv"
    with np.load(draws_path, allow_pickle=False) as saved:
        draws = saved["draw_indices"].astype(np.int64)
    assert draws.shape == (10000, 200)
    primary = pd.read_csv(table_path).set_index(["dataset", "model"])
    sources = {str(path.relative_to(ROOT)): sha256(path) for path in (draws_path, table_path)}
    result = []
    for dataset in ("cicids2017", "edgeiiot"):
        for model in MODELS:
            path = (RQ5 / "checkpoints_v1" / dataset / model / "epsilon_0p10" /
                    "rq5_adversarial_checkpoint.npz")
            sources[str(path.relative_to(ROOT))] = sha256(path)
            with np.load(path, allow_pickle=False) as saved:
                assert saved["completed"].all()
                shap_clean, shap_adv = saved["clean_shap_importance"], saved["adversarial_shap_importance"]
                lime_clean, lime_adv = saved["clean_lime_importance"], saved["adversarial_lime_importance"]
                raw_shap, raw_lime = saved["shap_spearman"], saved["lime_spearman"]
                unchanged = np.all(saved["clean_values"] == saved["adversarial_values"], axis=1)
            assert np.allclose(scores(shap_clean, shap_adv, False), raw_shap,
                               rtol=0, atol=1e-12, equal_nan=True), (dataset, model, "SHAP")
            assert np.allclose(scores(lime_clean, lime_adv, False), raw_lime,
                               rtol=0, atol=1e-12, equal_nan=True), (dataset, model, "LIME")
            adjusted_shap = scores(shap_clean, shap_adv, True)
            adjusted_lime = scores(lime_clean, lime_adv, True)
            paired = np.isfinite(adjusted_shap) & np.isfinite(adjusted_lime)
            difference = adjusted_shap - adjusted_lime
            sampled_valid = paired[draws]
            sampled_count = sampled_valid.sum(axis=1)
            assert np.all(sampled_count > 0)
            estimates = np.where(sampled_valid, difference[draws], 0.0).sum(axis=1) / sampled_count
            low, high = np.quantile(estimates, [0.025, 0.975])
            observed = float(difference[paired].mean())
            direction = "SHAP" if low > 0 else "LIME" if high < 0 else "inconclusive"
            original = primary.loc[(dataset, model)]
            assert direction == original.favored_method, (dataset, model, direction)
            result.append({
                "dataset": dataset, "model": model,
                "primary_shap_minus_lime": float(original.shap_minus_lime),
                "relative_zero_threshold": RELATIVE_ZERO_THRESHOLD,
                "tolerant_shap_minus_lime": observed,
                "tolerant_ci_lower": float(low), "tolerant_ci_upper": float(high),
                "primary_direction": original.favored_method,
                "tolerant_direction": direction,
                "finite_pairs": int(paired.sum()),
                "unchanged_rows": int(unchanged.sum()),
                "unchanged_tolerant_shap_equal_one": int(np.sum(unchanged & (adjusted_shap == 1.0))),
            })
            print(dataset, model, round(observed, 6), direction, flush=True)
    frame = pd.DataFrame(result)
    assert len(frame) == 18
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / "rq5_relative_zero_tolerance_epsilon_0p10.csv"
    frame.to_csv(target, index=False, float_format="%.17g")
    manifest = {
        "sources": sources, "result_sha256": sha256(target),
        "relative_zero_threshold": RELATIVE_ZERO_THRESHOLD,
        "procedure": "Values <= 1e-6 of each attribution vector's absolute maximum set to zero before extended Spearman; original paired 10000 draws reused",
        "direction_changes": int((frame.primary_direction != frame.tolerant_direction).sum()),
        "analysis_status": "exploratory_post_hoc_sensitivity",
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("SAVED", target, "direction_changes", manifest["direction_changes"])


if __name__ == "__main__":
    main()
