"""Paired reference-cluster bootstrap for the RQ1 Table 6 cell."""

from __future__ import annotations

import hashlib

import numpy as np


def paired_clustered_ci(
    shap_scores: np.ndarray,
    lime_scores: np.ndarray,
    *,
    seed: int = 20260908,
    bootstrap_repetitions: int = 10000,
) -> dict[str, float | int | str]:
    shap_scores = np.asarray(shap_scores, dtype=np.float64)
    lime_scores = np.asarray(lime_scores, dtype=np.float64)
    if shap_scores.shape != lime_scores.shape or shap_scores.ndim != 2:
        raise ValueError("SHAP and LIME scores must be repeat-by-reference matrices")
    repeats, references = shap_scores.shape
    if not 1 <= references <= np.iinfo(np.int16).max or repeats < 1:
        raise ValueError("invalid reference or repeat count")
    if not np.isfinite(shap_scores).all() or np.isinf(lime_scores).any():
        raise ValueError("scores include invalid values")
    finite_lime_per_reference = np.isfinite(lime_scores).sum(axis=0)
    if not np.all(finite_lime_per_reference > 0):
        raise ValueError("at least one reference has no defined LIME score")

    shap_clusters = shap_scores.mean(axis=0)
    lime_clusters = np.nanmean(lime_scores, axis=0)
    draws = np.random.default_rng(seed).integers(
        0, references, size=(bootstrap_repetitions, references), dtype=np.int16
    )
    shap_estimates = shap_clusters[draws].mean(axis=1)
    lime_estimates = lime_clusters[draws].mean(axis=1)
    paired_estimates = (shap_clusters - lime_clusters)[draws].mean(axis=1)
    shap_lower, shap_upper = np.quantile(shap_estimates, [0.025, 0.975])
    lime_lower, lime_upper = np.quantile(lime_estimates, [0.025, 0.975])
    difference_lower, difference_upper = np.quantile(paired_estimates, [0.025, 0.975])
    return {
        "reference_clusters": references,
        "perturbation_repeats": repeats,
        "bootstrap_repetitions": bootstrap_repetitions,
        "bootstrap_draws_sha256": hashlib.sha256(np.ascontiguousarray(draws).tobytes()).hexdigest(),
        "shap_ci_lower": float(shap_lower),
        "shap_ci_upper": float(shap_upper),
        "lime_ci_lower": float(lime_lower),
        "lime_ci_upper": float(lime_upper),
        "difference_ci_lower": float(difference_lower),
        "difference_ci_upper": float(difference_upper),
        "difference_ci_excludes_zero": bool(difference_lower > 0 or difference_upper < 0),
        "lime_minimum_finite_repeats_per_cluster": int(finite_lime_per_reference.min()),
    }
