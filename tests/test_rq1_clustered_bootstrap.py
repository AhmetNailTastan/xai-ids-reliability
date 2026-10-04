import numpy as np
import pytest
import hashlib

from src.rq1_clustered_bootstrap import paired_clustered_ci


def test_paired_clustered_ci_uses_shared_reference_draws():
    shap = np.array([[0.9, 0.8, 0.7], [0.7, 0.6, 0.5]])
    lime = np.array([[0.7, 0.5, np.nan], [0.5, 0.3, 0.2]])
    result = paired_clustered_ci(shap, lime, seed=17, bootstrap_repetitions=500)
    assert result["reference_clusters"] == 3
    assert result["lime_minimum_finite_repeats_per_cluster"] == 1
    assert result["difference_ci_lower"] > 0
    assert result["difference_ci_excludes_zero"]
    assert result == paired_clustered_ci(shap, lime, seed=17, bootstrap_repetitions=500)

    draws = np.random.default_rng(17).integers(0, 3, size=(500, 3), dtype=np.int16)
    cluster_differences = shap.mean(axis=0) - np.nanmean(lime, axis=0)
    expected = np.quantile(cluster_differences[draws].mean(axis=1), [0.025, 0.975])
    assert result["bootstrap_draws_sha256"] == hashlib.sha256(draws.tobytes()).hexdigest()
    np.testing.assert_allclose(
        [result["difference_ci_lower"], result["difference_ci_upper"]],
        expected,
        rtol=0,
        atol=1e-15,
    )


def test_paired_clustered_ci_rejects_undefined_reference():
    shap = np.array([[0.9, 0.8], [0.7, 0.6]])
    lime = np.array([[np.nan, 0.5], [np.nan, 0.3]])
    with pytest.raises(ValueError, match="no defined LIME"):
        paired_clustered_ci(shap, lime, bootstrap_repetitions=20)
