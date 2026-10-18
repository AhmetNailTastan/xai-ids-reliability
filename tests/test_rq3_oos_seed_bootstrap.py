import itertools

import numpy as np
from scipy.stats import pearsonr, rankdata

from scripts.rq3_oos_seed_bootstrap import (
    correlation_rows,
    pair_matrices,
    weighted_vertex_stability,
)


def test_pair_matrices_include_only_jointly_held_out_rows():
    pairs = np.asarray(list(itertools.combinations(range(50), 2)))
    values = np.full((1225, 2), np.nan, dtype=np.float32)
    membership = np.zeros((50, 2), dtype=bool)
    membership[0] = [True, True]
    membership[5] = [True, False]
    membership[10] = [False, True]
    values[np.where((pairs == (0, 5)).all(axis=1))[0][0], 0] = 0.25
    values[np.where((pairs == (0, 10)).all(axis=1))[0][0], 1] = 0.75
    sums, counts = pair_matrices(pairs, values, membership)
    assert counts[0, 5] == counts[5, 0] == 1
    assert counts[0, 10] == counts[10, 0] == 1
    assert counts[5, 10] == 0
    assert sums[0, 5] == 0.25
    assert sums[0, 10] == 0.75


def test_seed_multiplicity_rebuilds_vertex_from_dyads():
    sums = np.zeros((45, 45))
    counts = np.zeros((45, 45))
    sums[0, 5] = 1
    sums[0, 10] = 3
    counts[0, 5] = counts[0, 10] = 1
    weights = np.ones((2, 9))
    weights[1, 1] = 2
    rebuilt = weighted_vertex_stability(sums, counts, weights)
    np.testing.assert_allclose(rebuilt[:, 0], [2, 5 / 3], rtol=0, atol=1e-15)
    assert np.isnan(rebuilt[:, 1:]).all()


def test_centering_precedes_spearman_ranking():
    left = np.array([[1, 2, 3, 8, 9, 10]], dtype=float)
    right = np.array([[2, 3, 1, 9, 7, 8]], dtype=float)
    left_centered = left.reshape(1, 2, 3) - left.reshape(1, 2, 3).mean(axis=2, keepdims=True)
    right_centered = right.reshape(1, 2, 3) - right.reshape(1, 2, 3).mean(axis=2, keepdims=True)
    expected = pearsonr(rankdata(left_centered.ravel()), rankdata(right_centered.ravel())).statistic
    actual = correlation_rows(left, right, centered=True, method="spearman", group_count=2)[0]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
