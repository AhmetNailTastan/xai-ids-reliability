import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from scripts.rq4_categorical_mask_sensitivity import (
    categorical_groups,
    group_valid_mask,
    macro_f1_draws,
)
from src.data_preprocessing import make_fold_safe_preprocessor


def test_groups_follow_fitted_one_hot_encoder():
    raw = pd.DataFrame({
        "continuous": [0.0, 1.0, 2.0, 3.0],
        "protocol": ["tcp", "udp", "tcp", "udp"],
        "flag": ["a", "a", "b", "b"],
    })
    transformer = make_fold_safe_preprocessor(["continuous"], ["protocol", "flag"])
    transformed = transformer.fit_transform(raw).astype(np.float32)
    names = transformer.get_feature_names_out()
    groups = categorical_groups(transformer, names)
    assert set(groups) == {"protocol", "flag"}
    assert set(groups["protocol"]) == {1, 2}
    assert set(groups["flag"]) == {3, 4}
    masked, detail = group_valid_mask(
        transformed, np.arange(5), transformed.mean(axis=0), groups)
    assert detail["selected_categorical_coordinates"] == 4
    assert detail["selected_categorical_groups"] == 2
    np.testing.assert_array_equal(masked[:, groups["protocol"]].sum(axis=1), 1)
    np.testing.assert_array_equal(masked[:, groups["flag"]].sum(axis=1), 1)


def test_group_replacement_changes_sibling_columns_once():
    values = np.array([[7, 1, 0, 3, 0, 1, 0],
                       [9, 0, 1, 4, 1, 0, 0]], dtype=np.float32)
    means = np.array([8, .8, .2, 3.5, .1, .7, .2], dtype=np.float32)
    groups = {"a": np.array([1, 2]), "b": np.array([4, 5, 6])}
    masked, detail = group_valid_mask(values, np.array([0, 1, 2, 4, 6]), means, groups)
    np.testing.assert_array_equal(masked[:, 1:3], [[1, 0], [1, 0]])
    np.testing.assert_array_equal(masked[:, 4:7], [[0, 1, 0], [0, 1, 0]])
    assert detail["selected_categorical_coordinates"] == 4
    assert detail["selected_categorical_groups"] == 2
    assert detail["replaced_columns"] == 6


def test_bootstrap_macro_f1_uses_fixed_class_set():
    true = np.array([0, 1, 2, 2])
    predicted = np.array([0, 2, 2, 1])
    draws = np.array([[0, 1, 2, 3], [0, 0, 1, 1], [3, 3, 3, 3]])
    actual = macro_f1_draws(true, predicted, draws, classes=3)
    expected = [f1_score(true[draw], predicted[draw], average="macro",
                         labels=np.arange(3), zero_division=0) for draw in draws]
    np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=0)
