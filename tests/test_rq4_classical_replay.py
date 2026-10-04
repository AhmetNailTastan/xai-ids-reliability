import numpy as np
from sklearn.tree import DecisionTreeClassifier

from src.rq4_classical_replay import recompute_group, stable_feature_order


def test_stable_feature_order_breaks_ties_by_feature_index():
    importance = np.array([0.5, 0.8, 0.8, 0.1])
    assert stable_feature_order(importance, descending=True).tolist() == [1, 2, 0, 3]
    assert stable_feature_order(importance, descending=False).tolist() == [3, 0, 1, 2]


def test_recompute_group_produces_all_methods_and_repeats():
    values = np.array([
        [0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0],
        [0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 1],
    ], dtype=np.float32)
    labels = values[:, 0].astype(np.int64)
    model = DecisionTreeClassifier(random_state=0).fit(values, labels)
    metrics, arrays = recompute_group(
        dataset="fixture", model_name="DT", model=model, values=values,
        labels=labels, fill_values=np.array([0.5, 0.5, 0.5], dtype=np.float32),
        shap_importance=np.array([1.0, 0.2, 0.1]),
        lime_importance=np.array([0.1, 1.0, 0.2]),
        random_orders=np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int16),
        k_values=np.array([1, 2]), class_count=2,
    )
    assert len(metrics) == (4 + 2) * 2
    assert arrays["random_predictions"].shape == (2, 2, len(values))
    assert arrays["shap_top_order"].tolist() == [0, 1, 2]
    assert arrays["lime_top_order"].tolist() == [1, 2, 0]
    assert metrics.loc[metrics.method.eq("RANDOM"), "repeat"].unique().tolist() == [0, 1]
    assert np.isfinite(metrics["delta_f1_macro"]).all()
