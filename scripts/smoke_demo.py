"""Small synthetic API smoke test; not a reproduction of reported results."""

from __future__ import annotations

import json

import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.datasets import make_classification
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def run_demo() -> dict[str, float | int]:
    features, labels = make_classification(
        n_samples=120,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        random_state=7,
    )
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.25, stratify=labels, random_state=7
    )
    scaler = StandardScaler().fit(x_train)
    x_train = scaler.transform(x_train)
    x_test = scaler.transform(x_test)
    model = DecisionTreeClassifier(max_depth=4, random_state=7).fit(x_train, y_train)

    row = x_test[0]
    predicted_class = int(model.predict(row[None, :])[0])
    shap_values = np.asarray(shap.TreeExplainer(model)(row[None, :]).values)
    if shap_values.shape != (1, 6, 2):
        raise ValueError(f"Unexpected SHAP shape: {shap_values.shape}")
    shap_vector = shap_values[0, :, predicted_class]

    explainer = LimeTabularExplainer(
        x_train,
        feature_names=[f"feature_{index}" for index in range(6)],
        class_names=["class_0", "class_1"],
        mode="classification",
        discretize_continuous=False,
        random_state=7,
    )
    lime_result = explainer.explain_instance(
        row, model.predict_proba, labels=(predicted_class,),
        num_features=6, num_samples=300,
    )
    lime_vector = np.zeros(6, dtype=np.float64)
    for feature_index, weight in lime_result.local_exp[predicted_class]:
        lime_vector[feature_index] = weight

    correlation = float(spearmanr(shap_vector, lime_vector).statistic)
    clean_f1 = float(f1_score(y_test, model.predict(x_test), average="macro"))
    top_shap = np.argsort(np.abs(shap_vector))[-2:]
    masked = x_test.copy()
    masked[:, top_shap] = x_train[:, top_shap].mean(axis=0)
    masked_f1 = float(f1_score(y_test, model.predict(masked), average="macro"))

    if not np.isfinite(correlation) or not 0 <= clean_f1 <= 1 or not 0 <= masked_f1 <= 1:
        raise ValueError("Non-finite synthetic smoke-test metric")
    return {
        "rows": len(features),
        "features": features.shape[1],
        "clean_macro_f1": clean_f1,
        "masked_macro_f1": masked_f1,
        "example_shap_lime_spearman": correlation,
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
