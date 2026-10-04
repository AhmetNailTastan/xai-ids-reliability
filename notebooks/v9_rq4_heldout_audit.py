"""Independently audit held-out predictions, contrasts, and sampled bootstrap draws."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from v9_rq4_heldout_bootstrap import DATASETS, MODELS, SOURCE, REPETITIONS, CHUNK, sha256


def main() -> None:
    manifest_path = SOURCE / "rq4_heldout_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    results_path = SOURCE / "rq4_heldout_k5_clustered_ci.csv"
    estimates_path = SOURCE / "rq4_heldout_k5_bootstrap_estimates.npz"
    assert sha256(results_path) == manifest["results_sha256"]
    assert sha256(estimates_path) == manifest["estimates_sha256"]
    results = pd.read_csv(results_path)
    assert len(results) == 18 and results[["dataset", "model"]].drop_duplicates().shape[0] == 18
    audits = []
    with np.load(estimates_path, allow_pickle=False) as all_estimates:
        for dataset in DATASETS:
            for model in MODELS:
                row = results.loc[results.dataset.eq(dataset) & results.model.eq(model)].iloc[0]
                folder = SOURCE / dataset / model
                metadata_path = folder / "metrics.json"
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                assert sha256(metadata_path) == manifest["checkpoint_metadata_sha256"][f"{dataset}_{model}"]
                path = folder / "predictions.npz"
                assert sha256(path) == row.predictions_sha256 == metadata["predictions_sha256"]
                with np.load(path, allow_pickle=False) as saved:
                    y = saved["labels"]
                    clean = saved["clean"]
                    shap = saved["shap_top_order"]
                    lime = saved["lime_top_order"]
                    groups = saved["feature_group_hashes"]
                    indices = saved["test_indices"]
                    assert len(y) == len(np.unique(indices)) == row.heldout_rows
                    assert len(np.unique(groups)) == row.heldout_feature_groups
                    labels = np.arange(int(y.max()) + 1)
                    clean_f1 = f1_score(y, clean, average="macro", labels=labels)
                    shap_f1 = f1_score(y, shap, average="macro", labels=labels)
                    lime_f1 = f1_score(y, lime, average="macro", labels=labels)
                    assert abs(clean_f1 - row.clean_f1_macro) < 1e-12
                    assert abs(clean_f1 - shap_f1 - row.shap_top_delta_f1_macro) < 1e-12
                    assert abs(clean_f1 - lime_f1 - row.lime_top_delta_f1_macro) < 1e-12
                    assert abs(lime_f1 - shap_f1 - row.shap_minus_lime_observed) < 1e-12
                    original = (SOURCE.parents[0] / "xai_full_v1" / "rq4_fidelity_v1" /
                                "checkpoints_v1" / dataset / "seed_00" / "fold_00" /
                                model / "fidelity_checkpoint.npz")
                    with np.load(original, allow_pickle=False) as ranking:
                        assert np.intersect1d(indices, ranking["reference_indices"]).size == 0
                    estimates = all_estimates[f"{dataset}_{model}"]
                    assert len(estimates) == REPETITIONS
                    assert np.isfinite(estimates).all()
                    assert np.allclose(np.quantile(estimates, [0.025, 0.975]),
                                       [row.ci_lower, row.ci_upper], rtol=0, atol=1e-14)
                    unique, inverse = np.unique(groups, return_inverse=True)
                    rng = np.random.default_rng(20260927 + DATASETS.index(dataset))
                    checkpoints = (0, 2000, 9999)
                    matched = 0
                    for start in range(0, REPETITIONS, CHUNK):
                        size = min(CHUNK, REPETITIONS - start)
                        draws = rng.integers(0, len(unique), size=(size, len(unique)),
                                             dtype=np.uint16)
                        for repetition in checkpoints:
                            if not start <= repetition < start + size:
                                continue
                            weights = np.bincount(draws[repetition - start], minlength=len(unique))
                            selected = np.repeat(np.arange(len(y)), weights[inverse])
                            delta = f1_score(y[selected], lime[selected], average="macro",
                                             labels=labels) - f1_score(y[selected], shap[selected],
                                                                       average="macro", labels=labels)
                            assert abs(delta - estimates[repetition]) < 1e-12
                            matched += 1
                    assert matched == len(checkpoints)
                audits.append({"dataset": dataset, "model": model, "status": "passed",
                               "heldout_rows": int(row.heldout_rows),
                               "checked_draws": matched, "direction": row.favored_method})
                print("Audited:", dataset, model, flush=True)
    audit = pd.DataFrame(audits)
    assert len(audit) == 18
    audit_path = SOURCE / "rq4_heldout_deep_audit.csv"
    audit.to_csv(audit_path, index=False)
    print("Passed:", len(audit), "bootstrap draws checked:", int(audit.checked_draws.sum()))
    print("Audit SHA256:", sha256(audit_path))


if __name__ == "__main__":
    main()
