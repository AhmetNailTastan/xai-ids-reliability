"""RQ5 epsilon=0.10 sensitivity restricted to actually perturbed rows."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RQ5 = ROOT / "revision_runs" / "xai_full_v1" / "rq5_adversarial_v1"
OUTPUT = ROOT / "revision_runs" / "v10_rq5_changed_rows_v1"
MODELS = ("CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    draws_path = RQ5 / "protocol" / "rq5_reference_cluster_draws.npz"
    table_path = RQ5 / "reporting_v1" / "table_14_rq5_adversarial_xai.csv"
    with np.load(draws_path, allow_pickle=False) as saved:
        draws = saved["draw_indices"].astype(np.int64)
    assert draws.shape == (10000, 200)
    table = pd.read_csv(table_path).set_index(["dataset", "model"])
    assert len(table) == 18
    rows = []
    sources = {str(draws_path.relative_to(ROOT)): sha256(draws_path),
               str(table_path.relative_to(ROOT)): sha256(table_path)}
    for dataset in ("cicids2017", "edgeiiot"):
        for model in MODELS:
            path = (RQ5 / "checkpoints_v1" / dataset / model / "epsilon_0p10" /
                    "rq5_adversarial_checkpoint.npz")
            sources[str(path.relative_to(ROOT))] = sha256(path)
            with np.load(path, allow_pickle=False) as saved:
                assert saved["completed"].all()
                clean = saved["clean_values"]
                attacked = saved["adversarial_values"]
                changed = np.any(clean != attacked, axis=1)
                shap = saved["shap_spearman"].astype(np.float64)
                lime = saved["lime_spearman"].astype(np.float64)
            original = table.loc[(dataset, model)]
            assert abs(np.nanmean(shap) - original.shap_instance_spearman) < 1e-12
            assert abs(np.nanmean(lime) - original.lime_instance_spearman) < 1e-12
            assert int(np.isfinite(shap * lime).sum()) == original.paired_finite_input_rows
            paired = changed & np.isfinite(shap) & np.isfinite(lime)
            assert paired.any()
            difference = shap - lime
            sampled_valid = paired[draws]
            sampled_count = sampled_valid.sum(axis=1)
            assert np.all(sampled_count > 0)
            sampled_sum = np.where(sampled_valid, difference[draws], 0.0).sum(axis=1)
            estimates = sampled_sum / sampled_count
            low, high = np.quantile(estimates, [0.025, 0.975])
            observed = float(difference[paired].mean())
            rows.append({
                "dataset": dataset, "model": model, "epsilon": 0.1,
                "reference_rows": len(changed), "changed_rows": int(changed.sum()),
                "unchanged_rows": int((~changed).sum()),
                "paired_finite_changed_rows": int(paired.sum()),
                "all_row_shap_minus_lime": float(original.shap_minus_lime),
                "changed_row_shap_mean_paired": float(shap[paired].mean()),
                "changed_row_lime_mean_paired": float(lime[paired].mean()),
                "changed_row_shap_minus_lime": observed,
                "ci_lower": float(low), "ci_upper": float(high),
                "favored_method": "SHAP" if low > 0 else "LIME" if high < 0 else "inconclusive",
                "bootstrap_repetitions": len(draws),
            })
            print(dataset, model, int(changed.sum()), round(observed, 6), flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    product = OUTPUT / "rq5_changed_rows_epsilon_0p10.csv"
    pd.DataFrame(rows).to_csv(product, index=False, float_format="%.17g")
    manifest = {"sources": sources, "product_sha256": sha256(product),
                "estimand": "Paired SHAP minus LIME mean Spearman among changed rows with both values finite",
                "bootstrap": "Original 10000 draws over 200 reference positions, then condition on changed complete pairs"}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
