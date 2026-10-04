"""Summarize source-verified held-out RQ4 deletion curves without new inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from v9_rq4_heldout import MODELS, ROOT, sha256


SOURCE = ROOT / "revision_runs" / "v10_rq4_heldout_curves_corrected_v1"
REFERENCE = ROOT / "revision_runs" / "v10_rq4_heldout_corrected_v1" / "rq4_heldout_k5_clustered_ci.csv"


def main() -> None:
    reference = pd.read_csv(REFERENCE).set_index(["dataset", "model"])
    rows = []
    files = {}
    for dataset in ("cicids2017", "edgeiiot"):
        for model in MODELS:
            path = SOURCE / dataset / model / "heldout_k1_20_metrics.csv"
            manifest_path = path.with_name("manifest.json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            assert sha256(path) == manifest["product_sha256"]
            files[str(path.relative_to(ROOT))] = sha256(path)
            frame = pd.read_csv(path)
            assert len(frame) == 680 and set(frame.k) == set(range(1, 21))
            assert (frame.heldout_rows == frame.heldout_rows.iloc[0]).all()
            top = frame.loc[frame.ranking.eq("top")].pivot(index="k", columns="method", values="delta_f1_macro")
            bottom = frame.loc[frame.ranking.eq("bottom")].pivot(index="k", columns="method", values="delta_f1_macro")
            random = frame.loc[frame.method.eq("RANDOM")].groupby("k").delta_f1_macro.agg(["mean", "count"])
            assert len(top) == len(bottom) == len(random) == 20
            assert (random["count"] == 30).all()
            assert np.isfinite(top.to_numpy()).all() and np.isfinite(bottom.to_numpy()).all()
            prior = reference.loc[(dataset, model)]
            assert abs((top.loc[5, "SHAP"] - top.loc[5, "LIME"])
                       - prior.shap_minus_lime_observed) < 1e-12
            difference = top.SHAP - top.LIME
            rows.append({
                "dataset": dataset, "model": model,
                "heldout_rows": int(frame.heldout_rows.iloc[0]),
                "shap_top_mean_drop_k1_20": float(top.SHAP.mean()),
                "lime_top_mean_drop_k1_20": float(top.LIME.mean()),
                "shap_minus_lime_mean_drop_k1_20": float(difference.mean()),
                "shap_larger_k_count": int((difference > 1e-12).sum()),
                "lime_larger_k_count": int((difference < -1e-12).sum()),
                "equal_k_count": int((np.abs(difference) <= 1e-12).sum()),
                "shap_bottom_mean_drop_k1_20": float(bottom.SHAP.mean()),
                "lime_bottom_mean_drop_k1_20": float(bottom.LIME.mean()),
                "random_mean_drop_k1_20": float(random["mean"].mean()),
                "k5_paired_direction": prior.favored_method,
            })
    summary = pd.DataFrame(rows).sort_values(["dataset", "model"]).reset_index(drop=True)
    assert len(summary) == 18
    output = SOURCE / "heldout_curve_summary.csv"
    summary.to_csv(output, index=False, float_format="%.17g")
    payload = {"source_sha256": files, "reference_k5_sha256": sha256(REFERENCE),
               "summary_sha256": sha256(output), "model_dataset_groups": 18,
               "curve_conditions": 12240,
               "inference": "Only pre-specified k=5 has paired bootstrap intervals; k1-20 summaries are descriptive"}
    (SOURCE / "summary_manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print("SUMMARY SHA256", payload["summary_sha256"])


if __name__ == "__main__":
    main()
