"""Summarize the completed RQ4 checkpoint sensitivity without pooling seeds."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import v9_rq4_heldout as base
import z1_rq4_multicheckpoint as run
import z1_rq4_multicheckpoint_analysis as analysis


ROOT = run.OUTPUT
CHECKPOINTS = ROOT / "checkpoint_k5_ci.csv"
CHECKPOINT_MANIFEST = ROOT / "analysis_manifest.json"
CALIBRATION = ROOT / "seed0_100row_calibration" / "seed0_100row_calibration.csv"
CALIBRATION_MANIFEST = ROOT / "seed0_100row_calibration" / "calibration_manifest.json"
REFERENCE = analysis.REFERENCE
OUTPUT = ROOT / "synthesis"


def checked_csv(path, expected_hash, rows):
    assert base.sha256(path) == expected_hash, path
    frame = pd.read_csv(path)
    assert len(frame) == rows, path
    assert not frame[["dataset", "model"]].isna().any().any()
    return frame


def main() -> None:
    checkpoint_meta = json.loads(CHECKPOINT_MANIFEST.read_text(encoding="utf-8"))
    calibration_meta = json.loads(CALIBRATION_MANIFEST.read_text(encoding="utf-8"))
    assert checkpoint_meta["status"] == "complete"
    assert checkpoint_meta["ranking_target"] == "all_class"
    assert checkpoint_meta["completed_checkpoints"] == 72
    assert checkpoint_meta["missing_checkpoints"] == []
    assert checkpoint_meta["attribution_target_erratum_sha256"] == base.sha256(
        ROOT / "attribution_target_erratum.json")
    assert checkpoint_meta["background_addendum_sha256"] == base.sha256(
        ROOT / "background_addendum.json")
    checkpoints = checked_csv(CHECKPOINTS, checkpoint_meta["checkpoint_csv_sha256"], 72)
    assert checkpoints["ranking_target"].eq("all_class").all()
    assert checkpoints.groupby(["dataset", "model"]).seed.nunique().eq(4).all()
    assert set(checkpoints.seed) == set(run.SEEDS)
    assert checkpoints.groupby(["dataset", "model"]).size().eq(4).all()
    assert np.allclose(checkpoints.shap_minus_lime,
                       checkpoints.shap_top_delta_f1_macro -
                       checkpoints.lime_top_delta_f1_macro, atol=1e-12, rtol=0)
    assert checkpoints.bootstrap_repetitions.eq(10_000).all()
    assert calibration_meta["status"] == "complete_postpilot_exploratory"
    calibration = checked_csv(CALIBRATION, calibration_meta["result_sha256"], 18)
    reference = pd.read_csv(REFERENCE)
    assert len(reference) == 18
    assert base.sha256(REFERENCE) == checkpoint_meta["reference_csv_sha256"]

    keys = ["dataset", "model"]
    assert not reference.duplicated(keys).any()
    assert not calibration.duplicated(keys).any()
    expected_groups = {(dataset, model) for dataset in ("cicids2017", "edgeiiot")
                       for model in base.MODELS}
    for frame in (checkpoints, calibration, reference):
        assert set(map(tuple, frame[keys].to_numpy())) == expected_groups

    joined = reference[keys + ["shap_minus_lime_observed", "favored_method"]].merge(
        calibration[keys + ["calibration_100_difference", "sample_size_shift",
                            "shap_top5_overlap", "lime_top5_overlap"]],
        on=keys, validate="one_to_one")
    assert np.allclose(joined.shap_minus_lime_observed + joined.sample_size_shift,
                       joined.calibration_100_difference, atol=1e-12, rtol=0)
    joined = joined.rename(columns={
        "shap_minus_lime_observed": "seed0_500_difference",
        "favored_method": "seed0_500_direction",
        "calibration_100_difference": "seed0_100_difference_exploratory",
    })
    for seed in run.SEEDS:
        one = checkpoints.loc[checkpoints.seed.eq(seed), keys + ["shap_minus_lime",
                                                           "favored_method", "ci_lower", "ci_upper"]]
        assert len(one) == 18
        one = one.rename(columns={
            "shap_minus_lime": f"seed{seed}_difference",
            "favored_method": f"seed{seed}_direction",
            "ci_lower": f"seed{seed}_ci_lower",
            "ci_upper": f"seed{seed}_ci_upper",
        })
        joined = joined.merge(one, on=keys, validate="one_to_one")
    direction_columns = [f"seed{seed}_direction" for seed in run.SEEDS]
    difference_columns = [f"seed{seed}_difference" for seed in run.SEEDS]
    for label in ("SHAP", "LIME", "inconclusive"):
        joined[f"{label.lower()}_count_4"] = joined[direction_columns].eq(label).sum(axis=1)
    joined["minimum_difference_4"] = joined[difference_columns].min(axis=1)
    joined["maximum_difference_4"] = joined[difference_columns].max(axis=1)
    joined["direction_pattern"] = np.select(
        [joined.shap_count_4.eq(4), joined.lime_count_4.eq(4),
         joined.inconclusive_count_4.eq(4)],
        ["4/4 SHAP", "4/4 LIME", "4/4 inconclusive"], default="mixed")
    assert joined[["shap_count_4", "lime_count_4", "inconclusive_count_4"]].sum(axis=1).eq(4).all()
    assert len(joined) == 18
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / "rq4_multicheckpoint_sensitivity.csv"
    joined.to_csv(target, index=False, float_format="%.17g")
    manifest = {
        "status": "complete",
        "scope": "descriptive_four_additional_seed_fold0_checkpoints_per_model_dataset",
        "ranking_target": "all_class_mean_absolute",
        "new_ranking_rows_per_checkpoint": 100,
        "original_ranking_rows": 500,
        "new_heldout_evaluation": True,
        "seed0_100_calibration": "post-pilot exploratory; same held-out rows as original",
        "between_checkpoint_inference": "none; direction counts are descriptive",
        "group_count": 18,
        "checkpoint_count": 72,
        "direction_patterns": {str(key): int(value)
                               for key, value in joined.direction_pattern.value_counts().items()},
        "source_sha256": {
            "checkpoint_csv": base.sha256(CHECKPOINTS),
            "checkpoint_manifest": base.sha256(CHECKPOINT_MANIFEST),
            "calibration_csv": base.sha256(CALIBRATION),
            "calibration_manifest": base.sha256(CALIBRATION_MANIFEST),
            "original_heldout_csv": base.sha256(REFERENCE),
            "background_addendum": base.sha256(ROOT / "background_addendum.json"),
            "attribution_target_erratum": base.sha256(ROOT / "attribution_target_erratum.json"),
        },
        "result_sha256": base.sha256(target),
    }
    run.atomic_json(OUTPUT / "synthesis_manifest.json", manifest)
    print("RQ4 MULTI-CHECKPOINT SYNTHESIS", len(joined), "groups, 72 checkpoints")
    print(joined[keys + ["seed0_500_direction", "seed0_100_difference_exploratory",
                         "shap_count_4", "lime_count_4", "inconclusive_count_4",
                         "minimum_difference_4", "maximum_difference_4",
                         "direction_pattern"]].to_string(index=False))


if __name__ == "__main__":
    main()
