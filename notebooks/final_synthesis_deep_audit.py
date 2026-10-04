from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT_ROOT / "revision_runs" / "xai_full_v1"
SYNTHESIS_ROOT = RUN_ROOT / "final_synthesis_v1"
PROTOCOL_ROOT = SYNTHESIS_ROOT / "protocol"
RESULTS_ROOT = SYNTHESIS_ROOT / "results"
AUDIT_ROOT = SYNTHESIS_ROOT / "audit"

PROTOCOL_PATH = PROTOCOL_ROOT / "final_synthesis_protocol.json"
COMPONENT_REGISTRY_PATH = PROTOCOL_ROOT / "xai_score_component_registry.csv"
SHAP_INSTANCE_PATH = (
    RUN_ROOT
    / "rq1_perturbation_v1"
    / "shap_stability_analysis_v1"
    / "paired_analysis"
    / "paired_instance_metrics.csv"
)
LIME_INSTANCE_PATH = (
    RUN_ROOT
    / "rq1_perturbation_v1"
    / "lime_stability_analysis_v1"
    / "paired_analysis"
    / "paired_instance_metrics.csv"
)
TABLE_06_PATH = (
    RUN_ROOT
    / "rq1_perturbation_v1"
    / "shap_lime_method_comparison_v1"
    / "reporting_v1"
    / "table_06_rq1_perturbation_stability.csv"
)

RESULT_PATHS = {
    "table_12": RESULTS_ROOT / "table_12_statistical_tests.csv",
    "table_12_clusters": (
        RESULTS_ROOT / "supplementary_table_12_cluster_means.csv"
    ),
    "table_13": RESULTS_ROOT / "table_13_xai_score.csv",
    "table_13_components": (
        RESULTS_ROOT / "supplementary_table_13_xai_score_components.csv"
    ),
    "manifest": RESULTS_ROOT / "final_synthesis_results_manifest.json",
}
EXPECTED_RESULT_HASHES = {
    "table_12": "0b1cf558c44ac3282c8f482cbb56aceab88fdd548662403848068bfce1e4eff0",
    "table_12_clusters": "34f9955e3fefecec07443e76990edaf4ed969296564c8731c5a81c8b7bb012e6",
    "table_13": "30fe3bb19313f1f515b255904bbb5c4cd0c0dc40e689c82303eb29901d2f53ec",
    "table_13_components": "b650c6200660e32458e026a39c1bd727cad37924f9c37c3a630b83aa61635a55",
    "manifest": "01374ad9858bf6547531be190dd1c71ff3e6e4fb3d9da611faf11bdb6544aba5",
}
EXPECTED_SOURCE_HASHES = {
    "protocol": "46e172b835ac0db36370616250241f0ca79572f1a30230fdc4478d209d654c20",
    "component_registry": "4353a1865def9d5bae5cd3be3df09edf25abcdcfc05f6cfcc3838aca4d97015e",
    "shap_instance": "a04a28026a81e24b37b13da6c7994fe29bb3c5e6a8870aaf5ff42ed46742e4b8",
    "lime_instance": "df1adc3b1fee2cf05161887f37f9bdbac4ee51ab56696b1c8969b370b880ab7a",
    "table_06": "9ca566e5c3b25fc2054dc0140d3443072341613ac9ecaa151116493485faf47d",
}
SOURCE_PATHS = {
    "protocol": PROTOCOL_PATH,
    "component_registry": COMPONENT_REGISTRY_PATH,
    "shap_instance": SHAP_INSTANCE_PATH,
    "lime_instance": LIME_INSTANCE_PATH,
    "table_06": TABLE_06_PATH,
}

AUDIT_CSV_PATH = AUDIT_ROOT / "final_synthesis_deep_audit.csv"
AUDIT_SUMMARY_PATH = AUDIT_ROOT / "final_synthesis_deep_audit_summary.json"

PRIMARY_NOISE = 0.05
PRIMARY_FEATURE_SPACE = "model_local_features"
REFERENCE_CLUSTERS = 500
PERTURBATION_REPEATS = 10
HYPOTHESES = 18
ALPHA = 0.05
TOLERANCE = 1.0e-12
WEIGHTS = {
    "perturbation_stability": 0.30,
    "model_variation_stability": 0.25,
    "fidelity": 0.30,
    "runtime_efficiency": 0.15,
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(payload: dict) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_or_verify(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == payload, f"Existing artifact differs: {path}"
        return "loaded"
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return "saved"


def frame_difference(actual: pd.DataFrame, expected: pd.DataFrame) -> float:
    assert list(actual.columns) == list(expected.columns)
    assert len(actual) == len(expected)
    maximum = 0.0
    for column in actual.columns:
        first_series = actual[column]
        second_series = expected[column]
        if pd.api.types.is_numeric_dtype(first_series) and pd.api.types.is_numeric_dtype(
            second_series
        ):
            first = first_series.to_numpy(dtype=np.float64)
            second = second_series.to_numpy(dtype=np.float64)
            assert np.array_equal(np.isnan(first), np.isnan(second)), column
            finite = np.isfinite(first) & np.isfinite(second)
            if finite.any():
                maximum = max(
                    maximum,
                    float(np.max(np.abs(first[finite] - second[finite]))),
                )
        else:
            first = first_series.fillna("<NA>").astype(str).to_numpy()
            second = second_series.fillna("<NA>").astype(str).to_numpy()
            assert np.array_equal(first, second), column
    return maximum


def minmax(values: pd.Series) -> pd.Series:
    numeric = values.to_numpy(dtype=np.float64)
    low = float(np.min(numeric))
    high = float(np.max(numeric))
    if np.isclose(low, high):
        return pd.Series(np.ones(len(values)), index=values.index)
    return pd.Series((numeric - low) / (high - low), index=values.index)


start = time.perf_counter()
required_paths = [*SOURCE_PATHS.values(), *RESULT_PATHS.values()]
missing_paths = [str(path) for path in required_paths if not path.exists()]
print("Eksik final sentez/audit kaynagi:", missing_paths)
assert not missing_paths

source_hash_mismatches = {
    name: {"expected": EXPECTED_SOURCE_HASHES[name], "actual": file_sha256(path)}
    for name, path in SOURCE_PATHS.items()
    if file_sha256(path) != EXPECTED_SOURCE_HASHES[name]
}
result_hash_mismatches = {
    name: {"expected": EXPECTED_RESULT_HASHES[name], "actual": file_sha256(path)}
    for name, path in RESULT_PATHS.items()
    if file_sha256(path) != EXPECTED_RESULT_HASHES[name]
}
print("Kaynak hash uyusmazligi:", source_hash_mismatches)
print("Sonuc hash uyusmazligi:", result_hash_mismatches)
assert not source_hash_mismatches
assert not result_hash_mismatches

manifest = load_json(RESULT_PATHS["manifest"])
manifest_core = dict(manifest)
manifest_semantic_hash = manifest_core.pop("results_manifest_sha256")
assert canonical_json_sha256(manifest_core) == manifest_semantic_hash
assert manifest["status"] == "complete"
assert manifest["table_12"]["direction_counts"] == {
    "SHAP_higher": 17,
    "LIME_higher": 1,
}

# -----------------------------------------------------------------------------
# Independently reconstruct Table 12 and its 9,000 cluster rows.
# -----------------------------------------------------------------------------
use_columns = [
    "dataset",
    "model",
    "noise_level",
    "repeat",
    "reference_position",
    "absolute_index",
    "class_index",
    "feature_space",
    "instance_spearman",
]
shap_raw = pd.read_csv(SHAP_INSTANCE_PATH, usecols=use_columns)
lime_raw = pd.read_csv(LIME_INSTANCE_PATH, usecols=use_columns)
shap_raw = shap_raw.loc[
    np.isclose(shap_raw["noise_level"], PRIMARY_NOISE)
    & shap_raw["feature_space"].eq(PRIMARY_FEATURE_SPACE)
].copy()
lime_raw = lime_raw.loc[
    np.isclose(lime_raw["noise_level"], PRIMARY_NOISE)
    & lime_raw["feature_space"].eq(PRIMARY_FEATURE_SPACE)
].copy()
assert len(shap_raw) == 90_000
assert len(lime_raw) == 90_000
assert int(lime_raw["instance_spearman"].isna().sum()) == 651

row_keys = [
    "dataset",
    "model",
    "repeat",
    "reference_position",
    "absolute_index",
    "class_index",
]
shap_raw = shap_raw.sort_values(row_keys, ignore_index=True)
lime_raw = lime_raw.sort_values(row_keys, ignore_index=True)
assert shap_raw[row_keys].equals(lime_raw[row_keys])

cluster_keys = [
    "dataset",
    "model",
    "reference_position",
    "absolute_index",
    "class_index",
]


def aggregate_clusters(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    sizes = frame.groupby(cluster_keys, sort=True).size()
    assert len(sizes) == 9_000
    assert set(sizes) == {PERTURBATION_REPEATS}
    result = (
        frame.groupby(cluster_keys, sort=True)["instance_spearman"]
        .agg(["mean", "count"])
        .reset_index()
    )
    return result.rename(
        columns={
            "mean": f"{prefix}_cluster_mean",
            "count": f"{prefix}_finite_repeats",
        }
    )


clusters = aggregate_clusters(shap_raw, "shap").merge(
    aggregate_clusters(lime_raw, "lime"),
    on=cluster_keys,
    how="inner",
    validate="one_to_one",
)
clusters["shap_minus_lime"] = (
    clusters["shap_cluster_mean"] - clusters["lime_cluster_mean"]
)
table_06 = pd.read_csv(TABLE_06_PATH)
families = table_06[["dataset", "model", "family"]].drop_duplicates()
clusters = clusters.merge(
    families,
    on=["dataset", "model"],
    how="left",
    validate="many_to_one",
)
clusters = clusters[
    [
        "dataset",
        "model",
        "family",
        "reference_position",
        "absolute_index",
        "class_index",
        "shap_finite_repeats",
        "lime_finite_repeats",
        "shap_cluster_mean",
        "lime_cluster_mean",
        "shap_minus_lime",
    ]
].sort_values(["dataset", "model", "reference_position"], ignore_index=True)
assert len(clusters) == 9_000
assert clusters["lime_cluster_mean"].notna().all()

test_records = []
for (dataset, model, family), frame in clusters.groupby(
    ["dataset", "model", "family"], sort=True
):
    differences = frame["shap_minus_lime"].to_numpy(dtype=np.float64)
    nonzero = differences[~np.isclose(differences, 0.0, rtol=0.0, atol=0.0)]
    result = stats.wilcoxon(
        differences,
        zero_method="wilcox",
        correction=False,
        alternative="two-sided",
        method="approx",
    )
    ranks = stats.rankdata(np.abs(nonzero), method="average")
    positive_rank_sum = float(np.sum(ranks[nonzero > 0.0]))
    negative_rank_sum = float(np.sum(ranks[nonzero < 0.0]))
    standard_deviation = float(np.std(differences, ddof=1))
    test_records.append(
        {
            "dataset": dataset,
            "model": model,
            "family": family,
            "noise_level": PRIMARY_NOISE,
            "feature_space": PRIMARY_FEATURE_SPACE,
            "metric": "instance_spearman",
            "reference_clusters": REFERENCE_CLUSTERS,
            "perturbation_repeats": PERTURBATION_REPEATS,
            "paired_finite_clusters": int(len(differences)),
            "zero_differences": int(len(differences) - len(nonzero)),
            "shap_mean": float(frame["shap_cluster_mean"].mean()),
            "lime_mean": float(frame["lime_cluster_mean"].mean()),
            "mean_difference": float(np.mean(differences)),
            "median_difference": float(np.median(differences)),
            "cohens_dz": float(np.mean(differences) / standard_deviation),
            "wilcoxon_statistic": float(result.statistic),
            "wilcoxon_z": float(result.zstatistic),
            "p_value": float(result.pvalue),
            "positive_rank_sum": positive_rank_sum,
            "negative_rank_sum": negative_rank_sum,
            "rank_biserial_r": float(
                (positive_rank_sum - negative_rank_sum)
                / (positive_rank_sum + negative_rank_sum)
            ),
        }
    )

table_12 = pd.DataFrame(test_records)
table_12["p_bonferroni"] = np.minimum(
    table_12["p_value"].to_numpy(dtype=np.float64) * HYPOTHESES,
    1.0,
)
table_12["reject_bonferroni_0p05"] = table_12["p_bonferroni"] < ALPHA
table_12["direction"] = np.where(
    ~table_12["reject_bonferroni_0p05"],
    "not_significant",
    np.where(table_12["mean_difference"] > 0.0, "SHAP_higher", "LIME_higher"),
)
table_12 = table_12.sort_values(["dataset", "model"], ignore_index=True)

# -----------------------------------------------------------------------------
# Independently reconstruct Table 13 and all weighted components.
# -----------------------------------------------------------------------------
components = pd.read_csv(COMPONENT_REGISTRY_PATH)
components["perturbation_stability_normalized"] = minmax(
    components["perturbation_stability"]
)
components["model_variation_stability_normalized"] = minmax(
    components["model_variation_stability"]
)
components["fidelity_normalized"] = minmax(components["fidelity"])
components["runtime_normalized"] = minmax(
    components["runtime_seconds_per_explanation"]
)
components["runtime_efficiency"] = 1.0 - components["runtime_normalized"]
components["perturbation_contribution"] = (
    WEIGHTS["perturbation_stability"]
    * components["perturbation_stability_normalized"]
)
components["model_variation_contribution"] = (
    WEIGHTS["model_variation_stability"]
    * components["model_variation_stability_normalized"]
)
components["fidelity_contribution"] = (
    WEIGHTS["fidelity"] * components["fidelity_normalized"]
)
components["runtime_contribution"] = (
    WEIGHTS["runtime_efficiency"] * components["runtime_efficiency"]
)
components["xai_score"] = components[
    [
        "perturbation_contribution",
        "model_variation_contribution",
        "fidelity_contribution",
        "runtime_contribution",
    ]
].sum(axis=1)
components["global_rank"] = (
    components["xai_score"].rank(method="min", ascending=False).astype(int)
)
components["dataset_rank"] = (
    components.groupby("dataset")["xai_score"]
    .rank(method="min", ascending=False)
    .astype(int)
)
table_13 = components[
    [
        "dataset",
        "model",
        "family",
        "global_rank",
        "dataset_rank",
        "xai_score",
        "perturbation_stability",
        "model_variation_stability",
        "fidelity",
        "runtime_seconds_per_explanation",
        "perturbation_stability_normalized",
        "model_variation_stability_normalized",
        "fidelity_normalized",
        "runtime_efficiency",
    ]
].sort_values(["global_rank", "dataset", "model"], ignore_index=True)
components = components.sort_values(["dataset", "model"], ignore_index=True)

expected_frames = {
    "table_12": table_12,
    "table_12_clusters": clusters,
    "table_13": table_13,
    "table_13_components": components,
}
expected_rows = {
    "table_12": 18,
    "table_12_clusters": 9_000,
    "table_13": 18,
    "table_13_components": 18,
}
artifact_records = []
maximum_numeric_difference = 0.0
for name, expected in expected_frames.items():
    actual = pd.read_csv(RESULT_PATHS[name])
    difference = frame_difference(actual, expected)
    maximum_numeric_difference = max(maximum_numeric_difference, difference)
    assert difference <= TOLERANCE, name
    assert len(actual) == expected_rows[name]
    assert manifest["artifacts"][name]["rows"] == expected_rows[name]
    assert manifest["artifacts"][name]["sha256"] == file_sha256(
        RESULT_PATHS[name]
    )
    artifact_records.append(
        {
            "artifact": RESULT_PATHS[name].name,
            "artifact_type": "csv",
            "rows": len(actual),
            "sha256": file_sha256(RESULT_PATHS[name]),
            "maximum_numeric_difference": difference,
            "status": "passed",
        }
    )

artifact_records.append(
    {
        "artifact": RESULT_PATHS["manifest"].name,
        "artifact_type": "json",
        "rows": 1,
        "sha256": file_sha256(RESULT_PATHS["manifest"]),
        "maximum_numeric_difference": 0.0,
        "status": "passed",
    }
)
audit_frame = pd.DataFrame(artifact_records)
assert len(audit_frame) == 5
assert table_12["direction"].value_counts().to_dict() == {
    "SHAP_higher": 17,
    "LIME_higher": 1,
}
assert table_13.iloc[0]["dataset"] == "edgeiiot"
assert table_13.iloc[0]["model"] == "XGB"

audit_payload = audit_frame.to_csv(
    index=False,
    lineterminator="\n",
    float_format="%.17g",
).encode("utf-8")
audit_status = save_or_verify(AUDIT_CSV_PATH, audit_payload)

elapsed_seconds = time.perf_counter() - start
summary_core = {
    "analysis": "final_statistical_tests_and_xai_score_deep_audit",
    "schema_version": 1,
    "status": "passed",
    "audited_artifacts": 5,
    "passed_artifacts": 5,
    "failed_artifacts": 0,
    "raw_instance_rows_per_method": 90_000,
    "recomputed_cluster_rows": 9_000,
    "recomputed_statistical_tests": 18,
    "recomputed_xai_scores": 18,
    "undefined_lime_input_values": 651,
    "table_12_direction_counts": {"SHAP_higher": 17, "LIME_higher": 1},
    "top_xai_score_group": {"dataset": "edgeiiot", "model": "XGB"},
    "maximum_numeric_difference": maximum_numeric_difference,
    "numeric_tolerance": TOLERANCE,
    "results_manifest_sha256": file_sha256(RESULT_PATHS["manifest"]),
    "audit_csv": {
        "path": AUDIT_CSV_PATH.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix(),
        "sha256": file_sha256(AUDIT_CSV_PATH),
    },
}
summary_core["audit_summary_sha256"] = canonical_json_sha256(summary_core)
summary_payload = (
    json.dumps(summary_core, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
).encode("utf-8")
summary_status = save_or_verify(AUDIT_SUMMARY_PATH, summary_payload)
temporary_files = list(SYNTHESIS_ROOT.rglob("*.tmp"))

print("\nFINAL TABLE 12/13 DERIN BUTUNLUK DENETIMI")
print("Denetlenen artifact:", 5)
print("Gecen artifact:", 5)
print("Basarisiz artifact:", 0)
print("Denetlenen ham satir/yontem:", 90_000)
print("Yeniden hesaplanan cluster satiri:", 9_000)
print("Yeniden hesaplanan istatistiksel test:", 18)
print("Yeniden hesaplanan XAI-Score:", 18)
print("Tanimsiz LIME girdisi:", 651)
print("Table 12 yon dagilimi:", {"SHAP_higher": 17, "LIME_higher": 1})
print("XAI-Score lideri:", "edgeiiot XGB")
print("Maksimum sayisal fark:", maximum_numeric_difference)
print("Denetim suresi (saniye):", round(elapsed_seconds, 3))
print("Audit CSV durumu:", audit_status)
print("Audit ozet durumu:", summary_status)
print("Audit CSV SHA256:", file_sha256(AUDIT_CSV_PATH))
print("Audit ozet SHA256:", file_sha256(AUDIT_SUMMARY_PATH))
print("Gecici dosya:", len(temporary_files))
print("\n", audit_frame.to_string(index=False), sep="")
print(
    "\nTable 12 testleri ve Table 13 XAI-Score; ham RQ1 cluster "
    "degerleri ile kilitli bilesenlerden bagimsiz yeniden uretilerek "
    "basariyla dogrulandi."
)
