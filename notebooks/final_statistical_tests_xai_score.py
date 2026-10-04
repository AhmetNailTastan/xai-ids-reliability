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

PROTOCOL_PATH = PROTOCOL_ROOT / "final_synthesis_protocol.json"
INPUT_REGISTRY_PATH = PROTOCOL_ROOT / "final_synthesis_input_registry.csv"
COMPONENT_REGISTRY_PATH = PROTOCOL_ROOT / "xai_score_component_registry.csv"
EXPECTED_PROTOCOL_FILE_SHA256 = (
    "46e172b835ac0db36370616250241f0ca79572f1a30230fdc4478d209d654c20"
)
EXPECTED_PROTOCOL_SHA256 = (
    "6f5d295df45745f46b52fb7ea42d1792823b1dcb7caa37c9d98da5d8bdf45534"
)
EXPECTED_INPUT_REGISTRY_SHA256 = (
    "21e66164ff2f4cfbb9595a1761eb7bfa2117e9d819080f88b3b3658dc239d03d"
)
EXPECTED_COMPONENT_REGISTRY_SHA256 = (
    "4353a1865def9d5bae5cd3be3df09edf25abcdcfc05f6cfcc3838aca4d97015e"
)

RQ1_ROOT = RUN_ROOT / "rq1_perturbation_v1"
SHAP_INSTANCE_PATH = (
    RQ1_ROOT
    / "shap_stability_analysis_v1"
    / "paired_analysis"
    / "paired_instance_metrics.csv"
)
LIME_INSTANCE_PATH = (
    RQ1_ROOT
    / "lime_stability_analysis_v1"
    / "paired_analysis"
    / "paired_instance_metrics.csv"
)
TABLE_06_PATH = (
    RQ1_ROOT
    / "shap_lime_method_comparison_v1"
    / "reporting_v1"
    / "table_06_rq1_perturbation_stability.csv"
)

TABLE_12_PATH = RESULTS_ROOT / "table_12_statistical_tests.csv"
TABLE_12_CLUSTERS_PATH = (
    RESULTS_ROOT / "supplementary_table_12_cluster_means.csv"
)
TABLE_13_PATH = RESULTS_ROOT / "table_13_xai_score.csv"
TABLE_13_COMPONENTS_PATH = (
    RESULTS_ROOT / "supplementary_table_13_xai_score_components.csv"
)
RESULTS_MANIFEST_PATH = RESULTS_ROOT / "final_synthesis_results_manifest.json"

EXPECTED_SHAP_INSTANCE_SHA256 = (
    "a04a28026a81e24b37b13da6c7994fe29bb3c5e6a8870aaf5ff42ed46742e4b8"
)
EXPECTED_LIME_INSTANCE_SHA256 = (
    "df1adc3b1fee2cf05161887f37f9bdbac4ee51ab56696b1c8969b370b880ab7a"
)
EXPECTED_TABLE_06_SHA256 = (
    "9ca566e5c3b25fc2054dc0140d3443072341613ac9ecaa151116493485faf47d"
)

DATASETS = ["cicids2017", "edgeiiot"]
MODELS = ["CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB"]
PRIMARY_NOISE = 0.05
PRIMARY_FEATURE_SPACE = "model_local_features"
REFERENCE_CLUSTERS = 500
PERTURBATION_REPEATS = 10
HYPOTHESES = 18
ALPHA = 0.05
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


def relative_path(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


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


def minmax(values: pd.Series) -> pd.Series:
    numeric = values.to_numpy(dtype=np.float64)
    low = float(np.min(numeric))
    high = float(np.max(numeric))
    if np.isclose(low, high):
        return pd.Series(np.ones(len(values)), index=values.index)
    return pd.Series((numeric - low) / (high - low), index=values.index)


start = time.perf_counter()
required_paths = [
    PROTOCOL_PATH,
    INPUT_REGISTRY_PATH,
    COMPONENT_REGISTRY_PATH,
    SHAP_INSTANCE_PATH,
    LIME_INSTANCE_PATH,
    TABLE_06_PATH,
]
missing_paths = [str(path) for path in required_paths if not path.exists()]
print("Eksik final analiz kaynagi:", missing_paths)
assert not missing_paths

source_hash_mismatches = {}
for name, path, expected in [
    ("protocol", PROTOCOL_PATH, EXPECTED_PROTOCOL_FILE_SHA256),
    ("input_registry", INPUT_REGISTRY_PATH, EXPECTED_INPUT_REGISTRY_SHA256),
    (
        "component_registry",
        COMPONENT_REGISTRY_PATH,
        EXPECTED_COMPONENT_REGISTRY_SHA256,
    ),
    ("shap_instance", SHAP_INSTANCE_PATH, EXPECTED_SHAP_INSTANCE_SHA256),
    ("lime_instance", LIME_INSTANCE_PATH, EXPECTED_LIME_INSTANCE_SHA256),
    ("table_06", TABLE_06_PATH, EXPECTED_TABLE_06_SHA256),
]:
    actual = file_sha256(path)
    if actual != expected:
        source_hash_mismatches[name] = {"expected": expected, "actual": actual}
print("Kaynak hash uyusmazligi:", source_hash_mismatches)
assert not source_hash_mismatches

protocol = load_json(PROTOCOL_PATH)
assert protocol["status"] == "locked"
assert protocol["protocol_sha256"] == EXPECTED_PROTOCOL_SHA256
protocol_core = dict(protocol)
protocol_hash = protocol_core.pop("protocol_sha256")
assert canonical_json_sha256(protocol_core) == protocol_hash
assert protocol["table_13"]["weights"] == WEIGHTS

# -----------------------------------------------------------------------------
# Table 12: paired cluster-level statistical tests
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
assert shap_raw["instance_spearman"].notna().all()
assert int(lime_raw["instance_spearman"].isna().sum()) == 651

cluster_keys = [
    "dataset",
    "model",
    "reference_position",
    "absolute_index",
    "class_index",
]


def cluster_means(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    sizes = frame.groupby(cluster_keys, sort=True).size()
    assert len(sizes) == 9_000
    assert set(sizes) == {PERTURBATION_REPEATS}
    grouped = frame.groupby(cluster_keys, sort=True)["instance_spearman"]
    result = grouped.agg(["mean", "count"]).reset_index()
    return result.rename(
        columns={
            "mean": f"{prefix}_cluster_mean",
            "count": f"{prefix}_finite_repeats",
        }
    )


shap_clusters = cluster_means(shap_raw, "shap")
lime_clusters = cluster_means(lime_raw, "lime")
clusters = shap_clusters.merge(
    lime_clusters,
    on=cluster_keys,
    how="inner",
    validate="one_to_one",
)
assert len(clusters) == 9_000
assert set(clusters["shap_finite_repeats"]) == {10}
assert int(clusters["lime_finite_repeats"].min()) == 1
assert clusters["lime_cluster_mean"].notna().all()
clusters["shap_minus_lime"] = (
    clusters["shap_cluster_mean"] - clusters["lime_cluster_mean"]
)

table_06 = pd.read_csv(TABLE_06_PATH)
families = table_06[["dataset", "model", "family"]].drop_duplicates()
assert len(families) == 18
clusters = clusters.merge(
    families,
    on=["dataset", "model"],
    how="left",
    validate="many_to_one",
)
cluster_order = [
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
clusters = clusters[cluster_order].sort_values(
    ["dataset", "model", "reference_position"], ignore_index=True
)

mean_check = (
    clusters.groupby(["dataset", "model"], as_index=False)[
        ["shap_cluster_mean", "lime_cluster_mean"]
    ]
    .mean()
    .merge(
        table_06[["dataset", "model", "shap_mean", "lime_mean"]],
        on=["dataset", "model"],
        validate="one_to_one",
    )
)
maximum_rq1_mean_difference = float(
    np.max(
        np.abs(
            np.column_stack(
                [
                    mean_check["shap_cluster_mean"] - mean_check["shap_mean"],
                    mean_check["lime_cluster_mean"] - mean_check["lime_mean"],
                ]
            )
        )
    )
)
assert maximum_rq1_mean_difference <= 1.0e-12

test_records = []
for (dataset, model, family), frame in clusters.groupby(
    ["dataset", "model", "family"], sort=True
):
    differences = frame["shap_minus_lime"].to_numpy(dtype=np.float64)
    assert len(differences) == REFERENCE_CLUSTERS
    assert np.isfinite(differences).all()
    nonzero = differences[~np.isclose(differences, 0.0, rtol=0.0, atol=0.0)]
    assert len(nonzero) > 0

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
    rank_total = positive_rank_sum + negative_rank_sum
    rank_biserial = (positive_rank_sum - negative_rank_sum) / rank_total
    standard_deviation = float(np.std(differences, ddof=1))
    cohens_dz = float(np.mean(differences) / standard_deviation)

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
            "cohens_dz": cohens_dz,
            "wilcoxon_statistic": float(result.statistic),
            "wilcoxon_z": float(result.zstatistic),
            "p_value": float(result.pvalue),
            "positive_rank_sum": positive_rank_sum,
            "negative_rank_sum": negative_rank_sum,
            "rank_biserial_r": float(rank_biserial),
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
    np.where(
        table_12["mean_difference"] > 0.0,
        "SHAP_higher",
        "LIME_higher",
    ),
)
table_12 = table_12.sort_values(["dataset", "model"], ignore_index=True)
assert len(table_12) == 18
assert np.isfinite(
    table_12.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
).all()

# -----------------------------------------------------------------------------
# Table 13: SHAP-centered XAI-Score
# -----------------------------------------------------------------------------
components = pd.read_csv(COMPONENT_REGISTRY_PATH)
assert len(components) == 18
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
assert components["xai_score"].between(0.0, 1.0).all()
assert set(components["global_rank"]) == set(range(1, 19))
assert set(components.loc[components["dataset"].eq("edgeiiot"), "dataset_rank"]) == set(
    range(1, 10)
)
assert set(
    components.loc[components["dataset"].eq("cicids2017"), "dataset_rank"]
) == set(range(1, 10))

table_13_columns = [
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
table_13 = components[table_13_columns].sort_values(
    ["global_rank", "dataset", "model"], ignore_index=True
)
components = components.sort_values(["dataset", "model"], ignore_index=True)

# -----------------------------------------------------------------------------
# Deterministic artifacts
# -----------------------------------------------------------------------------
artifact_frames = {
    "table_12": (TABLE_12_PATH, table_12),
    "table_12_clusters": (TABLE_12_CLUSTERS_PATH, clusters),
    "table_13": (TABLE_13_PATH, table_13),
    "table_13_components": (TABLE_13_COMPONENTS_PATH, components),
}
artifact_statuses = {}
for name, (path, frame) in artifact_frames.items():
    payload = frame.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.17g",
    ).encode("utf-8")
    artifact_statuses[name] = save_or_verify(path, payload)

direction_counts = table_12["direction"].value_counts().to_dict()
top_groups = table_13.head(5)[
    ["dataset", "model", "global_rank", "xai_score"]
].to_dict(orient="records")
manifest_core = {
    "analysis": "final_statistical_tests_and_xai_score_results",
    "schema_version": 1,
    "status": "complete",
    "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
    "source_protocol_file_sha256": file_sha256(PROTOCOL_PATH),
    "table_12": {
        "rows": 18,
        "cluster_rows": 9_000,
        "raw_rows_per_method": 90_000,
        "undefined_lime_input_values": 651,
        "maximum_rq1_mean_difference": maximum_rq1_mean_difference,
        "direction_counts": direction_counts,
    },
    "table_13": {
        "rows": 18,
        "weights": WEIGHTS,
        "top_five": top_groups,
    },
    "artifacts": {
        name: {
            "path": relative_path(path),
            "rows": int(len(frame)),
            "sha256": file_sha256(path),
        }
        for name, (path, frame) in artifact_frames.items()
    },
}
manifest_core["results_manifest_sha256"] = canonical_json_sha256(manifest_core)
manifest_payload = (
    json.dumps(manifest_core, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
).encode("utf-8")
manifest_status = save_or_verify(RESULTS_MANIFEST_PATH, manifest_payload)

elapsed_seconds = time.perf_counter() - start
temporary_files = list(SYNTHESIS_ROOT.rglob("*.tmp"))
print("\nFINAL TABLE 12 VE TABLE 13 SONUCLARI")
print("Table 12 satiri:", len(table_12))
print("Table 12 cluster satiri:", len(clusters))
print("SHAP/LIME ham satir:", len(shap_raw), "/", len(lime_raw))
print("Tanimsiz LIME girdisi:", int(lime_raw["instance_spearman"].isna().sum()))
print("RQ1 ozet maksimum farki:", maximum_rq1_mean_difference)
print("Table 12 yon dagilimi:", direction_counts)
print("Table 13 satiri:", len(table_13))
print("Table 12 durumu:", artifact_statuses["table_12"])
print("Cluster ek tablo durumu:", artifact_statuses["table_12_clusters"])
print("Table 13 durumu:", artifact_statuses["table_13"])
print("XAI-Score ek tablo durumu:", artifact_statuses["table_13_components"])
print("Manifest durumu:", manifest_status)
print("Hesaplama suresi (saniye):", round(elapsed_seconds, 3))
for name, (path, _) in artifact_frames.items():
    print(f"{name} SHA256:", file_sha256(path))
print("Manifest SHA256:", file_sha256(RESULTS_MANIFEST_PATH))
print("Gecici dosya:", len(temporary_files))
print("\nTABLE 12: ESLESTIRILMIS SHAP-LIME ISTATISTIKSEL TESTLERI")
print(
    table_12[
        [
            "dataset",
            "model",
            "shap_mean",
            "lime_mean",
            "mean_difference",
            "cohens_dz",
            "p_bonferroni",
            "rank_biserial_r",
            "direction",
        ]
    ].to_string(index=False)
)
print("\nTABLE 13: SHAP-CENTERED XAI-SCORE")
print(
    table_13[
        [
            "global_rank",
            "dataset",
            "model",
            "xai_score",
            "perturbation_stability",
            "model_variation_stability",
            "fidelity",
            "runtime_seconds_per_explanation",
        ]
    ].to_string(index=False)
)
print(
    "\nTable 12 cluster-duzeyi eslestirilmis testleri ve Table 13 "
    "SHAP-merkezli XAI-Score guncel denetlenmis kaynaklardan tamamlandi."
)
