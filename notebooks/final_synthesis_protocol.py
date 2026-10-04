from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT_ROOT / "revision_runs" / "xai_full_v1"
SYNTHESIS_ROOT = RUN_ROOT / "final_synthesis_v1"
PROTOCOL_ROOT = SYNTHESIS_ROOT / "protocol"

RQ1_ROOT = RUN_ROOT / "rq1_perturbation_v1"
RQ1_COMPARISON_ROOT = (
    RQ1_ROOT / "shap_lime_method_comparison_v1" / "reporting_v1"
)
RQ2_ROOT = RUN_ROOT / "rq2_pairwise"
RQ4_ROOT = RUN_ROOT / "rq4_fidelity_v1" / "reporting_v1"
MAIN_SHAP_ROOT = RUN_ROOT / "shap_main500_v1"

SOURCE_PATHS = {
    "rq1_shap_instance": (
        RQ1_ROOT
        / "shap_stability_analysis_v1"
        / "paired_analysis"
        / "paired_instance_metrics.csv"
    ),
    "rq1_lime_instance": (
        RQ1_ROOT
        / "lime_stability_analysis_v1"
        / "paired_analysis"
        / "paired_instance_metrics.csv"
    ),
    "rq1_table_06": (
        RQ1_COMPARISON_ROOT / "table_06_rq1_perturbation_stability.csv"
    ),
    "rq1_shap_audit": (
        RQ1_ROOT
        / "shap_stability_analysis_v1"
        / "audit"
        / "paired_analysis_deep_audit_summary.json"
    ),
    "rq1_lime_audit": (
        RQ1_ROOT
        / "lime_stability_analysis_v1"
        / "paired_analysis"
        / "audit"
        / "paired_lime_deep_audit_summary.json"
    ),
    "rq1_reporting_audit": (
        RQ1_COMPARISON_ROOT
        / "audit"
        / "rq1_reporting_deep_audit_summary.json"
    ),
    "rq2_algorithm_summary": RQ2_ROOT / "algorithm_summary.csv",
    "rq2_pairwise_audit": RQ2_ROOT / "pairwise_integrity_audit_summary.json",
    "rq4_table_10": RQ4_ROOT / "table_10_rq4_fidelity.csv",
    "rq4_reporting_audit": (
        RQ4_ROOT / "audit" / "rq4_reporting_deep_audit_summary.json"
    ),
    "main_shap_metrics": MAIN_SHAP_ROOT / "metrics_all.csv",
    "main_shap_audit": (
        MAIN_SHAP_ROOT / "audit" / "main_shap_deep_audit_summary.json"
    ),
}
EXPECTED_SOURCE_HASHES = {
    "rq1_shap_instance": "a04a28026a81e24b37b13da6c7994fe29bb3c5e6a8870aaf5ff42ed46742e4b8",
    "rq1_lime_instance": "df1adc3b1fee2cf05161887f37f9bdbac4ee51ab56696b1c8969b370b880ab7a",
    "rq1_table_06": "9ca566e5c3b25fc2054dc0140d3443072341613ac9ecaa151116493485faf47d",
    "rq1_shap_audit": "4e58e0674a92daa1bb00fe2d0df39a4489ab25f07a56d674f6977aca5c0cb3df",
    "rq1_lime_audit": "ad943d42b3ae9e941229e5124c893efa2bb9adcdb0c043a3b8269d12bcf1b83a",
    "rq1_reporting_audit": "941eeabb5c53172844b4bdf1dd464f717c65541a311305ab04219c82b1953d7e",
    "rq2_algorithm_summary": "0b03499e7b408c6dfa31bb1e48639c7f995cbfeaf20a3a03b955f7eaae95b30e",
    "rq2_pairwise_audit": "4d6f35e5ab88e0bcaba6361aaf6daf02eaa6382e82db3f9705f10c0f823689c6",
    "rq4_table_10": "70f41c671cf45047f512db963b414d61991c83cd53dc168e67bf53ce63b6a621",
    "rq4_reporting_audit": "f95622bf1885d02fcd2247f0ebbab212fb44bce7aef9a4853c3f4919b41e8d6d",
    "main_shap_metrics": "303a2dff151c74a872977724014077df108b20f0a00be5383447239a64eaa24b",
    "main_shap_audit": "742523b5b7adb3cf9bc12e37c27c4255157449b10061d6a75986abdbc69d7457",
}
SOURCE_PURPOSES = {
    "rq1_shap_instance": "Table 12 SHAP paired cluster values",
    "rq1_lime_instance": "Table 12 LIME paired cluster values",
    "rq1_table_06": "Table 13 perturbation component",
    "rq1_shap_audit": "RQ1 SHAP source integrity",
    "rq1_lime_audit": "RQ1 LIME source integrity",
    "rq1_reporting_audit": "RQ1 reporting integrity",
    "rq2_algorithm_summary": "Table 13 model-variation component",
    "rq2_pairwise_audit": "RQ2 pairwise source integrity",
    "rq4_table_10": "Table 13 fidelity component",
    "rq4_reporting_audit": "RQ4 reporting integrity",
    "main_shap_metrics": "Table 13 SHAP runtime component",
    "main_shap_audit": "Main SHAP runtime source integrity",
}

INPUT_REGISTRY_PATH = PROTOCOL_ROOT / "final_synthesis_input_registry.csv"
COMPONENT_REGISTRY_PATH = PROTOCOL_ROOT / "xai_score_component_registry.csv"
PROTOCOL_PATH = PROTOCOL_ROOT / "final_synthesis_protocol.json"

DATASETS = ["cicids2017", "edgeiiot"]
MODELS = ["CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB"]
PRIMARY_NOISE = 0.05
PRIMARY_K = 5
REFERENCE_CLUSTERS = 500
PERTURBATION_REPEATS = 10
ALPHA = 0.05
XAI_SCORE_WEIGHTS = {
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


start = time.perf_counter()
missing_paths = [str(path) for path in SOURCE_PATHS.values() if not path.exists()]
print("Eksik final sentez kaynagi:", missing_paths)
assert not missing_paths

actual_hashes = {
    name: file_sha256(path) for name, path in SOURCE_PATHS.items()
}
hash_mismatches = {
    name: {"expected": EXPECTED_SOURCE_HASHES[name], "actual": actual}
    for name, actual in actual_hashes.items()
    if actual != EXPECTED_SOURCE_HASHES[name]
}
print("Kaynak hash uyusmazligi:", hash_mismatches)
assert not hash_mismatches

rq1_shap_audit = load_json(SOURCE_PATHS["rq1_shap_audit"])
rq1_lime_audit = load_json(SOURCE_PATHS["rq1_lime_audit"])
rq1_reporting_audit = load_json(SOURCE_PATHS["rq1_reporting_audit"])
rq2_audit = load_json(SOURCE_PATHS["rq2_pairwise_audit"])
rq4_audit = load_json(SOURCE_PATHS["rq4_reporting_audit"])
main_shap_audit = load_json(SOURCE_PATHS["main_shap_audit"])

assert rq1_shap_audit["failed_groups"] == 0
assert rq1_shap_audit["passed_groups"] == 18
assert rq1_lime_audit["failed_groups"] == 0
assert rq1_lime_audit["passed_groups"] == 18
assert rq1_reporting_audit["failed_artifacts"] == 0
assert rq2_audit["overall_status"] == "passed"
assert rq2_audit["groups_failed"] == 0
assert rq4_audit["failed_artifacts"] == 0
assert main_shap_audit["failed_checkpoints"] == 0

source_rows = {
    "rq1_shap_instance": 540_000,
    "rq1_lime_instance": 540_000,
    "rq1_table_06": 18,
    "rq1_shap_audit": 1,
    "rq1_lime_audit": 1,
    "rq1_reporting_audit": 1,
    "rq2_algorithm_summary": 36,
    "rq2_pairwise_audit": 1,
    "rq4_table_10": 18,
    "rq4_reporting_audit": 1,
    "main_shap_metrics": 18,
    "main_shap_audit": 1,
}
input_registry = pd.DataFrame(
    [
        {
            "source": name,
            "purpose": SOURCE_PURPOSES[name],
            "rows_or_objects": source_rows[name],
            "sha256": actual_hashes[name],
            "path": relative_path(path),
        }
        for name, path in SOURCE_PATHS.items()
    ]
)
input_payload = input_registry.to_csv(
    index=False,
    lineterminator="\n",
).encode("utf-8")
input_status = save_or_verify(INPUT_REGISTRY_PATH, input_payload)

rq1_table = pd.read_csv(SOURCE_PATHS["rq1_table_06"])
rq2_summary = pd.read_csv(SOURCE_PATHS["rq2_algorithm_summary"])
rq4_table = pd.read_csv(SOURCE_PATHS["rq4_table_10"])
runtime_table = pd.read_csv(SOURCE_PATHS["main_shap_metrics"])

rq1_component = rq1_table.loc[
    np.isclose(rq1_table["noise_level"], PRIMARY_NOISE),
    ["dataset", "model", "family", "shap_mean"],
].rename(columns={"shap_mean": "perturbation_stability"})
rq2_component = rq2_summary.loc[
    rq2_summary["feature_space"].eq("canonical_union"),
    [
        "dataset",
        "model",
        "instance_spearman_mean",
        "models",
        "model_pairs",
        "reference_rows",
    ],
].rename(
    columns={
        "instance_spearman_mean": "model_variation_stability",
        "models": "rq2_trained_models",
        "model_pairs": "rq2_model_pairs",
        "reference_rows": "rq2_reference_rows",
    }
)
rq4_component = rq4_table.loc[
    rq4_table["k"].eq(PRIMARY_K),
    ["dataset", "model", "shap_top_delta_f1_macro"],
].rename(columns={"shap_top_delta_f1_macro": "fidelity"})
runtime_component = runtime_table.loc[
    :,
    ["dataset", "model", "elapsed_seconds", "reference_rows"],
].rename(
    columns={
        "elapsed_seconds": "shap_runtime_seconds",
        "reference_rows": "runtime_reference_rows",
    }
)
runtime_component["runtime_seconds_per_explanation"] = (
    runtime_component["shap_runtime_seconds"]
    / runtime_component["runtime_reference_rows"]
)

component_registry = (
    rq1_component.merge(
        rq2_component,
        on=["dataset", "model"],
        how="inner",
        validate="one_to_one",
    )
    .merge(
        rq4_component,
        on=["dataset", "model"],
        how="inner",
        validate="one_to_one",
    )
    .merge(
        runtime_component,
        on=["dataset", "model"],
        how="inner",
        validate="one_to_one",
    )
    .sort_values(["dataset", "model"], ignore_index=True)
)
assert len(component_registry) == 18
assert not component_registry.duplicated(["dataset", "model"]).any()
assert set(component_registry["dataset"]) == set(DATASETS)
assert set(component_registry["model"]) == set(MODELS)
assert set(component_registry["rq2_trained_models"]) == {50}
assert set(component_registry["rq2_model_pairs"]) == {1225}
assert set(component_registry["rq2_reference_rows"]) == {100}
assert set(component_registry["runtime_reference_rows"]) == {500}

component_columns = [
    "perturbation_stability",
    "model_variation_stability",
    "fidelity",
    "shap_runtime_seconds",
    "runtime_seconds_per_explanation",
]
assert np.isfinite(
    component_registry[component_columns].to_numpy(dtype=np.float64)
).all()
assert component_registry["perturbation_stability"].between(-1.0, 1.0).all()
assert component_registry["model_variation_stability"].between(-1.0, 1.0).all()
assert component_registry["fidelity"].between(-1.0, 1.0).all()
assert (component_registry["runtime_seconds_per_explanation"] > 0.0).all()

component_payload = component_registry.to_csv(
    index=False,
    lineterminator="\n",
    float_format="%.17g",
).encode("utf-8")
component_status = save_or_verify(COMPONENT_REGISTRY_PATH, component_payload)

protocol_core = {
    "analysis": "final_statistical_tests_and_xai_score",
    "schema_version": 1,
    "status": "locked",
    "model_dataset_groups": 18,
    "source_artifacts": 12,
    "table_12": {
        "comparison": "SHAP_minus_LIME",
        "noise_level": PRIMARY_NOISE,
        "feature_space": "model_local_features",
        "metric": "instance_spearman",
        "analysis_unit": "reference_cluster",
        "reference_clusters_per_group": REFERENCE_CLUSTERS,
        "perturbation_repeats_per_cluster": PERTURBATION_REPEATS,
        "within_cluster_aggregation": "finite_mean_across_repeats",
        "paired_test": "two_sided_wilcoxon_signed_rank",
        "wilcoxon_zero_method": "wilcox",
        "multiple_testing": "bonferroni_across_18_model_dataset_groups",
        "alpha": ALPHA,
        "effect_sizes": ["paired_cohens_dz", "matched_pairs_rank_biserial"],
        "naive_instance_repeat_test": False,
    },
    "table_13": {
        "scope": "SHAP_centered_model_explainability_score",
        "component_normalization": "global_minmax_across_18_model_dataset_groups",
        "constant_component_policy": "normalized_value_one",
        "perturbation_component": {
            "source": "RQ1 Table 6",
            "metric": "model_local_instance_spearman",
            "noise_level": PRIMARY_NOISE,
        },
        "model_variation_component": {
            "source": "RQ2 algorithm summary",
            "feature_space": "canonical_union",
            "metric": "instance_spearman_mean",
            "trained_models": 50,
            "model_pairs": 1225,
            "reference_rows": 100,
        },
        "fidelity_component": {
            "source": "RQ4 Table 10",
            "metric": "SHAP_top_k_macro_f1_drop",
            "k": PRIMARY_K,
        },
        "runtime_component": {
            "source": "main 500 all-class SHAP",
            "metric": "seconds_per_explanation",
            "reference_rows": 500,
            "efficiency_transform": "one_minus_global_minmax",
        },
        "weights": XAI_SCORE_WEIGHTS,
        "score_formula": (
            "0.30*perturbation_stability_normalized + "
            "0.25*model_variation_stability_normalized + "
            "0.30*fidelity_normalized + 0.15*runtime_efficiency"
        ),
        "ranking": "descending_score",
        "uncertainty_claim": False,
    },
    "input_registry": {
        "path": relative_path(INPUT_REGISTRY_PATH),
        "sha256": file_sha256(INPUT_REGISTRY_PATH),
    },
    "component_registry": {
        "path": relative_path(COMPONENT_REGISTRY_PATH),
        "sha256": file_sha256(COMPONENT_REGISTRY_PATH),
    },
}
protocol_core["protocol_sha256"] = canonical_json_sha256(protocol_core)
protocol_payload = (
    json.dumps(protocol_core, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
).encode("utf-8")
protocol_status = save_or_verify(PROTOCOL_PATH, protocol_payload)

elapsed_seconds = time.perf_counter() - start
temporary_files = list(SYNTHESIS_ROOT.rglob("*.tmp"))
print("\nFINAL SENTEZ PROTOKOLU KILITLENDI")
print("Protokol durumu:", protocol_status)
print("Input registry durumu:", input_status)
print("XAI-Score component registry durumu:", component_status)
print("Kaynak artifact:", 12)
print("Model-dataset grubu:", 18)
print("Table 12 referans cluster/grup:", REFERENCE_CLUSTERS)
print("Table 12 tekrar/cluster:", PERTURBATION_REPEATS)
print("Table 12 test:", "paired Wilcoxon + Cohen's dz + rank-biserial")
print("Table 12 coklu test:", "Bonferroni, 18 hipotez")
print("Table 13 kapsam:", "SHAP-centered XAI-Score")
print("Table 13 agirliklar:", XAI_SCORE_WEIGHTS)
print("Input registry SHA256:", file_sha256(INPUT_REGISTRY_PATH))
print("Component registry SHA256:", file_sha256(COMPONENT_REGISTRY_PATH))
print("Final sentez protokol SHA256:", protocol_core["protocol_sha256"])
print("Hazirlama suresi (saniye):", round(elapsed_seconds, 3))
print("Gecici dosya:", len(temporary_files))
print(
    "\nGuncel RQ1, RQ2, RQ4 ve ana SHAP runtime kaynaklari; "
    "Table 12 istatistiksel testleri ile Table 13 XAI-Score icin "
    "basariyla kilitlendi."
)
