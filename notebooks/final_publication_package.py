from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT_ROOT / "revision_runs" / "xai_full_v1"
PACKAGE_ROOT = RUN_ROOT / "publication_package_v1"
TABLE_ROOT = PACKAGE_ROOT / "tables"
FIGURE_ROOT = PACKAGE_ROOT / "figures"
AUDIT_ROOT = PACKAGE_ROOT / "audits"
MANIFEST_ROOT = PACKAGE_ROOT / "manifests"

INVENTORY_PATH = PACKAGE_ROOT / "publication_artifact_inventory.csv"
README_PATH = PACKAGE_ROOT / "README.md"
PACKAGE_MANIFEST_PATH = PACKAGE_ROOT / "publication_package_manifest.json"


def artifact(
    section: str,
    kind: str,
    source: str,
    destination: str,
) -> dict:
    return {
        "section": section,
        "artifact_kind": kind,
        "source_path": source,
        "package_path": destination,
    }


ARTIFACTS = [
    # RQ1
    artifact(
        "rq1",
        "table",
        "revision_runs/xai_full_v1/rq1_perturbation_v1/shap_lime_method_comparison_v1/reporting_v1/table_06_rq1_perturbation_stability.csv",
        "tables/table_06_rq1_perturbation_stability.csv",
    ),
    artifact(
        "rq1",
        "figure",
        "revision_runs/xai_full_v1/rq1_perturbation_v1/shap_lime_method_comparison_v1/reporting_v1/figures/rq1_instance_spearman_stability_curves.png",
        "figures/rq1_instance_spearman_stability_curves.png",
    ),
    artifact(
        "rq1",
        "figure",
        "revision_runs/xai_full_v1/rq1_perturbation_v1/shap_lime_method_comparison_v1/reporting_v1/figures/rq1_shap_minus_lime_heatmap.png",
        "figures/rq1_shap_minus_lime_heatmap.png",
    ),
    artifact(
        "rq1",
        "figure",
        "revision_runs/xai_full_v1/rq1_perturbation_v1/shap_lime_method_comparison_v1/reporting_v1/figures/rq1_method_superiority_counts.png",
        "figures/rq1_method_superiority_counts.png",
    ),
    artifact(
        "rq1",
        "audit",
        "revision_runs/xai_full_v1/rq1_perturbation_v1/shap_lime_method_comparison_v1/reporting_v1/audit/rq1_reporting_deep_audit_summary.json",
        "audits/rq1_reporting_deep_audit_summary.json",
    ),
    artifact(
        "rq1",
        "manifest",
        "revision_runs/xai_full_v1/rq1_perturbation_v1/shap_lime_method_comparison_v1/reporting_v1/rq1_reporting_manifest.json",
        "manifests/rq1_reporting_manifest.json",
    ),
    artifact(
        "rq1",
        "manifest",
        "revision_runs/xai_full_v1/rq1_perturbation_v1/shap_lime_method_comparison_v1/reporting_v1/figures/rq1_figure_manifest.json",
        "manifests/rq1_figure_manifest.json",
    ),
    # RQ2
    artifact(
        "rq2",
        "table",
        "revision_runs/xai_full_v1/rq2_pairwise/algorithm_summary.csv",
        "tables/rq2_model_variation_algorithm_summary.csv",
    ),
    artifact(
        "rq2",
        "table",
        "revision_runs/xai_full_v1/rq2_pairwise/clustered_bootstrap/results/algorithm_clustered_ci.csv",
        "tables/rq2_model_variation_clustered_ci.csv",
    ),
    artifact(
        "rq2",
        "audit",
        "revision_runs/xai_full_v1/rq2_pairwise/pairwise_integrity_audit_summary.json",
        "audits/rq2_pairwise_integrity_audit_summary.json",
    ),
    artifact(
        "rq2",
        "audit",
        "revision_runs/xai_full_v1/rq2_pairwise/clustered_bootstrap/results/clustered_bootstrap_integrity_audit_summary.json",
        "audits/rq2_clustered_bootstrap_integrity_audit_summary.json",
    ),
    artifact(
        "rq2",
        "manifest",
        "revision_runs/xai_full_v1/rq2_pairwise/rq2_pairwise_analysis_manifest.json",
        "manifests/rq2_pairwise_analysis_manifest.json",
    ),
    artifact(
        "rq2",
        "manifest",
        "revision_runs/xai_full_v1/rq2_pairwise/clustered_bootstrap/results/clustered_bootstrap_analysis_manifest.json",
        "manifests/rq2_clustered_bootstrap_analysis_manifest.json",
    ),
    # RQ3
    artifact(
        "rq3",
        "table",
        "revision_runs/xai_full_v1/rq3_f1_xai_correlation_v1/clustered_bootstrap_v1/reporting_v1/table_05_rq3_f1_xai_correlation.csv",
        "tables/table_05_rq3_f1_xai_correlation.csv",
    ),
    artifact(
        "rq3",
        "figure",
        "revision_runs/xai_full_v1/rq3_f1_xai_correlation_v1/clustered_bootstrap_v1/reporting_v1/figures/rq3_performance_xai_stability_scatter.png",
        "figures/rq3_performance_xai_stability_scatter.png",
    ),
    artifact(
        "rq3",
        "figure",
        "revision_runs/xai_full_v1/rq3_f1_xai_correlation_v1/clustered_bootstrap_v1/reporting_v1/figures/rq3_main_correlation_forest.png",
        "figures/rq3_main_correlation_forest.png",
    ),
    artifact(
        "rq3",
        "figure",
        "revision_runs/xai_full_v1/rq3_f1_xai_correlation_v1/clustered_bootstrap_v1/reporting_v1/figures/rq3_per_algorithm_correlation_forest.png",
        "figures/rq3_per_algorithm_correlation_forest.png",
    ),
    artifact(
        "rq3",
        "audit",
        "revision_runs/xai_full_v1/rq3_f1_xai_correlation_v1/clustered_bootstrap_v1/reporting_v1/audit/rq3_reporting_deep_audit_summary.json",
        "audits/rq3_reporting_deep_audit_summary.json",
    ),
    artifact(
        "rq3",
        "audit",
        "revision_runs/xai_full_v1/rq3_f1_xai_correlation_v1/clustered_bootstrap_v1/reporting_v1/figures/audit/rq3_figure_deep_audit_summary.json",
        "audits/rq3_figure_deep_audit_summary.json",
    ),
    artifact(
        "rq3",
        "manifest",
        "revision_runs/xai_full_v1/rq3_f1_xai_correlation_v1/clustered_bootstrap_v1/reporting_v1/rq3_reporting_manifest.json",
        "manifests/rq3_reporting_manifest.json",
    ),
    artifact(
        "rq3",
        "manifest",
        "revision_runs/xai_full_v1/rq3_f1_xai_correlation_v1/clustered_bootstrap_v1/reporting_v1/figures/rq3_figure_manifest.json",
        "manifests/rq3_figure_manifest.json",
    ),
    # RQ4
    artifact(
        "rq4",
        "table",
        "revision_runs/xai_full_v1/rq4_fidelity_v1/reporting_v1/table_10_rq4_fidelity.csv",
        "tables/table_10_rq4_fidelity.csv",
    ),
    artifact(
        "rq4",
        "figure",
        "revision_runs/xai_full_v1/rq4_fidelity_v1/reporting_v1/figures/rq4_deletion_fidelity_curves.png",
        "figures/rq4_deletion_fidelity_curves.png",
    ),
    artifact(
        "rq4",
        "figure",
        "revision_runs/xai_full_v1/rq4_fidelity_v1/reporting_v1/figures/rq4_k5_fidelity_comparison.png",
        "figures/rq4_k5_fidelity_comparison.png",
    ),
    artifact(
        "rq4",
        "figure",
        "revision_runs/xai_full_v1/rq4_fidelity_v1/reporting_v1/figures/rq4_shap_minus_lime_forest.png",
        "figures/rq4_shap_minus_lime_forest.png",
    ),
    artifact(
        "rq4",
        "audit",
        "revision_runs/xai_full_v1/rq4_fidelity_v1/reporting_v1/audit/rq4_reporting_deep_audit_summary.json",
        "audits/rq4_reporting_deep_audit_summary.json",
    ),
    artifact(
        "rq4",
        "audit",
        "revision_runs/xai_full_v1/rq4_fidelity_v1/reporting_v1/figures/audit/rq4_figure_integrity_audit_summary.json",
        "audits/rq4_figure_integrity_audit_summary.json",
    ),
    artifact(
        "rq4",
        "manifest",
        "revision_runs/xai_full_v1/rq4_fidelity_v1/reporting_v1/rq4_reporting_manifest.json",
        "manifests/rq4_reporting_manifest.json",
    ),
    artifact(
        "rq4",
        "manifest",
        "revision_runs/xai_full_v1/rq4_fidelity_v1/reporting_v1/figures/rq4_figure_manifest.json",
        "manifests/rq4_figure_manifest.json",
    ),
    # RQ5
    artifact(
        "rq5",
        "table",
        "revision_runs/xai_full_v1/rq5_adversarial_v1/reporting_v1/table_14_rq5_adversarial_xai.csv",
        "tables/table_14_rq5_adversarial_xai.csv",
    ),
    artifact(
        "rq5",
        "figure",
        "revision_runs/xai_full_v1/rq5_adversarial_v1/reporting_v1/figures/rq5_attack_impact_curves.png",
        "figures/rq5_attack_impact_curves.png",
    ),
    artifact(
        "rq5",
        "figure",
        "revision_runs/xai_full_v1/rq5_adversarial_v1/reporting_v1/figures/rq5_explanation_robustness_curves.png",
        "figures/rq5_explanation_robustness_curves.png",
    ),
    artifact(
        "rq5",
        "figure",
        "revision_runs/xai_full_v1/rq5_adversarial_v1/reporting_v1/figures/rq5_shap_minus_lime_forest.png",
        "figures/rq5_shap_minus_lime_forest.png",
    ),
    artifact(
        "rq5",
        "audit",
        "revision_runs/xai_full_v1/rq5_adversarial_v1/reporting_v1/audit/rq5_reporting_deep_audit_summary.json",
        "audits/rq5_reporting_deep_audit_summary.json",
    ),
    artifact(
        "rq5",
        "audit",
        "revision_runs/xai_full_v1/rq5_adversarial_v1/reporting_v1/figures/audit/rq5_figure_deep_audit_summary.json",
        "audits/rq5_figure_deep_audit_summary.json",
    ),
    artifact(
        "rq5",
        "manifest",
        "revision_runs/xai_full_v1/rq5_adversarial_v1/reporting_v1/rq5_reporting_manifest.json",
        "manifests/rq5_reporting_manifest.json",
    ),
    artifact(
        "rq5",
        "manifest",
        "revision_runs/xai_full_v1/rq5_adversarial_v1/reporting_v1/figures/rq5_figure_manifest.json",
        "manifests/rq5_figure_manifest.json",
    ),
    # Final synthesis
    artifact(
        "final_synthesis",
        "table",
        "revision_runs/xai_full_v1/final_synthesis_v1/results/table_12_statistical_tests.csv",
        "tables/table_12_statistical_tests.csv",
    ),
    artifact(
        "final_synthesis",
        "table",
        "revision_runs/xai_full_v1/final_synthesis_v1/results/table_13_xai_score.csv",
        "tables/table_13_xai_score.csv",
    ),
    artifact(
        "final_synthesis",
        "figure",
        "revision_runs/xai_full_v1/final_synthesis_v1/reporting_v1/figures/table_12_paired_effect_sizes.png",
        "figures/table_12_paired_effect_sizes.png",
    ),
    artifact(
        "final_synthesis",
        "figure",
        "revision_runs/xai_full_v1/final_synthesis_v1/reporting_v1/figures/table_13_xai_score_ranking.png",
        "figures/table_13_xai_score_ranking.png",
    ),
    artifact(
        "final_synthesis",
        "figure",
        "revision_runs/xai_full_v1/final_synthesis_v1/reporting_v1/figures/table_13_xai_score_components.png",
        "figures/table_13_xai_score_components.png",
    ),
    artifact(
        "final_synthesis",
        "audit",
        "revision_runs/xai_full_v1/final_synthesis_v1/audit/final_synthesis_deep_audit_summary.json",
        "audits/final_synthesis_deep_audit_summary.json",
    ),
    artifact(
        "final_synthesis",
        "audit",
        "revision_runs/xai_full_v1/final_synthesis_v1/reporting_v1/figures/audit/final_synthesis_figure_deep_audit_summary.json",
        "audits/final_synthesis_figure_deep_audit_summary.json",
    ),
    artifact(
        "final_synthesis",
        "manifest",
        "revision_runs/xai_full_v1/final_synthesis_v1/results/final_synthesis_results_manifest.json",
        "manifests/final_synthesis_results_manifest.json",
    ),
    artifact(
        "final_synthesis",
        "manifest",
        "revision_runs/xai_full_v1/final_synthesis_v1/reporting_v1/figures/final_synthesis_figure_manifest.json",
        "manifests/final_synthesis_figure_manifest.json",
    ),
]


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


def audit_passed(payload: dict) -> bool:
    if payload.get("status") == "passed":
        return True
    if payload.get("overall_status") == "passed":
        return True
    failed = payload.get("failed_artifacts", payload.get("failed_groups"))
    passed = payload.get("passed_artifacts", payload.get("passed_groups"))
    return failed == 0 and isinstance(passed, int) and passed > 0


start = time.perf_counter()
assert len(ARTIFACTS) == 46
assert len({row["package_path"] for row in ARTIFACTS}) == len(ARTIFACTS)

missing_sources = [
    row["source_path"]
    for row in ARTIFACTS
    if not (PROJECT_ROOT / row["source_path"]).exists()
]
print("Eksik final teslim kaynagi:", missing_sources)
assert not missing_sources

audit_failures = {}
for row in ARTIFACTS:
    if row["artifact_kind"] != "audit":
        continue
    source_path = PROJECT_ROOT / row["source_path"]
    payload = load_json(source_path)
    if not audit_passed(payload):
        audit_failures[row["source_path"]] = payload
print("Basarisiz kaynak audit:", list(audit_failures))
assert not audit_failures

inventory_records = []
copy_statuses = []
for row in ARTIFACTS:
    source_path = PROJECT_ROOT / row["source_path"]
    package_path = PACKAGE_ROOT / row["package_path"]
    source_payload = source_path.read_bytes()
    copy_status = save_or_verify(package_path, source_payload)
    copy_statuses.append(copy_status)
    source_sha256 = file_sha256(source_path)
    package_sha256 = file_sha256(package_path)
    assert source_sha256 == package_sha256
    inventory_records.append(
        {
            **row,
            "bytes": int(source_path.stat().st_size),
            "sha256": source_sha256,
        }
    )

inventory = pd.DataFrame(inventory_records).sort_values(
    ["section", "artifact_kind", "package_path"],
    kind="mergesort",
    ignore_index=True,
)
inventory_payload = inventory.to_csv(index=False, lineterminator="\n").encode(
    "utf-8"
)
inventory_status = save_or_verify(INVENTORY_PATH, inventory_payload)

readme_text = """# XAI IDS Reliability Publication Package v1

This directory contains the verified, publication-facing artifacts for RQ1-RQ5
and the final Table 12/13 synthesis. Every copied file is byte-identical to its
source under `revision_runs/xai_full_v1`; paths, sizes, and SHA256 digests are
recorded in `publication_artifact_inventory.csv`.

## Contents

- `tables/`: 8 principal or canonical summary tables.
- `figures/`: 15 publication figures from RQ1, RQ3, RQ4, RQ5, and the final synthesis.
- `audits/`: 11 passed deep-integrity audit summaries.
- `manifests/`: 12 source analysis, reporting, and figure manifests.

## Principal tables

- `tables/table_05_rq3_f1_xai_correlation.csv`
- `tables/table_06_rq1_perturbation_stability.csv`
- `tables/rq2_model_variation_algorithm_summary.csv`
- `tables/rq2_model_variation_clustered_ci.csv`
- `tables/table_10_rq4_fidelity.csv`
- `tables/table_12_statistical_tests.csv`
- `tables/table_13_xai_score.csv`
- `tables/table_14_rq5_adversarial_xai.csv`

## RQ2 provenance note

The package intentionally uses the current RQ2 revision-run artifacts based on
100 shared reference rows and 1,225 true model pairs per dataset-model group.
The older repository-level `results/table_08_rq2_model_variation_pairwise.csv`
is not a package source because its legacy 500-reference schema does not match
the final audited RQ2 protocol.

RQ2 has no separate final figure package. Its canonical numerical outputs,
clustered confidence intervals, pairwise audit, bootstrap audit, and manifests
are included directly.

## Integrity

`publication_package_manifest.json` locks the complete inventory and README.
Run `notebooks/final_publication_package_deep_audit.py` from the project root to
verify every packaged byte against both the package manifest and its original
source artifact.
"""
readme_payload = readme_text.encode("utf-8")
readme_status = save_or_verify(README_PATH, readme_payload)

kind_counts = inventory["artifact_kind"].value_counts().sort_index().to_dict()
section_counts = inventory["section"].value_counts().sort_index().to_dict()
total_bytes = int(inventory["bytes"].sum())
manifest_core = {
    "analysis": "xai_ids_reliability_publication_package_v1",
    "schema_version": 1,
    "status": "complete",
    "source_root": "revision_runs/xai_full_v1",
    "artifact_count": int(len(inventory)),
    "artifact_kind_counts": {key: int(value) for key, value in kind_counts.items()},
    "section_counts": {key: int(value) for key, value in section_counts.items()},
    "total_artifact_bytes": total_bytes,
    "inventory": {
        "path": INVENTORY_PATH.relative_to(PACKAGE_ROOT).as_posix(),
        "sha256": file_sha256(INVENTORY_PATH),
    },
    "readme": {
        "path": README_PATH.relative_to(PACKAGE_ROOT).as_posix(),
        "sha256": file_sha256(README_PATH),
    },
    "artifacts": [
        {
            "section": row.section,
            "artifact_kind": row.artifact_kind,
            "source_path": row.source_path,
            "package_path": row.package_path,
            "bytes": int(row.bytes),
            "sha256": row.sha256,
        }
        for row in inventory.itertuples(index=False)
    ],
}
manifest_core["package_manifest_sha256"] = canonical_json_sha256(manifest_core)
manifest_payload = (
    json.dumps(manifest_core, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
).encode("utf-8")
manifest_status = save_or_verify(PACKAGE_MANIFEST_PATH, manifest_payload)

elapsed_seconds = time.perf_counter() - start
temporary_files = list(PACKAGE_ROOT.rglob("*.tmp"))
status_counts = pd.Series(copy_statuses).value_counts().to_dict()

print("\nFINAL PUBLICATION PACKAGE V1")
print("Kaynak artifact:", len(inventory))
print("Tablo:", kind_counts["table"])
print("Sekil:", kind_counts["figure"])
print("Audit ozeti:", kind_counts["audit"])
print("Kaynak manifest:", kind_counts["manifest"])
print("Bolum dagilimi:", section_counts)
print("Kopyalama durumu:", status_counts)
print("Toplam boyut (MB):", round(total_bytes / (1024**2), 2))
print("Envanter durumu:", inventory_status)
print("README durumu:", readme_status)
print("Paket manifest durumu:", manifest_status)
print("Hesaplama suresi (saniye):", round(elapsed_seconds, 3))
print("Envanter SHA256:", file_sha256(INVENTORY_PATH))
print("README SHA256:", file_sha256(README_PATH))
print("Paket manifest SHA256:", file_sha256(PACKAGE_MANIFEST_PATH))
print("Gecici dosya:", len(temporary_files))
print("\n", inventory.groupby(["section", "artifact_kind"]).size(), sep="")
print(
    "\nRQ1-RQ5 ve final Table 12/13 icin dogrulanmis yayin tablolari, "
    "gorseller, audit ozetleri ve manifestler tek teslim paketinde "
    "basariyla kilitlendi."
)
