from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RQ5_ROOT = (
    PROJECT_ROOT
    / "revision_runs"
    / "xai_full_v1"
    / "rq5_adversarial_v1"
)
ANALYSIS_ROOT = RQ5_ROOT / "analysis_v1"
PROTOCOL_ROOT = ANALYSIS_ROOT / "protocol"
RESULTS_ROOT = ANALYSIS_ROOT / "clustered_bootstrap" / "results"
REPORTING_ROOT = RQ5_ROOT / "reporting_v1"
AUDIT_ROOT = REPORTING_ROOT / "audit"

REGISTRY_PATH = PROTOCOL_ROOT / "rq5_analysis_input_registry.csv"
BOOTSTRAP_AUDIT_PATH = (
    ANALYSIS_ROOT
    / "clustered_bootstrap"
    / "audit"
    / "rq5_bootstrap_deep_audit_summary.json"
)
SOURCE_PATHS = {
    "all_attack": RESULTS_ROOT / "attack_clustered_ci.csv",
    "all_instance": RESULTS_ROOT / "instance_explanation_clustered_ci.csv",
    "method_contrasts": RESULTS_ROOT / "method_contrast_clustered_ci.csv",
    "attack_epsilon": RESULTS_ROOT / "attack_epsilon_contrast_ci.csv",
    "instance_epsilon": RESULTS_ROOT / "instance_epsilon_contrast_ci.csv",
    "global": RESULTS_ROOT / "global_explanation_descriptive.csv",
}
REPORTING_PATHS = {
    "table_14": REPORTING_ROOT / "table_14_rq5_adversarial_xai.csv",
    "all_attack": REPORTING_ROOT / "supplementary_rq5_all_attack_metrics.csv",
    "all_instance": REPORTING_ROOT / "supplementary_rq5_all_instance_metrics.csv",
    "method_contrasts": REPORTING_ROOT / "supplementary_rq5_method_contrasts.csv",
    "attack_epsilon": REPORTING_ROOT / "supplementary_rq5_attack_epsilon_contrasts.csv",
    "instance_epsilon": REPORTING_ROOT / "supplementary_rq5_instance_epsilon_contrasts.csv",
    "global": REPORTING_ROOT / "supplementary_rq5_global_metrics.csv",
    "direction_counts": REPORTING_ROOT / "rq5_method_robustness_counts.csv",
    "manifest": REPORTING_ROOT / "rq5_reporting_manifest.json",
}
AUDIT_CSV_PATH = AUDIT_ROOT / "rq5_reporting_deep_audit.csv"
AUDIT_SUMMARY_PATH = AUDIT_ROOT / "rq5_reporting_deep_audit_summary.json"

EXPECTED_REPORTING_HASHES = {
    "table_14": "75059b08034695b8f474e397186c20b393ed05453b02043423e656986ee0be21",
    "all_attack": "225c58c5a73b804b1a480bd9aac2688d5e8118ebaadf0324a435c1a201a24202",
    "all_instance": "2f0fa2cc79b28fa71675c215ef115a462166f79a81082fcb050a4f20f4c7607a",
    "method_contrasts": "b982786510091a9ac54780db31602983f59b5caaa91e0e485bc28b13d398a6b6",
    "attack_epsilon": "75efe9b82ee15b2d951fc428fb436a07e62a96870bd5e77e7b08ef71d62c4dd3",
    "instance_epsilon": "a52660cd0413858b37648d486c94f12399258a4e3677cfc8458a68a888c54040",
    "global": "6bf39c00e6e3c5f5151f3944d5a0035b5aa856aef7094027e067c7f6593c6509",
    "direction_counts": "e62bc8b5f4abacc5b8c3cb77d06ebe74d06718974988a43937a6772fbb5e81cc",
    "manifest": "2f32b5dbd6795efcba65de27cd2136b2bd4881445ea9b3543c56228a03b2e41b",
}
EXPECTED_SOURCE_HASHES = {
    "all_attack": "359da1e20cb2dcf0fdf19496f1e5c85948574173248912f3333e547701efa80f",
    "all_instance": "86b3eab39c8d1448e69f56820829e5e0feb8c4d66e49d986bf213219bcf6d6bb",
    "method_contrasts": "1c510759b004ac250a1117f7b1c47e1008c5a01f2935e493da93d143313b1aff",
    "attack_epsilon": "8a18c2b34df579f7607951f22f56ee9dadf27251b0742b0ccf9b425a1e847527",
    "instance_epsilon": "2df9149c53257e5dfe8938adf83167f2bb2da13874b1a108473c66c7ed6200f1",
    "global": "408c2e09d3be5a8e3148784801640cf87c2c892afdacf0672fd12d92dd18b500",
}
EXPECTED_REGISTRY_SHA256 = (
    "ebe6c24ae483e51fe6a7b38a65618e615b208b6434f00f3d9761ced6c18c5ebc"
)
EXPECTED_BOOTSTRAP_AUDIT_SHA256 = (
    "baa9bad986cc5d7cefc852f2bd6bb8a5aa02f48c62a15de98649c46aa453d37a"
)

PRIMARY_EPSILON = 0.10
PRIMARY_STRATUM = "all_reference_instances"
REFERENCE_CLUSTERS = 200
BOOTSTRAP_REPETITIONS = 10_000
TOLERANCE = 1.0e-12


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
        actual_values = actual[column]
        expected_values = expected[column]
        if pd.api.types.is_numeric_dtype(actual_values) and pd.api.types.is_numeric_dtype(
            expected_values
        ):
            first = actual_values.to_numpy(dtype=np.float64)
            second = expected_values.to_numpy(dtype=np.float64)
            assert np.array_equal(np.isnan(first), np.isnan(second)), column
            finite = np.isfinite(first) & np.isfinite(second)
            if finite.any():
                maximum = max(
                    maximum,
                    float(np.max(np.abs(first[finite] - second[finite]))),
                )
        else:
            first = actual_values.fillna("<NA>").astype(str).to_numpy()
            second = expected_values.fillna("<NA>").astype(str).to_numpy()
            assert np.array_equal(first, second), column
    return maximum


def one(frame: pd.DataFrame, **filters) -> pd.Series:
    mask = np.ones(len(frame), dtype=bool)
    for column, value in filters.items():
        mask &= frame[column].eq(value).to_numpy()
    selected = frame.loc[mask]
    assert len(selected) == 1, (filters, len(selected))
    return selected.iloc[0]


start = time.perf_counter()
required_paths = [
    REGISTRY_PATH,
    BOOTSTRAP_AUDIT_PATH,
    *SOURCE_PATHS.values(),
    *REPORTING_PATHS.values(),
]
missing_paths = [str(path) for path in required_paths if not path.exists()]
print("Eksik raporlama/audit kaynagi:", missing_paths)
assert not missing_paths

source_hash_mismatches = {
    name: {"expected": EXPECTED_SOURCE_HASHES[name], "actual": file_sha256(path)}
    for name, path in SOURCE_PATHS.items()
    if file_sha256(path) != EXPECTED_SOURCE_HASHES[name]
}
reporting_hash_mismatches = {
    name: {
        "expected": EXPECTED_REPORTING_HASHES[name],
        "actual": file_sha256(path),
    }
    for name, path in REPORTING_PATHS.items()
    if file_sha256(path) != EXPECTED_REPORTING_HASHES[name]
}
print("Kaynak hash uyusmazligi:", source_hash_mismatches)
print("Raporlama hash uyusmazligi:", reporting_hash_mismatches)
assert not source_hash_mismatches
assert not reporting_hash_mismatches
assert file_sha256(REGISTRY_PATH) == EXPECTED_REGISTRY_SHA256
assert file_sha256(BOOTSTRAP_AUDIT_PATH) == EXPECTED_BOOTSTRAP_AUDIT_SHA256
assert load_json(BOOTSTRAP_AUDIT_PATH)["status"] == "passed"

manifest = load_json(REPORTING_PATHS["manifest"])
manifest_core = dict(manifest)
manifest_semantic_hash = manifest_core.pop("reporting_manifest_sha256")
assert canonical_json_sha256(manifest_core) == manifest_semantic_hash
assert manifest["status"] == "complete"

registry = pd.read_csv(REGISTRY_PATH)
sources = {name: pd.read_csv(path) for name, path in SOURCE_PATHS.items()}
reported = {
    name: pd.read_csv(path)
    for name, path in REPORTING_PATHS.items()
    if name != "manifest"
}
assert len(registry) == 54

primary_attack = sources["all_attack"].loc[
    np.isclose(sources["all_attack"]["epsilon"], PRIMARY_EPSILON)
    & (sources["all_attack"]["stratum"] == PRIMARY_STRATUM)
]
primary_instance = sources["all_instance"].loc[
    np.isclose(sources["all_instance"]["epsilon"], PRIMARY_EPSILON)
    & (sources["all_instance"]["stratum"] == PRIMARY_STRATUM)
]
primary_method = sources["method_contrasts"].loc[
    np.isclose(sources["method_contrasts"]["epsilon"], PRIMARY_EPSILON)
    & (sources["method_contrasts"]["stratum"] == PRIMARY_STRATUM)
]
registry_groups = (
    registry.sort_values(["dataset", "model", "epsilon"])
    .groupby(["dataset", "model", "family"], as_index=False)
    .first()
    .sort_values(["dataset", "model"], ignore_index=True)
)

table_records = []
for group in registry_groups.itertuples(index=False):
    dataset = str(group.dataset)
    model = str(group.model)
    family = str(group.family)
    flip = one(
        primary_attack,
        dataset=dataset,
        model=model,
        metric="prediction_flip_rate",
    )
    probability = one(
        primary_attack,
        dataset=dataset,
        model=model,
        metric="clean_predicted_probability_drop_mean",
    )
    accuracy = one(
        primary_attack,
        dataset=dataset,
        model=model,
        metric="true_label_accuracy_drop",
    )
    macro_f1 = one(
        primary_attack,
        dataset=dataset,
        model=model,
        metric="f1_macro_drop",
    )
    shap = one(
        primary_instance,
        dataset=dataset,
        model=model,
        method="SHAP",
        metric="instance_spearman",
    )
    lime = one(
        primary_instance,
        dataset=dataset,
        model=model,
        method="LIME",
        metric="instance_spearman",
    )
    contrast = one(
        primary_method,
        dataset=dataset,
        model=model,
        metric="instance_spearman",
    )
    favored_method = {
        "SHAP_more_robust": "SHAP",
        "LIME_more_robust": "LIME",
        "inconclusive": "inconclusive",
    }[str(contrast.direction)]
    table_records.append(
        {
            "dataset": dataset,
            "model": model,
            "family": family,
            "attack_backend": str(group.attack_backend),
            "epsilon": PRIMARY_EPSILON,
            "reference_clusters": REFERENCE_CLUSTERS,
            "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
            "prediction_flip_rate": float(flip.observed),
            "prediction_flip_ci_lower": float(flip.ci_lower),
            "prediction_flip_ci_upper": float(flip.ci_upper),
            "clean_probability_drop_mean": float(probability.observed),
            "clean_probability_drop_ci_lower": float(probability.ci_lower),
            "clean_probability_drop_ci_upper": float(probability.ci_upper),
            "clean_accuracy": float(accuracy.clean_observed),
            "adversarial_accuracy": float(accuracy.adversarial_observed),
            "accuracy_drop": float(accuracy.observed),
            "accuracy_drop_ci_lower": float(accuracy.ci_lower),
            "accuracy_drop_ci_upper": float(accuracy.ci_upper),
            "clean_f1_macro": float(macro_f1.clean_observed),
            "adversarial_f1_macro": float(macro_f1.adversarial_observed),
            "f1_macro_drop": float(macro_f1.observed),
            "f1_macro_drop_ci_lower": float(macro_f1.ci_lower),
            "f1_macro_drop_ci_upper": float(macro_f1.ci_upper),
            "shap_instance_spearman": float(shap.observed),
            "shap_spearman_ci_lower": float(shap.ci_lower),
            "shap_spearman_ci_upper": float(shap.ci_upper),
            "lime_instance_spearman": float(lime.observed),
            "lime_spearman_ci_lower": float(lime.ci_lower),
            "lime_spearman_ci_upper": float(lime.ci_upper),
            "shap_minus_lime": float(contrast.observed),
            "difference_ci_lower": float(contrast.ci_lower),
            "difference_ci_upper": float(contrast.ci_upper),
            "difference_ci_excludes_zero": bool(
                contrast.ci_excludes_zero
            ),
            "favored_method": favored_method,
            "lime_undefined_input_values": int(lime.undefined_input_rows),
            "paired_finite_input_rows": int(
                contrast.paired_finite_input_rows
            ),
        }
    )
expected_table = pd.DataFrame(table_records).sort_values(
    ["dataset", "model"], ignore_index=True
)

direction_records = []
for keys, frame in sources["method_contrasts"].groupby(
    ["dataset", "epsilon", "stratum"], sort=True
):
    dataset, epsilon, stratum = keys
    counts = frame["direction"].value_counts().to_dict()
    direction_records.append(
        {
            "dataset": dataset,
            "epsilon": float(epsilon),
            "stratum": stratum,
            "comparisons": int(len(frame)),
            "shap_more_robust": int(counts.get("SHAP_more_robust", 0)),
            "lime_more_robust": int(counts.get("LIME_more_robust", 0)),
            "inconclusive": int(counts.get("inconclusive", 0)),
        }
    )
expected_counts = pd.DataFrame(direction_records)

expected_frames = {
    "table_14": expected_table,
    **sources,
    "direction_counts": expected_counts,
}
row_counts = {
    "table_14": 18,
    "all_attack": 810,
    "all_instance": 972,
    "method_contrasts": 486,
    "attack_epsilon": 270,
    "instance_epsilon": 324,
    "global": 972,
    "direction_counts": 18,
}

artifact_records = []
maximum_numeric_difference = 0.0
for name, expected in expected_frames.items():
    actual = reported[name]
    difference = frame_difference(actual, expected)
    maximum_numeric_difference = max(maximum_numeric_difference, difference)
    assert difference <= TOLERANCE, name
    assert len(actual) == row_counts[name]
    artifact_records.append(
        {
            "artifact": REPORTING_PATHS[name].name,
            "artifact_type": "csv",
            "rows": len(actual),
            "sha256": file_sha256(REPORTING_PATHS[name]),
            "maximum_numeric_difference": difference,
            "status": "passed",
        }
    )

for name, details in manifest["reporting_artifacts"].items():
    assert int(details["rows"]) == row_counts[name]
    assert details["sha256"] == EXPECTED_REPORTING_HASHES[name]
for name, details in manifest["source_artifacts"].items():
    assert details["sha256"] == file_sha256(PROJECT_ROOT / details["path"])
assert manifest["primary_spearman_direction_counts"] == {
    "LIME": 12,
    "SHAP": 4,
    "inconclusive": 2,
}
artifact_records.append(
    {
        "artifact": REPORTING_PATHS["manifest"].name,
        "artifact_type": "json",
        "rows": 1,
        "sha256": file_sha256(REPORTING_PATHS["manifest"]),
        "maximum_numeric_difference": 0.0,
        "status": "passed",
    }
)

audit_frame = pd.DataFrame(artifact_records)
assert len(audit_frame) == 9
audit_payload = audit_frame.to_csv(
    index=False,
    lineterminator="\n",
    float_format="%.17g",
).encode("utf-8")
audit_status = save_or_verify(AUDIT_CSV_PATH, audit_payload)

elapsed_seconds = time.perf_counter() - start
summary_core = {
    "analysis": "rq5_final_reporting_deep_audit",
    "schema_version": 1,
    "status": "passed",
    "audited_artifacts": 9,
    "passed_artifacts": 9,
    "failed_artifacts": 0,
    "table_14_rows": 18,
    "all_attack_rows": 810,
    "all_instance_rows": 972,
    "method_contrast_rows": 486,
    "attack_epsilon_rows": 270,
    "instance_epsilon_rows": 324,
    "global_rows": 972,
    "direction_count_rows": 18,
    "primary_spearman_direction_counts": manifest[
        "primary_spearman_direction_counts"
    ],
    "maximum_numeric_difference": maximum_numeric_difference,
    "numeric_tolerance": TOLERANCE,
    "reporting_manifest_sha256": file_sha256(REPORTING_PATHS["manifest"]),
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
temporary_files = list(REPORTING_ROOT.rglob("*.tmp"))

print("\nRQ5 NIHAI RAPORLAMA PAKETI DERIN BUTUNLUK DENETIMI")
print("Denetlenen artifact:", 9)
print("Gecen artifact:", 9)
print("Basarisiz artifact:", 0)
print("Ana Table 14 satiri:", 18)
print("Tum saldiri CI satiri:", 810)
print("Tum instance CI satiri:", 972)
print("Paired yontem kontrasti:", 486)
print("Saldiri epsilon kontrasti:", 270)
print("Instance epsilon kontrasti:", 324)
print("Global betimsel satir:", 972)
print("Yontem yon sayimi satiri:", 18)
print(
    "Ana Spearman yon dagilimi:",
    manifest["primary_spearman_direction_counts"],
)
print("Maksimum sayisal fark:", maximum_numeric_difference)
print("Denetim suresi (saniye):", round(elapsed_seconds, 3))
print("Audit CSV durumu:", audit_status)
print("Audit ozet durumu:", summary_status)
print("Audit CSV SHA256:", file_sha256(AUDIT_CSV_PATH))
print("Audit ozet SHA256:", file_sha256(AUDIT_SUMMARY_PATH))
print("Gecici dosya:", len(temporary_files))
print("\n", audit_frame.to_string(index=False), sep="")
print(
    "\nRQ5 Table 14 ve supplementary raporlama tablolari dogrulanmis "
    "bootstrap kaynaklarindan yeniden uretilerek basariyla dogrulandi."
)
