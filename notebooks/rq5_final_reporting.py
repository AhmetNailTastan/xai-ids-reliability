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
BOOTSTRAP_ROOT = ANALYSIS_ROOT / "clustered_bootstrap"
RESULTS_ROOT = BOOTSTRAP_ROOT / "results"
REPORTING_ROOT = RQ5_ROOT / "reporting_v1"

ANALYSIS_PROTOCOL_PATH = PROTOCOL_ROOT / "rq5_analysis_protocol.json"
ANALYSIS_REGISTRY_PATH = PROTOCOL_ROOT / "rq5_analysis_input_registry.csv"
BOOTSTRAP_MANIFEST_PATH = RESULTS_ROOT / "bootstrap_manifest.json"
BOOTSTRAP_AUDIT_PATH = (
    BOOTSTRAP_ROOT / "audit" / "rq5_bootstrap_deep_audit_summary.json"
)
ATTACK_SOURCE_PATH = RESULTS_ROOT / "attack_clustered_ci.csv"
INSTANCE_SOURCE_PATH = RESULTS_ROOT / "instance_explanation_clustered_ci.csv"
METHOD_SOURCE_PATH = RESULTS_ROOT / "method_contrast_clustered_ci.csv"
ATTACK_EPSILON_SOURCE_PATH = RESULTS_ROOT / "attack_epsilon_contrast_ci.csv"
INSTANCE_EPSILON_SOURCE_PATH = RESULTS_ROOT / "instance_epsilon_contrast_ci.csv"
GLOBAL_SOURCE_PATH = RESULTS_ROOT / "global_explanation_descriptive.csv"

TABLE_14_PATH = REPORTING_ROOT / "table_14_rq5_adversarial_xai.csv"
ALL_ATTACK_PATH = REPORTING_ROOT / "supplementary_rq5_all_attack_metrics.csv"
ALL_INSTANCE_PATH = REPORTING_ROOT / "supplementary_rq5_all_instance_metrics.csv"
METHOD_CONTRAST_PATH = REPORTING_ROOT / "supplementary_rq5_method_contrasts.csv"
ATTACK_EPSILON_PATH = (
    REPORTING_ROOT / "supplementary_rq5_attack_epsilon_contrasts.csv"
)
INSTANCE_EPSILON_PATH = (
    REPORTING_ROOT / "supplementary_rq5_instance_epsilon_contrasts.csv"
)
GLOBAL_PATH = REPORTING_ROOT / "supplementary_rq5_global_metrics.csv"
DIRECTION_COUNTS_PATH = REPORTING_ROOT / "rq5_method_robustness_counts.csv"
REPORTING_MANIFEST_PATH = REPORTING_ROOT / "rq5_reporting_manifest.json"

EXPECTED_SOURCE_HASHES = {
    "analysis_registry": "ebe6c24ae483e51fe6a7b38a65618e615b208b6434f00f3d9761ced6c18c5ebc",
    "bootstrap_manifest": "142010887eeaf25fafa8c6ce30bb7c551a8f4306635f7a66732239c3004488fe",
    "bootstrap_audit": "baa9bad986cc5d7cefc852f2bd6bb8a5aa02f48c62a15de98649c46aa453d37a",
    "attack": "359da1e20cb2dcf0fdf19496f1e5c85948574173248912f3333e547701efa80f",
    "instance": "86b3eab39c8d1448e69f56820829e5e0feb8c4d66e49d986bf213219bcf6d6bb",
    "method": "1c510759b004ac250a1117f7b1c47e1008c5a01f2935e493da93d143313b1aff",
    "attack_epsilon": "8a18c2b34df579f7607951f22f56ee9dadf27251b0742b0ccf9b425a1e847527",
    "instance_epsilon": "2df9149c53257e5dfe8938adf83167f2bb2da13874b1a108473c66c7ed6200f1",
    "global": "408c2e09d3be5a8e3148784801640cf87c2c892afdacf0672fd12d92dd18b500",
}
SOURCE_PATHS = {
    "analysis_registry": ANALYSIS_REGISTRY_PATH,
    "bootstrap_manifest": BOOTSTRAP_MANIFEST_PATH,
    "bootstrap_audit": BOOTSTRAP_AUDIT_PATH,
    "attack": ATTACK_SOURCE_PATH,
    "instance": INSTANCE_SOURCE_PATH,
    "method": METHOD_SOURCE_PATH,
    "attack_epsilon": ATTACK_EPSILON_SOURCE_PATH,
    "instance_epsilon": INSTANCE_EPSILON_SOURCE_PATH,
    "global": GLOBAL_SOURCE_PATH,
}

PRIMARY_EPSILON = 0.10
PRIMARY_STRATUM = "all_reference_instances"
BOOTSTRAP_REPETITIONS = 10_000
REFERENCE_CLUSTERS = 200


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


def save_or_verify_bytes(path: Path, payload: bytes) -> str:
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


def save_frame(path: Path, frame: pd.DataFrame) -> str:
    payload = frame.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.17g",
    ).encode("utf-8")
    return save_or_verify_bytes(path, payload)


def save_json(path: Path, payload: dict) -> str:
    encoded = (
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True)
        + "\n"
    ).encode("utf-8")
    return save_or_verify_bytes(path, encoded)


start = time.perf_counter()
required_paths = [ANALYSIS_PROTOCOL_PATH, *SOURCE_PATHS.values()]
missing_paths = [str(path) for path in required_paths if not path.exists()]
print("Eksik raporlama kaynagi:", missing_paths)
assert not missing_paths

actual_source_hashes = {
    name: file_sha256(path) for name, path in SOURCE_PATHS.items()
}
hash_mismatches = {
    name: {"expected": EXPECTED_SOURCE_HASHES[name], "actual": actual}
    for name, actual in actual_source_hashes.items()
    if actual != EXPECTED_SOURCE_HASHES[name]
}
print("Kaynak hash uyusmazligi:", hash_mismatches)
assert not hash_mismatches

analysis_protocol = load_json(ANALYSIS_PROTOCOL_PATH)
bootstrap_manifest = load_json(BOOTSTRAP_MANIFEST_PATH)
bootstrap_audit = load_json(BOOTSTRAP_AUDIT_PATH)
assert analysis_protocol["status"] == "locked"
assert bootstrap_manifest["status"] == "complete"
assert bootstrap_audit["status"] == "passed"

registry = pd.read_csv(ANALYSIS_REGISTRY_PATH)
attack_source = pd.read_csv(ATTACK_SOURCE_PATH)
instance_source = pd.read_csv(INSTANCE_SOURCE_PATH)
method_source = pd.read_csv(METHOD_SOURCE_PATH)
attack_epsilon_source = pd.read_csv(ATTACK_EPSILON_SOURCE_PATH)
instance_epsilon_source = pd.read_csv(INSTANCE_EPSILON_SOURCE_PATH)
global_source = pd.read_csv(GLOBAL_SOURCE_PATH)

assert len(registry) == 54
assert len(attack_source) == 810
assert len(instance_source) == 972
assert len(method_source) == 486
assert len(attack_epsilon_source) == 270
assert len(instance_epsilon_source) == 324
assert len(global_source) == 972

primary_attack = attack_source.loc[
    np.isclose(attack_source["epsilon"], PRIMARY_EPSILON)
    & (attack_source["stratum"] == PRIMARY_STRATUM)
].copy()
primary_instance = instance_source.loc[
    np.isclose(instance_source["epsilon"], PRIMARY_EPSILON)
    & (instance_source["stratum"] == PRIMARY_STRATUM)
].copy()
primary_method = method_source.loc[
    np.isclose(method_source["epsilon"], PRIMARY_EPSILON)
    & (method_source["stratum"] == PRIMARY_STRATUM)
].copy()
assert len(primary_attack) == 90
assert len(primary_instance) == 108
assert len(primary_method) == 54

registry_groups = (
    registry.sort_values(["dataset", "model", "epsilon"])
    .groupby(["dataset", "model", "family"], as_index=False)
    .first()
    .sort_values(["dataset", "model"], ignore_index=True)
)
assert len(registry_groups) == 18


def one(frame: pd.DataFrame, **filters) -> pd.Series:
    mask = np.ones(len(frame), dtype=bool)
    for column, value in filters.items():
        mask &= frame[column].eq(value).to_numpy()
    selected = frame.loc[mask]
    assert len(selected) == 1, (filters, len(selected))
    return selected.iloc[0]


main_records = []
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
    main_records.append(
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
            "lime_undefined_input_values": int(
                lime.undefined_input_rows
            ),
            "paired_finite_input_rows": int(
                contrast.paired_finite_input_rows
            ),
        }
    )

table_14 = pd.DataFrame(main_records).sort_values(
    ["dataset", "model"], ignore_index=True
)
assert len(table_14) == 18

direction_records = []
for keys, frame in method_source.groupby(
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
direction_counts = pd.DataFrame(direction_records)
assert len(direction_counts) == 18
assert np.all(direction_counts["comparisons"] == 27)

output_frames = {
    "table_14": (TABLE_14_PATH, table_14),
    "all_attack": (ALL_ATTACK_PATH, attack_source),
    "all_instance": (ALL_INSTANCE_PATH, instance_source),
    "method_contrasts": (METHOD_CONTRAST_PATH, method_source),
    "attack_epsilon": (ATTACK_EPSILON_PATH, attack_epsilon_source),
    "instance_epsilon": (INSTANCE_EPSILON_PATH, instance_epsilon_source),
    "global": (GLOBAL_PATH, global_source),
    "direction_counts": (DIRECTION_COUNTS_PATH, direction_counts),
}
statuses = {
    name: save_frame(path, frame)
    for name, (path, frame) in output_frames.items()
}

primary_direction_counts = table_14["favored_method"].value_counts().to_dict()
manifest_core = {
    "analysis": "rq5_adversarial_xai_final_reporting",
    "schema_version": 1,
    "status": "complete",
    "primary_epsilon": PRIMARY_EPSILON,
    "primary_stratum": PRIMARY_STRATUM,
    "reference_clusters": REFERENCE_CLUSTERS,
    "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
    "table_14_rows": len(table_14),
    "all_attack_rows": len(attack_source),
    "all_instance_rows": len(instance_source),
    "method_contrast_rows": len(method_source),
    "attack_epsilon_rows": len(attack_epsilon_source),
    "instance_epsilon_rows": len(instance_epsilon_source),
    "global_rows": len(global_source),
    "direction_count_rows": len(direction_counts),
    "primary_spearman_direction_counts": primary_direction_counts,
    "source_artifacts": {
        name: {
            "path": relative_path(path),
            "sha256": actual_source_hashes[name],
        }
        for name, path in SOURCE_PATHS.items()
    },
    "reporting_artifacts": {
        name: {
            "path": relative_path(path),
            "rows": len(frame),
            "sha256": file_sha256(path),
        }
        for name, (path, frame) in output_frames.items()
    },
}
manifest_core["reporting_manifest_sha256"] = canonical_json_sha256(
    manifest_core
)
manifest_status = save_json(REPORTING_MANIFEST_PATH, manifest_core)

elapsed_seconds = time.perf_counter() - start
temporary_files = list(REPORTING_ROOT.rglob("*.tmp"))

print("\nRQ5 NIHAI RAPORLAMA PAKETI")
print("Ana Table 14 satiri:", len(table_14))
print("Tum saldiri CI satiri:", len(attack_source))
print("Tum instance CI satiri:", len(instance_source))
print("Paired yontem kontrasti:", len(method_source))
print("Saldiri epsilon kontrasti:", len(attack_epsilon_source))
print("Instance epsilon kontrasti:", len(instance_epsilon_source))
print("Global betimsel satir:", len(global_source))
print("Yontem yon sayimi satiri:", len(direction_counts))
print("Ana Spearman yon dagilimi:", primary_direction_counts)
for name, status in statuses.items():
    print(f"{name} durumu:", status)
print("Manifest durumu:", manifest_status)
print("Hesaplama suresi (saniye):", round(elapsed_seconds, 3))
for name, (path, _) in output_frames.items():
    print(f"{name} SHA256:", file_sha256(path))
print("Manifest SHA256:", file_sha256(REPORTING_MANIFEST_PATH))
print("Gecici dosya:", len(temporary_files))

display_columns = [
    "dataset",
    "model",
    "family",
    "prediction_flip_rate",
    "f1_macro_drop",
    "shap_instance_spearman",
    "lime_instance_spearman",
    "shap_minus_lime",
    "difference_ci_lower",
    "difference_ci_upper",
    "favored_method",
    "lime_undefined_input_values",
]
print("\nNIHAI TABLE 14: EPSILON=0.10 ADVERSARIAL XAI ROBUSTNESS")
print(table_14[display_columns].to_string(index=False))
print(
    "\nRQ5 ana ve supplementary raporlama tablolari basariyla olusturuldu."
)
