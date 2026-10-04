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
RQ5_ROOT = RUN_ROOT / "rq5_adversarial_v1"
SOURCE_PROTOCOL_ROOT = RQ5_ROOT / "protocol"
ANALYSIS_ROOT = RQ5_ROOT / "analysis_v1"
ANALYSIS_PROTOCOL_ROOT = ANALYSIS_ROOT / "protocol"

SOURCE_PROTOCOL_PATH = SOURCE_PROTOCOL_ROOT / "rq5_adversarial_protocol.json"
SOURCE_REGISTRY_PATH = SOURCE_PROTOCOL_ROOT / "rq5_adversarial_input_registry.csv"
SOURCE_DRAW_PATH = SOURCE_PROTOCOL_ROOT / "rq5_reference_cluster_draws.npz"
SOURCE_AUDIT_PATH = RQ5_ROOT / "audit" / "rq5_checkpoint_deep_audit_summary.json"
CLASSICAL_INVENTORY_PATH = (
    RQ5_ROOT / "classical_full_run" / "rq5_classical_checkpoint_inventory.csv"
)
NEURAL_INVENTORY_PATH = (
    RQ5_ROOT / "neural_full_run" / "rq5_neural_checkpoint_inventory.csv"
)

ANALYSIS_REGISTRY_PATH = (
    ANALYSIS_PROTOCOL_ROOT / "rq5_analysis_input_registry.csv"
)
ANALYSIS_PROTOCOL_PATH = (
    ANALYSIS_PROTOCOL_ROOT / "rq5_analysis_protocol.json"
)

EXPECTED_SOURCE_PROTOCOL_SHA256 = (
    "d6ba8bf1e400f34ce8f359e4d0e26ded1fc778de181497f711025294dc101db4"
)
EXPECTED_SOURCE_REGISTRY_SHA256 = (
    "63a30ea3da634c9434d5fbab5757844c6d210327FBA593CA63D6F113B5352887".lower()
)
EXPECTED_DRAW_FILE_SHA256 = (
    "9608fe7135595e27d0b4545859bceb65a248625db86230356191bb086bd595ec"
)
EXPECTED_DRAW_ARRAY_SHA256 = (
    "1ad52958fea38096ecc5378908540a2a23e2acaf5861301923ad0c8d3886d419"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(values: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("utf-8"))
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def canonical_json_sha256(payload: dict) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def relative_path(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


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


protocol_start = time.perf_counter()
required_paths = [
    SOURCE_PROTOCOL_PATH,
    SOURCE_REGISTRY_PATH,
    SOURCE_DRAW_PATH,
    SOURCE_AUDIT_PATH,
    CLASSICAL_INVENTORY_PATH,
    NEURAL_INVENTORY_PATH,
]
missing_paths = [str(path) for path in required_paths if not path.exists()]
print("Eksik RQ5 analiz kaynagi:", missing_paths)
assert not missing_paths

source_protocol = load_json(SOURCE_PROTOCOL_PATH)
source_audit = load_json(SOURCE_AUDIT_PATH)
source_registry = pd.read_csv(SOURCE_REGISTRY_PATH)
inventory = pd.concat(
    [
        pd.read_csv(CLASSICAL_INVENTORY_PATH),
        pd.read_csv(NEURAL_INVENTORY_PATH),
    ],
    ignore_index=True,
).sort_values(["dataset", "model", "epsilon"], ignore_index=True)

assert source_protocol["protocol_sha256"] == EXPECTED_SOURCE_PROTOCOL_SHA256
assert file_sha256(SOURCE_REGISTRY_PATH) == EXPECTED_SOURCE_REGISTRY_SHA256
assert source_audit["status"] == "passed"
assert int(source_audit["passed_checkpoints"]) == 54
assert int(source_audit["attack_rows"]) == 10_800
assert int(source_audit["adversarial_explanations"]) == 21_600
assert len(source_registry) == 18
assert len(inventory) == 54

assert file_sha256(SOURCE_DRAW_PATH) == EXPECTED_DRAW_FILE_SHA256
with np.load(SOURCE_DRAW_PATH, allow_pickle=False) as saved:
    draw_indices = np.asarray(saved["draw_indices"])
    assert draw_indices.shape == (10_000, 200)
    assert draw_indices.dtype == np.int16
assert array_sha256(draw_indices) == EXPECTED_DRAW_ARRAY_SHA256

source_by_group = {
    (str(row.dataset), str(row.model)): row
    for row in source_registry.itertuples(index=False)
}
registry_records = []
hash_mismatches = {}
for row in inventory.itertuples(index=False):
    dataset = str(row.dataset)
    model = str(row.model)
    epsilon = float(row.epsilon)
    source_row = source_by_group[(dataset, model)]
    checkpoint_path = project_path(row.checkpoint_path)
    metadata_path = checkpoint_path.with_name("metadata.json")
    if not checkpoint_path.exists() or not metadata_path.exists():
        raise FileNotFoundError((checkpoint_path, metadata_path))
    checkpoint_hash = file_sha256(checkpoint_path)
    if checkpoint_hash != str(row.checkpoint_sha256):
        hash_mismatches[f"{dataset}:{model}:{epsilon:.2f}"] = {
            "expected": str(row.checkpoint_sha256),
            "actual": checkpoint_hash,
        }
    metadata = load_json(metadata_path)
    assert metadata["status"] == "complete"
    assert metadata["checkpoint_sha256"] == checkpoint_hash
    assert int(metadata["completed_rows"]) == 200
    assert int(metadata["warning_count"]) == 0
    registry_records.append(
        {
            "dataset": dataset,
            "model": model,
            "family": str(row.family),
            "epsilon": epsilon,
            "reference_clusters": int(row.reference_rows),
            "features": int(source_row.features),
            "classes": int(source_row.classes),
            "continuous_features": int(source_row.continuous_features),
            "categorical_features": int(source_row.categorical_features),
            "attack_backend": str(source_row.attack_backend),
            "prediction_changes": int(row.prediction_changes),
            "positive_loss_delta": int(row.positive_loss_delta),
            "undefined_shap_spearman": int(row.undefined_shap_spearman),
            "undefined_lime_spearman": int(row.undefined_lime_spearman),
            "warning_count": int(row.warning_count),
            "checkpoint_path": relative_path(checkpoint_path),
            "checkpoint_sha256": checkpoint_hash,
            "metadata_path": relative_path(metadata_path),
            "metadata_sha256": file_sha256(metadata_path),
        }
    )

print("Checkpoint hash uyusmazligi:", hash_mismatches)
assert not hash_mismatches

analysis_registry = pd.DataFrame(registry_records).sort_values(
    ["dataset", "model", "epsilon"], ignore_index=True
)
registry_payload = analysis_registry.to_csv(
    index=False,
    lineterminator="\n",
    float_format="%.17g",
).encode("utf-8")
registry_status = save_or_verify(ANALYSIS_REGISTRY_PATH, registry_payload)
analysis_registry_sha256 = file_sha256(ANALYSIS_REGISTRY_PATH)

analysis_protocol_core = {
    "analysis": "rq5_adversarial_xai_clustered_bootstrap",
    "schema_version": 1,
    "datasets": ["cicids2017", "edgeiiot"],
    "models": list(source_protocol["models"]),
    "model_dataset_groups": 18,
    "checkpoints": 54,
    "reference_clusters": 200,
    "attack_epsilons": [0.01, 0.05, 0.10],
    "primary_epsilon": 0.10,
    "methods": ["SHAP", "LIME"],
    "comparison_direction": "SHAP_minus_LIME",
    "comparison_interpretation": (
        "positive_values_favor_SHAP_explanation_robustness"
    ),
    "reporting_strata": {
        "all_reference_instances": "all_200_reference_clusters",
        "successful_attacks": "prediction_changed_equals_1",
        "originally_correct_instances": "clean_correct_equals_1",
    },
    "primary_reporting_stratum": "all_reference_instances",
    "attack_metrics": [
        "prediction_flip_rate",
        "clean_predicted_probability_drop_mean",
        "true_label_accuracy_drop",
        "f1_macro_drop",
        "f1_weighted_drop",
    ],
    "instance_explanation_metrics": [
        "instance_spearman",
        "instance_jaccard_at_5",
        "instance_jaccard_at_10",
    ],
    "global_explanation_metrics": [
        "global_spearman",
        "global_jaccard_at_5",
        "global_jaccard_at_10",
    ],
    "global_metric_inference": "descriptive_only",
    "bootstrap": {
        "repetitions": 10_000,
        "unit": "reference_instance_cluster",
        "draw_file_path": relative_path(SOURCE_DRAW_PATH),
        "draw_file_sha256": EXPECTED_DRAW_FILE_SHA256,
        "draw_array_sha256": EXPECTED_DRAW_ARRAY_SHA256,
        "shared_across_all_estimands": True,
        "confidence_interval": "percentile_2.5_97.5",
    },
    "undefined_policy": {
        "single_method": "finite_values_only_with_counts_reported",
        "paired_method_contrast": "pairwise_complete_values_only",
        "empty_stratum_draw": "undefined_excluded_and_counted",
        "constant_vector_policy": source_protocol["metrics"][
            "constant_vector_policy"
        ],
    },
    "epsilon_contrast": {
        "direction": "epsilon_0.10_minus_epsilon_0.01",
        "shared_cluster_draws": True,
    },
    "source_artifacts": {
        "rq5_protocol": {
            "path": relative_path(SOURCE_PROTOCOL_PATH),
            "file_sha256": file_sha256(SOURCE_PROTOCOL_PATH),
            "semantic_sha256": EXPECTED_SOURCE_PROTOCOL_SHA256,
        },
        "rq5_source_registry": {
            "path": relative_path(SOURCE_REGISTRY_PATH),
            "sha256": EXPECTED_SOURCE_REGISTRY_SHA256,
        },
        "rq5_checkpoint_audit": {
            "path": relative_path(SOURCE_AUDIT_PATH),
            "sha256": file_sha256(SOURCE_AUDIT_PATH),
        },
        "classical_inventory": {
            "path": relative_path(CLASSICAL_INVENTORY_PATH),
            "sha256": file_sha256(CLASSICAL_INVENTORY_PATH),
        },
        "neural_inventory": {
            "path": relative_path(NEURAL_INVENTORY_PATH),
            "sha256": file_sha256(NEURAL_INVENTORY_PATH),
        },
    },
    "analysis_input_registry": {
        "path": relative_path(ANALYSIS_REGISTRY_PATH),
        "rows": len(analysis_registry),
        "sha256": analysis_registry_sha256,
    },
}
analysis_protocol_sha256 = canonical_json_sha256(analysis_protocol_core)
analysis_protocol = dict(analysis_protocol_core)
analysis_protocol["analysis_protocol_sha256"] = analysis_protocol_sha256
analysis_protocol["status"] = "locked"
protocol_payload = (
    json.dumps(
        analysis_protocol,
        ensure_ascii=True,
        indent=2,
        sort_keys=True,
    )
    + "\n"
).encode("utf-8")
protocol_status = save_or_verify(ANALYSIS_PROTOCOL_PATH, protocol_payload)

assert len(analysis_registry) == 54
assert int(analysis_registry["reference_clusters"].sum()) == 10_800
assert int(analysis_registry["warning_count"].sum()) == 0
assert set(np.round(analysis_registry["epsilon"], 8)) == {0.01, 0.05, 0.10}
assert not list(RQ5_ROOT.rglob("*.tmp"))

summary = analysis_registry.groupby(
    ["dataset", "model", "family"], as_index=False
).agg(
    checkpoints=("epsilon", "size"),
    reference_clusters=("reference_clusters", "first"),
    prediction_changes=("prediction_changes", "sum"),
    undefined_shap=("undefined_shap_spearman", "sum"),
    undefined_lime=("undefined_lime_spearman", "sum"),
)
try:
    display(summary)
except NameError:
    print(summary.to_string(index=False))

elapsed = time.perf_counter() - protocol_start
print("\nRQ5 CLUSTERED BOOTSTRAP ANALIZ PROTOKOLU KILITLENDI")
print("Protokol durumu:", protocol_status)
print("Registry durumu:", registry_status)
print("Model-dataset grubu:", 18)
print("Checkpoint:", len(analysis_registry))
print("Referans cluster/checkpoint:", 200)
print("Bootstrap tekrar:", 10_000)
print("Raporlama strata:", 3)
print("Ana epsilon:", 0.10)
print("Karsilastirma yonu: SHAP - LIME")
print("Ortak cekilis dosyasi SHA256:", EXPECTED_DRAW_FILE_SHA256)
print("Ortak cekilis dizisi SHA256:", EXPECTED_DRAW_ARRAY_SHA256)
print("Input registry SHA256:", analysis_registry_sha256)
print("Analiz protokol SHA256:", analysis_protocol_sha256)
print("Hazirlama suresi (saniye):", round(elapsed, 3))
print("Gecici dosya:", len(list(RQ5_ROOT.rglob("*.tmp"))))
print(
    "\nRQ5 saldiri ve aciklama robustness sonuclari; ayni 200 referans "
    "cluster ve ayni 10.000 deterministik cekilis uzerinde analiz edilmek "
    "uzere basariyla kilitlendi."
)
