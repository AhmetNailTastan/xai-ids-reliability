from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT_ROOT / "revision_runs" / "xai_full_v1"
SYNTHESIS_ROOT = RUN_ROOT / "final_synthesis_v1"
RESULTS_ROOT = SYNTHESIS_ROOT / "results"
REPORTING_ROOT = SYNTHESIS_ROOT / "reporting_v1"
FIGURE_ROOT = REPORTING_ROOT / "figures"
AUDIT_ROOT = FIGURE_ROOT / "audit"

TABLE_12_PATH = RESULTS_ROOT / "table_12_statistical_tests.csv"
TABLE_13_PATH = RESULTS_ROOT / "table_13_xai_score.csv"
COMPONENTS_PATH = (
    RESULTS_ROOT / "supplementary_table_13_xai_score_components.csv"
)
RESULTS_MANIFEST_PATH = RESULTS_ROOT / "final_synthesis_results_manifest.json"
RESULTS_AUDIT_PATH = (
    SYNTHESIS_ROOT / "audit" / "final_synthesis_deep_audit_summary.json"
)

FIGURE_PATHS = {
    "paired_effect_sizes": FIGURE_ROOT / "table_12_paired_effect_sizes.png",
    "xai_score_ranking": FIGURE_ROOT / "table_13_xai_score_ranking.png",
    "xai_score_components": FIGURE_ROOT / "table_13_xai_score_components.png",
}
FIGURE_MANIFEST_PATH = FIGURE_ROOT / "final_synthesis_figure_manifest.json"
AUDIT_CSV_PATH = AUDIT_ROOT / "final_synthesis_figure_deep_audit.csv"
AUDIT_SUMMARY_PATH = (
    AUDIT_ROOT / "final_synthesis_figure_deep_audit_summary.json"
)

SOURCE_PATHS = {
    "table_12": TABLE_12_PATH,
    "table_13": TABLE_13_PATH,
    "components": COMPONENTS_PATH,
    "results_manifest": RESULTS_MANIFEST_PATH,
    "results_audit": RESULTS_AUDIT_PATH,
}
EXPECTED_SOURCE_HASHES = {
    "table_12": "0b1cf558c44ac3282c8f482cbb56aceab88fdd548662403848068bfce1e4eff0",
    "table_13": "30fe3bb19313f1f515b255904bbb5c4cd0c0dc40e689c82303eb29901d2f53ec",
    "components": "b650c6200660e32458e026a39c1bd727cad37924f9c37c3a630b83aa61635a55",
    "results_manifest": "01374ad9858bf6547531be190dd1c71ff3e6e4fb3d9da611faf11bdb6544aba5",
    "results_audit": "96df40fd0aeb8865596fe5d28da43b2ac62b29086430c904caabbeb0607cfa6d",
}
EXPECTED_FIGURE_HASHES = {
    "paired_effect_sizes": "e8e55413d8250638f337e68d2a7958f1eb542e662bb740c5f17f52ebe76e7c4b",
    "xai_score_ranking": "38562b31e38e56567075c1d8c0b4fa3763238fab2897c13e01a1b7f973d7dcf7",
    "xai_score_components": "824c469fbd87435d710921154b8ad0b4f9e9742d7735d09f7a7108697b66dbea",
}
EXPECTED_FIGURE_MANIFEST_SHA256 = (
    "ad6b3334a69c3dd418837b09c0842c9bfb062cb78a3e432820d73be9b7fab94a"
)
EXPECTED_FIGURE_MANIFEST_SEMANTIC_SHA256 = (
    "4effd2246d9e0c054ee52db096600781348e2d8dc468cfbb10d0fc5858116dec"
)

DATASETS = ["cicids2017", "edgeiiot"]
MODELS = ["CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB"]
CONTRIBUTION_COLUMNS = [
    "perturbation_contribution",
    "model_variation_contribution",
    "fidelity_contribution",
    "runtime_contribution",
]
COMMON_NUMERIC_COLUMNS = [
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


def image_metadata(path: Path) -> dict:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        width, height = image.size
    nonwhite = np.any(rgb < 250, axis=2)
    return {
        "width": int(width),
        "height": int(height),
        "nonwhite_fraction": float(nonwhite.mean()),
        "sha256": file_sha256(path),
    }


def maximum_difference(first, second) -> float:
    first_values = np.asarray(first, dtype=np.float64)
    second_values = np.asarray(second, dtype=np.float64)
    assert first_values.shape == second_values.shape
    assert np.array_equal(np.isnan(first_values), np.isnan(second_values))
    finite = np.isfinite(first_values) & np.isfinite(second_values)
    if not finite.any():
        return 0.0
    return float(np.max(np.abs(first_values[finite] - second_values[finite])))


start = time.perf_counter()
required_paths = [
    *SOURCE_PATHS.values(),
    *FIGURE_PATHS.values(),
    FIGURE_MANIFEST_PATH,
]
missing_paths = [str(path) for path in required_paths if not path.exists()]
print("Eksik final sekil/audit kaynagi:", missing_paths)
assert not missing_paths

source_hash_mismatches = {
    name: {"expected": EXPECTED_SOURCE_HASHES[name], "actual": file_sha256(path)}
    for name, path in SOURCE_PATHS.items()
    if file_sha256(path) != EXPECTED_SOURCE_HASHES[name]
}
figure_hash_mismatches = {
    name: {"expected": EXPECTED_FIGURE_HASHES[name], "actual": file_sha256(path)}
    for name, path in FIGURE_PATHS.items()
    if file_sha256(path) != EXPECTED_FIGURE_HASHES[name]
}
print("Final sekil kaynak hash uyusmazligi:", source_hash_mismatches)
print("Final sekil artifact hash uyusmazligi:", figure_hash_mismatches)
assert not source_hash_mismatches
assert not figure_hash_mismatches
assert file_sha256(FIGURE_MANIFEST_PATH) == EXPECTED_FIGURE_MANIFEST_SHA256
assert load_json(RESULTS_AUDIT_PATH)["status"] == "passed"

manifest = load_json(FIGURE_MANIFEST_PATH)
manifest_core = dict(manifest)
manifest_semantic_hash = manifest_core.pop("figure_manifest_sha256")
assert manifest_semantic_hash == EXPECTED_FIGURE_MANIFEST_SEMANTIC_SHA256
assert canonical_json_sha256(manifest_core) == manifest_semantic_hash
assert manifest["status"] == "complete"
assert manifest["figure_count"] == 3

for name, details in manifest["source_artifacts"].items():
    source_path = PROJECT_ROOT / details["path"]
    assert source_path == SOURCE_PATHS[name]
    assert details["sha256"] == file_sha256(source_path)

table_12 = pd.read_csv(TABLE_12_PATH)
table_13 = pd.read_csv(TABLE_13_PATH)
components = pd.read_csv(COMPONENTS_PATH)
assert len(table_12) == 18
assert len(table_13) == 18
assert len(components) == 18
assert set(zip(table_12["dataset"], table_12["model"], strict=True)) == {
    (dataset, model) for dataset in DATASETS for model in MODELS
}

direction_counts = table_12["direction"].value_counts().to_dict()
assert direction_counts == {"SHAP_higher": 17, "LIME_higher": 1}
assert manifest["table_12_direction_counts"] == direction_counts
assert np.isfinite(table_12["cohens_dz"].to_numpy(dtype=np.float64)).all()
assert (
    table_12.loc[table_12["direction"].eq("SHAP_higher"), "cohens_dz"] > 0
).all()
assert (
    table_12.loc[table_12["direction"].eq("LIME_higher"), "cohens_dz"] < 0
).all()

keys = ["dataset", "model", "family"]
merged = table_13.merge(
    components,
    on=keys,
    how="inner",
    validate="one_to_one",
    suffixes=("_table", "_components"),
)
assert len(merged) == 18

maximum_numeric_difference = 0.0
for column in COMMON_NUMERIC_COLUMNS:
    difference = maximum_difference(
        merged[f"{column}_table"],
        merged[f"{column}_components"],
    )
    maximum_numeric_difference = max(maximum_numeric_difference, difference)

component_sum = components[CONTRIBUTION_COLUMNS].sum(axis=1).to_numpy(
    dtype=np.float64
)
score_sum_difference = maximum_difference(component_sum, components["xai_score"])
maximum_numeric_difference = max(
    maximum_numeric_difference,
    score_sum_difference,
)

expected_ranking = (
    components.sort_values(
        ["xai_score", "dataset", "model"],
        ascending=[False, True, True],
        kind="mergesort",
    )[["dataset", "model"]]
    .reset_index(drop=True)
)
observed_ranking = (
    table_13.sort_values("global_rank")[["dataset", "model"]]
    .reset_index(drop=True)
)
assert expected_ranking.equals(observed_ranking)
assert np.array_equal(
    table_13.sort_values("global_rank")["global_rank"].to_numpy(dtype=np.int64),
    np.arange(1, 19, dtype=np.int64),
)

leader = table_13.sort_values("global_rank").iloc[0]
assert str(leader["dataset"]) == "edgeiiot"
assert str(leader["model"]) == "XGB"
assert manifest["xai_score_leader"]["dataset"] == str(leader["dataset"])
assert manifest["xai_score_leader"]["model"] == str(leader["model"])
leader_difference = abs(
    float(manifest["xai_score_leader"]["score"]) - float(leader["xai_score"])
)
maximum_numeric_difference = max(maximum_numeric_difference, leader_difference)
assert maximum_numeric_difference <= TOLERANCE

artifact_records = []
for name, path in FIGURE_PATHS.items():
    metadata = image_metadata(path)
    expected = manifest["figures"][name]
    assert expected["path"] == relative_path(path)
    assert int(expected["width"]) == metadata["width"]
    assert int(expected["height"]) == metadata["height"]
    assert expected["sha256"] == metadata["sha256"]
    pixel_difference = abs(
        float(expected["nonwhite_fraction"])
        - metadata["nonwhite_fraction"]
    )
    assert pixel_difference == 0.0
    assert metadata["width"] >= 3000
    assert metadata["height"] >= 1700
    assert metadata["nonwhite_fraction"] >= 0.02
    artifact_records.append(
        {
            "artifact": path.name,
            "artifact_type": "png",
            "width": metadata["width"],
            "height": metadata["height"],
            "nonwhite_fraction": metadata["nonwhite_fraction"],
            "sha256": metadata["sha256"],
            "maximum_numeric_difference": maximum_numeric_difference,
            "status": "passed",
        }
    )

artifact_records.append(
    {
        "artifact": FIGURE_MANIFEST_PATH.name,
        "artifact_type": "json",
        "width": np.nan,
        "height": np.nan,
        "nonwhite_fraction": np.nan,
        "sha256": file_sha256(FIGURE_MANIFEST_PATH),
        "maximum_numeric_difference": maximum_numeric_difference,
        "status": "passed",
    }
)
audit_frame = pd.DataFrame(artifact_records)
assert len(audit_frame) == 4

audit_payload = audit_frame.to_csv(
    index=False,
    lineterminator="\n",
    float_format="%.17g",
).encode("utf-8")
audit_status = save_or_verify(AUDIT_CSV_PATH, audit_payload)

elapsed_seconds = time.perf_counter() - start
summary_core = {
    "analysis": "final_synthesis_figure_deep_audit",
    "schema_version": 1,
    "status": "passed",
    "audited_artifacts": 4,
    "passed_artifacts": 4,
    "failed_artifacts": 0,
    "audited_figures": 3,
    "source_artifacts": 5,
    "table_12_effect_values": 18,
    "table_12_direction_counts": direction_counts,
    "table_13_ranking_values": 18,
    "table_13_component_values": 72,
    "top_xai_score_group": {
        "dataset": str(leader["dataset"]),
        "model": str(leader["model"]),
    },
    "maximum_numeric_difference": maximum_numeric_difference,
    "numeric_tolerance": TOLERANCE,
    "figure_manifest_sha256": file_sha256(FIGURE_MANIFEST_PATH),
    "audit_csv": {
        "path": relative_path(AUDIT_CSV_PATH),
        "sha256": file_sha256(AUDIT_CSV_PATH),
    },
}
summary_core["audit_summary_sha256"] = canonical_json_sha256(summary_core)
summary_payload = (
    json.dumps(summary_core, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
).encode("utf-8")
summary_status = save_or_verify(AUDIT_SUMMARY_PATH, summary_payload)
temporary_files = list(FIGURE_ROOT.rglob("*.tmp"))

print("\nFINAL TABLE 12/13 SEKIL PAKETI DERIN BUTUNLUK DENETIMI")
print("Denetlenen artifact:", 4)
print("Gecen artifact:", 4)
print("Basarisiz artifact:", 0)
print("Denetlenen sekil:", 3)
print("Kaynak artifact:", 5)
print("Table 12 etki/yon degeri:", "18 / 18")
print("Table 13 siralama degeri:", 18)
print("Table 13 bilesen katkisi:", 72)
print("Table 12 yon dagilimi:", direction_counts)
print("XAI-Score lideri:", f"{leader['dataset']} {leader['model']}")
print("Maksimum sayisal fark:", maximum_numeric_difference)
print("Denetim suresi (saniye):", round(elapsed_seconds, 3))
print("Audit CSV durumu:", audit_status)
print("Audit ozet durumu:", summary_status)
print("Audit CSV SHA256:", file_sha256(AUDIT_CSV_PATH))
print("Audit ozet SHA256:", file_sha256(AUDIT_SUMMARY_PATH))
print("Gecici dosya:", len(temporary_files))
print("\n", audit_frame.to_string(index=False), sep="")
print(
    "\nFinal Table 12/13 sekil paketindeki uc gorsel; manifest, piksel, "
    "boyut, etki yonleri, XAI-Score siralamasi, bilesen toplamlari ve "
    "SHA256 duzeyinde basariyla dogrulandi."
)
