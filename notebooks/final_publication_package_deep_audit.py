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
PACKAGE_ROOT = RUN_ROOT / "publication_package_v1"
INVENTORY_PATH = PACKAGE_ROOT / "publication_artifact_inventory.csv"
README_PATH = PACKAGE_ROOT / "README.md"
PACKAGE_MANIFEST_PATH = PACKAGE_ROOT / "publication_package_manifest.json"
AUDIT_ROOT = PACKAGE_ROOT / "audit"
AUDIT_CSV_PATH = AUDIT_ROOT / "publication_package_deep_audit.csv"
AUDIT_SUMMARY_PATH = AUDIT_ROOT / "publication_package_deep_audit_summary.json"

EXPECTED_INVENTORY_SHA256 = (
    "0932cf6dda9a1312d28ee2b00f4379f48906e402a58ffd28b945c01f8f767499"
)
EXPECTED_README_SHA256 = (
    "332284e17f316e57c5e38b79915d2a8ca7058db33c81cbe73b5a8aaf0d74a88b"
)
EXPECTED_PACKAGE_MANIFEST_SHA256 = (
    "6889f9dca8a67c86c30d5cd1fb1c6fdede55cfa5b4b8855a471c1fa31c6d8b0b"
)
EXPECTED_PACKAGE_MANIFEST_SEMANTIC_SHA256 = (
    "73c1fa357bbe7883ebe6a909b5be1b773d10bd4c149445314a24001659e18508"
)
EXPECTED_KIND_COUNTS = {
    "audit": 11,
    "figure": 15,
    "manifest": 12,
    "table": 8,
}
EXPECTED_SECTION_COUNTS = {
    "final_synthesis": 9,
    "rq1": 7,
    "rq2": 6,
    "rq3": 8,
    "rq4": 8,
    "rq5": 8,
}
EXPECTED_TABLE_ROWS = {
    "tables/table_05_rq3_f1_xai_correlation.csv": 5,
    "tables/table_06_rq1_perturbation_stability.csv": 18,
    "tables/rq2_model_variation_algorithm_summary.csv": 36,
    "tables/rq2_model_variation_clustered_ci.csv": 144,
    "tables/table_10_rq4_fidelity.csv": 18,
    "tables/table_12_statistical_tests.csv": 18,
    "tables/table_13_xai_score.csv": 18,
    "tables/table_14_rq5_adversarial_xai.csv": 18,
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


def audit_passed(payload: dict) -> bool:
    if payload.get("status") == "passed":
        return True
    if payload.get("overall_status") == "passed":
        return True
    failed = payload.get("failed_artifacts", payload.get("failed_groups"))
    passed = payload.get("passed_artifacts", payload.get("passed_groups"))
    return failed == 0 and isinstance(passed, int) and passed > 0


def image_metadata(path: Path) -> dict:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        width, height = image.size
    nonwhite = np.any(rgb < 250, axis=2)
    return {
        "width": int(width),
        "height": int(height),
        "nonwhite_fraction": float(nonwhite.mean()),
    }


start = time.perf_counter()
required_paths = [INVENTORY_PATH, README_PATH, PACKAGE_MANIFEST_PATH]
missing_package_files = [str(path) for path in required_paths if not path.exists()]
print("Eksik final paket kaynagi:", missing_package_files)
assert not missing_package_files

package_hash_mismatches = {}
for name, path, expected in [
    ("inventory", INVENTORY_PATH, EXPECTED_INVENTORY_SHA256),
    ("readme", README_PATH, EXPECTED_README_SHA256),
    ("package_manifest", PACKAGE_MANIFEST_PATH, EXPECTED_PACKAGE_MANIFEST_SHA256),
]:
    actual = file_sha256(path)
    if actual != expected:
        package_hash_mismatches[name] = {"expected": expected, "actual": actual}
print("Paket indeks hash uyusmazligi:", package_hash_mismatches)
assert not package_hash_mismatches

manifest = load_json(PACKAGE_MANIFEST_PATH)
manifest_core = dict(manifest)
manifest_semantic_hash = manifest_core.pop("package_manifest_sha256")
assert manifest_semantic_hash == EXPECTED_PACKAGE_MANIFEST_SEMANTIC_SHA256
assert canonical_json_sha256(manifest_core) == manifest_semantic_hash
assert manifest["status"] == "complete"
assert manifest["artifact_count"] == 46
assert manifest["artifact_kind_counts"] == EXPECTED_KIND_COUNTS
assert manifest["section_counts"] == EXPECTED_SECTION_COUNTS
assert manifest["inventory"]["sha256"] == EXPECTED_INVENTORY_SHA256
assert manifest["readme"]["sha256"] == EXPECTED_README_SHA256

inventory = pd.read_csv(INVENTORY_PATH)
expected_columns = [
    "section",
    "artifact_kind",
    "source_path",
    "package_path",
    "bytes",
    "sha256",
]
assert inventory.columns.tolist() == expected_columns
assert len(inventory) == 46
assert inventory["package_path"].is_unique
assert inventory["source_path"].is_unique
assert inventory["artifact_kind"].value_counts().to_dict() == EXPECTED_KIND_COUNTS
assert inventory["section"].value_counts().to_dict() == EXPECTED_SECTION_COUNTS
assert int(inventory["bytes"].sum()) == int(manifest["total_artifact_bytes"])

manifest_inventory = pd.DataFrame(manifest["artifacts"])[expected_columns]
sort_columns = ["section", "artifact_kind", "package_path"]
inventory_sorted = inventory.sort_values(sort_columns, ignore_index=True)
manifest_sorted = manifest_inventory.sort_values(sort_columns, ignore_index=True)
assert inventory_sorted.equals(manifest_sorted)

records = []
source_hash_mismatches = {}
package_hash_mismatches = {}
source_byte_mismatches = []
total_table_rows = 0
total_figure_pixels = 0
passed_audits = 0
parsed_manifests = 0

for row in inventory_sorted.itertuples(index=False):
    source_path = PROJECT_ROOT / row.source_path
    package_path = PACKAGE_ROOT / row.package_path
    assert source_path.is_file(), source_path
    assert package_path.is_file(), package_path

    source_sha256 = file_sha256(source_path)
    package_sha256 = file_sha256(package_path)
    if source_sha256 != row.sha256:
        source_hash_mismatches[row.source_path] = {
            "expected": row.sha256,
            "actual": source_sha256,
        }
    if package_sha256 != row.sha256:
        package_hash_mismatches[row.package_path] = {
            "expected": row.sha256,
            "actual": package_sha256,
        }
    if source_path.read_bytes() != package_path.read_bytes():
        source_byte_mismatches.append(row.package_path)

    assert source_path.stat().st_size == int(row.bytes)
    assert package_path.stat().st_size == int(row.bytes)

    table_rows = np.nan
    table_columns = np.nan
    width = np.nan
    height = np.nan
    nonwhite_fraction = np.nan
    json_keys = np.nan

    if row.artifact_kind == "table":
        frame = pd.read_csv(package_path)
        table_rows = int(len(frame))
        table_columns = int(len(frame.columns))
        assert table_rows == EXPECTED_TABLE_ROWS[row.package_path]
        assert table_columns > 0
        total_table_rows += table_rows
    elif row.artifact_kind == "figure":
        metadata = image_metadata(package_path)
        width = metadata["width"]
        height = metadata["height"]
        nonwhite_fraction = metadata["nonwhite_fraction"]
        assert width >= 2500
        assert height >= 1200
        assert nonwhite_fraction >= 0.02
        total_figure_pixels += int(width * height)
    elif row.artifact_kind == "audit":
        payload = load_json(package_path)
        json_keys = int(len(payload))
        assert audit_passed(payload), row.package_path
        passed_audits += 1
    elif row.artifact_kind == "manifest":
        payload = load_json(package_path)
        json_keys = int(len(payload))
        assert json_keys > 0
        parsed_manifests += 1
    else:
        raise AssertionError(row.artifact_kind)

    records.append(
        {
            "section": row.section,
            "artifact_kind": row.artifact_kind,
            "package_path": row.package_path,
            "bytes": int(row.bytes),
            "sha256": row.sha256,
            "table_rows": table_rows,
            "table_columns": table_columns,
            "width": width,
            "height": height,
            "nonwhite_fraction": nonwhite_fraction,
            "json_keys": json_keys,
            "source_byte_match": True,
            "status": "passed",
        }
    )

print("Kaynak hash uyusmazligi:", source_hash_mismatches)
print("Paket artifact hash uyusmazligi:", package_hash_mismatches)
print("Kaynak-paket byte uyusmazligi:", source_byte_mismatches)
assert not source_hash_mismatches
assert not package_hash_mismatches
assert not source_byte_mismatches
assert passed_audits == 11
assert parsed_manifests == 12
assert total_table_rows == sum(EXPECTED_TABLE_ROWS.values())

audit_frame = pd.DataFrame(records)
assert len(audit_frame) == 46
assert set(audit_frame["status"]) == {"passed"}
audit_payload = audit_frame.to_csv(
    index=False,
    lineterminator="\n",
    float_format="%.17g",
).encode("utf-8")
audit_status = save_or_verify(AUDIT_CSV_PATH, audit_payload)

elapsed_seconds = time.perf_counter() - start
summary_core = {
    "analysis": "xai_ids_reliability_publication_package_deep_audit_v1",
    "schema_version": 1,
    "status": "passed",
    "audited_artifacts": 46,
    "passed_artifacts": 46,
    "failed_artifacts": 0,
    "audited_tables": 8,
    "audited_figures": 15,
    "audited_source_audits": 11,
    "audited_source_manifests": 12,
    "total_table_rows": total_table_rows,
    "total_figure_pixels": total_figure_pixels,
    "total_artifact_bytes": int(inventory["bytes"].sum()),
    "source_byte_matches": 46,
    "package_manifest_sha256": file_sha256(PACKAGE_MANIFEST_PATH),
    "inventory_sha256": file_sha256(INVENTORY_PATH),
    "readme_sha256": file_sha256(README_PATH),
    "artifact_kind_counts": EXPECTED_KIND_COUNTS,
    "section_counts": EXPECTED_SECTION_COUNTS,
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
temporary_files = list(PACKAGE_ROOT.rglob("*.tmp"))

print("\nFINAL PUBLICATION PACKAGE V1 DERIN BUTUNLUK DENETIMI")
print("Denetlenen artifact:", 46)
print("Gecen artifact:", 46)
print("Basarisiz artifact:", 0)
print("Denetlenen tablo:", 8)
print("Denetlenen sekil:", 15)
print("Denetlenen kaynak audit:", passed_audits)
print("Denetlenen kaynak manifest:", parsed_manifests)
print("Toplam tablo satiri:", total_table_rows)
print("Toplam sekil pikseli:", total_figure_pixels)
print("Kaynak-paket byte eslesmesi:", 46)
print("Toplam paket boyutu (MB):", round(int(inventory["bytes"].sum()) / (1024**2), 2))
print("Denetim suresi (saniye):", round(elapsed_seconds, 3))
print("Audit CSV durumu:", audit_status)
print("Audit ozet durumu:", summary_status)
print("Audit CSV SHA256:", file_sha256(AUDIT_CSV_PATH))
print("Audit ozet SHA256:", file_sha256(AUDIT_SUMMARY_PATH))
print("Gecici dosya:", len(temporary_files))
print(
    "\n",
    audit_frame.groupby(["section", "artifact_kind", "status"]).size(),
    sep="",
)
print(
    "\nPublication Package v1 icindeki 46 artifact; envanter, paket "
    "manifesti ve ozgun revision kaynaklarina kadar byte, SHA256, tablo "
    "yapisi, gorsel pikseli ve audit durumu duzeyinde basariyla dogrulandi."
)
