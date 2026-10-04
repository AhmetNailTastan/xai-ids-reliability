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
RQ5_ROOT = (
    PROJECT_ROOT
    / "revision_runs"
    / "xai_full_v1"
    / "rq5_adversarial_v1"
)
REPORTING_ROOT = RQ5_ROOT / "reporting_v1"
FIGURE_ROOT = REPORTING_ROOT / "figures"
AUDIT_ROOT = FIGURE_ROOT / "audit"

TABLE_14_PATH = REPORTING_ROOT / "table_14_rq5_adversarial_xai.csv"
ATTACK_PATH = REPORTING_ROOT / "supplementary_rq5_all_attack_metrics.csv"
INSTANCE_PATH = REPORTING_ROOT / "supplementary_rq5_all_instance_metrics.csv"
METHOD_PATH = REPORTING_ROOT / "supplementary_rq5_method_contrasts.csv"
REPORTING_MANIFEST_PATH = REPORTING_ROOT / "rq5_reporting_manifest.json"
REPORTING_AUDIT_PATH = (
    REPORTING_ROOT / "audit" / "rq5_reporting_deep_audit_summary.json"
)

FIGURE_PATHS = {
    "attack_impact_curves": FIGURE_ROOT / "rq5_attack_impact_curves.png",
    "explanation_robustness_curves": (
        FIGURE_ROOT / "rq5_explanation_robustness_curves.png"
    ),
    "shap_minus_lime_forest": (
        FIGURE_ROOT / "rq5_shap_minus_lime_forest.png"
    ),
}
FIGURE_MANIFEST_PATH = FIGURE_ROOT / "rq5_figure_manifest.json"
AUDIT_CSV_PATH = AUDIT_ROOT / "rq5_figure_deep_audit.csv"
AUDIT_SUMMARY_PATH = AUDIT_ROOT / "rq5_figure_deep_audit_summary.json"

SOURCE_PATHS = {
    "table_14": TABLE_14_PATH,
    "attack_metrics": ATTACK_PATH,
    "instance_metrics": INSTANCE_PATH,
    "method_contrasts": METHOD_PATH,
    "reporting_manifest": REPORTING_MANIFEST_PATH,
    "reporting_audit": REPORTING_AUDIT_PATH,
}
EXPECTED_SOURCE_HASHES = {
    "table_14": "75059b08034695b8f474e397186c20b393ed05453b02043423e656986ee0be21",
    "attack_metrics": "225c58c5a73b804b1a480bd9aac2688d5e8118ebaadf0324a435c1a201a24202",
    "instance_metrics": "2f0fa2cc79b28fa71675c215ef115a462166f79a81082fcb050a4f20f4c7607a",
    "method_contrasts": "b982786510091a9ac54780db31602983f59b5caaa91e0e485bc28b13d398a6b6",
    "reporting_manifest": "2f32b5dbd6795efcba65de27cd2136b2bd4881445ea9b3543c56228a03b2e41b",
    "reporting_audit": "b0e61d2dbee0e7de57be91215c61bb9e8aded075905805bb94bf3866fe3e70a6",
}
EXPECTED_FIGURE_HASHES = {
    "attack_impact_curves": "4b177455a9cbb8dd9798276f02f762596f9e44017f3096ca024dbe84c3c547e7",
    "explanation_robustness_curves": "7002c50f3ce1804c3ceef11576bcff0920edc878dbadf13ef81e62fd5fe30efc",
    "shap_minus_lime_forest": "32e40a7f2cdc8ce4f58e539a625deebe39f4accb96ecff5cb5db6797ddd41cd7",
}
EXPECTED_FIGURE_MANIFEST_SHA256 = (
    "f8c1e88daf4f1a9b63021da6d0c4ed04959b1512afda7194d6fb27ee520f72bf"
)
EXPECTED_FIGURE_MANIFEST_SEMANTIC_SHA256 = (
    "9df55681dbf1b24c602e962b8066029a2b8e1b90b12b22c6f819485c77845f1e"
)

DATASETS = ["cicids2017", "edgeiiot"]
MODELS = ["CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB"]
EPSILONS = [0.01, 0.05, 0.10]
PRIMARY_EPSILON = 0.10
PRIMARY_STRATUM = "all_reference_instances"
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


def one(frame: pd.DataFrame, **filters) -> pd.Series:
    mask = np.ones(len(frame), dtype=bool)
    for column, value in filters.items():
        if isinstance(value, float):
            mask &= np.isclose(
                frame[column].to_numpy(dtype=np.float64), value
            )
        else:
            mask &= frame[column].eq(value).to_numpy()
    selected = frame.loc[mask]
    assert len(selected) == 1, (filters, len(selected))
    return selected.iloc[0]


start = time.perf_counter()
required_paths = [
    *SOURCE_PATHS.values(),
    *FIGURE_PATHS.values(),
    FIGURE_MANIFEST_PATH,
]
missing_paths = [str(path) for path in required_paths if not path.exists()]
print("Eksik sekil/audit kaynagi:", missing_paths)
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
print("Sekil kaynak hash uyusmazligi:", source_hash_mismatches)
print("Sekil artifact hash uyusmazligi:", figure_hash_mismatches)
assert not source_hash_mismatches
assert not figure_hash_mismatches
assert file_sha256(FIGURE_MANIFEST_PATH) == EXPECTED_FIGURE_MANIFEST_SHA256
assert load_json(REPORTING_AUDIT_PATH)["status"] == "passed"

manifest = load_json(FIGURE_MANIFEST_PATH)
manifest_core = dict(manifest)
manifest_semantic_hash = manifest_core.pop("figure_manifest_sha256")
assert manifest_semantic_hash == EXPECTED_FIGURE_MANIFEST_SEMANTIC_SHA256
assert canonical_json_sha256(manifest_core) == manifest_semantic_hash
assert manifest["status"] == "complete"
assert manifest["figure_count"] == 3
assert np.isclose(float(manifest["primary_epsilon"]), PRIMARY_EPSILON)
assert manifest["primary_stratum"] == PRIMARY_STRATUM

for name, details in manifest["source_artifacts"].items():
    source_path = PROJECT_ROOT / details["path"]
    assert source_path == SOURCE_PATHS[name]
    assert details["sha256"] == file_sha256(source_path)

table_14 = pd.read_csv(TABLE_14_PATH)
attack = pd.read_csv(ATTACK_PATH)
instance = pd.read_csv(INSTANCE_PATH)
method = pd.read_csv(METHOD_PATH)
assert len(table_14) == 18
assert len(attack) == 810
assert len(instance) == 972
assert len(method) == 486

attack_plot = attack.loc[
    attack["stratum"].eq(PRIMARY_STRATUM)
    & attack["metric"].isin(["prediction_flip_rate", "f1_macro_drop"])
].copy()
instance_plot = instance.loc[
    instance["stratum"].eq(PRIMARY_STRATUM)
    & instance["metric"].eq("instance_spearman")
].copy()
forest_plot = method.loc[
    np.isclose(method["epsilon"], PRIMARY_EPSILON)
    & method["stratum"].eq(PRIMARY_STRATUM)
    & method["metric"].eq("instance_spearman")
].copy()

assert len(attack_plot) == 108
assert len(instance_plot) == 108
assert len(forest_plot) == 18
assert set(attack_plot["epsilon"]) == set(EPSILONS)
assert set(instance_plot["epsilon"]) == set(EPSILONS)
assert np.isfinite(
    attack_plot[["observed", "ci_lower", "ci_upper"]].to_numpy(dtype=np.float64)
).all()
assert np.isfinite(
    instance_plot[["observed", "ci_lower", "ci_upper"]].to_numpy(dtype=np.float64)
).all()
assert np.isfinite(
    forest_plot[["observed", "ci_lower", "ci_upper"]].to_numpy(dtype=np.float64)
).all()

maximum_numeric_difference = 0.0
direction_mapping = {
    "SHAP_more_robust": "SHAP",
    "LIME_more_robust": "LIME",
    "inconclusive": "inconclusive",
}
for dataset in DATASETS:
    for model in MODELS:
        table_row = one(table_14, dataset=dataset, model=model)
        for metric_name, columns in {
            "prediction_flip_rate": (
                "prediction_flip_rate",
                "prediction_flip_ci_lower",
                "prediction_flip_ci_upper",
            ),
            "f1_macro_drop": (
                "f1_macro_drop",
                "f1_macro_drop_ci_lower",
                "f1_macro_drop_ci_upper",
            ),
        }.items():
            curve_row = one(
                attack_plot,
                dataset=dataset,
                model=model,
                epsilon=PRIMARY_EPSILON,
                metric=metric_name,
            )
            difference = maximum_difference(
                [curve_row.observed, curve_row.ci_lower, curve_row.ci_upper],
                [table_row[column] for column in columns],
            )
            maximum_numeric_difference = max(
                maximum_numeric_difference, difference
            )

        for method_name, columns in {
            "SHAP": (
                "shap_instance_spearman",
                "shap_spearman_ci_lower",
                "shap_spearman_ci_upper",
            ),
            "LIME": (
                "lime_instance_spearman",
                "lime_spearman_ci_lower",
                "lime_spearman_ci_upper",
            ),
        }.items():
            curve_row = one(
                instance_plot,
                dataset=dataset,
                model=model,
                epsilon=PRIMARY_EPSILON,
                method=method_name,
            )
            difference = maximum_difference(
                [curve_row.observed, curve_row.ci_lower, curve_row.ci_upper],
                [table_row[column] for column in columns],
            )
            maximum_numeric_difference = max(
                maximum_numeric_difference, difference
            )

        forest_row = one(forest_plot, dataset=dataset, model=model)
        forest_difference = maximum_difference(
            [forest_row.observed, forest_row.ci_lower, forest_row.ci_upper],
            [
                table_row.shap_minus_lime,
                table_row.difference_ci_lower,
                table_row.difference_ci_upper,
            ],
        )
        maximum_numeric_difference = max(
            maximum_numeric_difference, forest_difference
        )
        assert direction_mapping[str(forest_row.direction)] == str(
            table_row.favored_method
        )

assert maximum_numeric_difference <= TOLERANCE
direction_counts = table_14["favored_method"].value_counts().to_dict()
assert direction_counts == {"LIME": 12, "SHAP": 4, "inconclusive": 2}
assert manifest["method_direction_counts"] == direction_counts

artifact_records = []
for name, path in FIGURE_PATHS.items():
    metadata = image_metadata(path)
    expected = manifest["figures"][name]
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
    "analysis": "rq5_final_figure_deep_audit",
    "schema_version": 1,
    "status": "passed",
    "audited_artifacts": 4,
    "passed_artifacts": 4,
    "failed_artifacts": 0,
    "audited_figures": 3,
    "source_artifacts": 6,
    "attack_curve_rows": 108,
    "attack_curve_numeric_values": 324,
    "explanation_curve_rows": 108,
    "explanation_curve_numeric_values": 324,
    "forest_rows": 18,
    "forest_numeric_values": 54,
    "method_direction_counts": direction_counts,
    "maximum_numeric_difference": maximum_numeric_difference,
    "numeric_tolerance": TOLERANCE,
    "figure_manifest_sha256": file_sha256(FIGURE_MANIFEST_PATH),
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
temporary_files = list(FIGURE_ROOT.rglob("*.tmp"))

print("\nRQ5 NIHAI SEKIL PAKETI DERIN BUTUNLUK DENETIMI")
print("Denetlenen artifact:", 4)
print("Gecen artifact:", 4)
print("Basarisiz artifact:", 0)
print("Denetlenen sekil:", 3)
print("Kaynak artifact:", 6)
print("Saldiri egrisi satiri/degeri:", "108 / 324")
print("Aciklama egrisi satiri/degeri:", "108 / 324")
print("Paired forest satiri/degeri:", "18 / 54")
print("Yontem yon dagilimi:", direction_counts)
print("Maksimum sayisal fark:", maximum_numeric_difference)
print("Denetim suresi (saniye):", round(elapsed_seconds, 3))
print("Audit CSV durumu:", audit_status)
print("Audit ozet durumu:", summary_status)
print("Audit CSV SHA256:", file_sha256(AUDIT_CSV_PATH))
print("Audit ozet SHA256:", file_sha256(AUDIT_SUMMARY_PATH))
print("Gecici dosya:", len(temporary_files))
print("\n", audit_frame.to_string(index=False), sep="")
print(
    "\nRQ5 sekil paketindeki uc gorsel; manifest, piksel, boyut, "
    "ana veri hucreleri ve SHA256 duzeyinde basariyla dogrulandi."
)
