from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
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

TABLE_14_PATH = REPORTING_ROOT / "table_14_rq5_adversarial_xai.csv"
ATTACK_PATH = REPORTING_ROOT / "supplementary_rq5_all_attack_metrics.csv"
INSTANCE_PATH = REPORTING_ROOT / "supplementary_rq5_all_instance_metrics.csv"
METHOD_PATH = REPORTING_ROOT / "supplementary_rq5_method_contrasts.csv"
REPORTING_MANIFEST_PATH = REPORTING_ROOT / "rq5_reporting_manifest.json"
REPORTING_AUDIT_PATH = (
    REPORTING_ROOT / "audit" / "rq5_reporting_deep_audit_summary.json"
)

ATTACK_FIGURE_PATH = FIGURE_ROOT / "rq5_attack_impact_curves.png"
ROBUSTNESS_FIGURE_PATH = (
    FIGURE_ROOT / "rq5_explanation_robustness_curves.png"
)
FOREST_FIGURE_PATH = FIGURE_ROOT / "rq5_shap_minus_lime_forest.png"
FIGURE_MANIFEST_PATH = FIGURE_ROOT / "rq5_figure_manifest.json"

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

DATASETS = ["cicids2017", "edgeiiot"]
DATASET_LABELS = {
    "cicids2017": "CIC-IDS-2017",
    "edgeiiot": "Edge-IIoTset",
}
MODELS = ["CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB"]
MODEL_COLORS = {
    "CB": "#0072B2",
    "DNN": "#D55E00",
    "DT": "#009E73",
    "ET": "#CC79A7",
    "LGBM": "#E69F00",
    "LR": "#56B4E9",
    "LSTM": "#8C564B",
    "RF": "#4D4D4D",
    "XGB": "#6A3D9A",
}
MODEL_MARKERS = {
    "CB": "o",
    "DNN": "s",
    "DT": "^",
    "ET": "D",
    "LGBM": "P",
    "LR": "X",
    "LSTM": "v",
    "RF": "<",
    "XGB": ">",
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


def save_or_verify_figure(figure: plt.Figure, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        figure.savefig(
            temporary,
            format="png",
            dpi=300,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.08,
        )
        if path.exists():
            assert temporary.read_bytes() == path.read_bytes(), (
                f"Existing figure differs: {path}"
            )
            return "loaded"
        os.replace(temporary, path)
        return "saved"
    finally:
        if temporary.exists():
            temporary.unlink()


def save_or_verify_json(path: Path, payload: dict) -> str:
    encoded = (
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True)
        + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == encoded, f"Existing artifact differs: {path}"
        return "loaded"
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        temporary.write_bytes(encoded)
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


def style_axis(axis: plt.Axes) -> None:
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.8)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(0.8)


start = time.perf_counter()
missing_paths = [str(path) for path in SOURCE_PATHS.values() if not path.exists()]
print("Eksik sekil kaynagi:", missing_paths)
assert not missing_paths

actual_source_hashes = {
    name: file_sha256(path) for name, path in SOURCE_PATHS.items()
}
hash_mismatches = {
    name: {"expected": EXPECTED_SOURCE_HASHES[name], "actual": actual}
    for name, actual in actual_source_hashes.items()
    if actual != EXPECTED_SOURCE_HASHES[name]
}
print("Sekil kaynak hash uyusmazligi:", hash_mismatches)
assert not hash_mismatches
assert load_json(REPORTING_MANIFEST_PATH)["status"] == "complete"
assert load_json(REPORTING_AUDIT_PATH)["status"] == "passed"

table_14 = pd.read_csv(TABLE_14_PATH)
attack = pd.read_csv(ATTACK_PATH)
instance = pd.read_csv(INSTANCE_PATH)
method = pd.read_csv(METHOD_PATH)
assert len(table_14) == 18
assert len(attack) == 810
assert len(instance) == 972
assert len(method) == 486

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.titlesize": 15,
        "axes.unicode_minus": True,
    }
)

primary_attack = attack.loc[
    attack["stratum"].eq("all_reference_instances")
    & attack["metric"].isin(["prediction_flip_rate", "f1_macro_drop"])
].copy()
figure, axes = plt.subplots(2, 2, figsize=(11.4, 7.4), sharex=True)
metric_specs = [
    ("prediction_flip_rate", "Prediction flip rate"),
    ("f1_macro_drop", "Macro-F1 drop"),
]
for column, dataset in enumerate(DATASETS):
    for row_index, (metric_name, y_label) in enumerate(metric_specs):
        axis = axes[row_index, column]
        panel = primary_attack.loc[
            primary_attack["dataset"].eq(dataset)
            & primary_attack["metric"].eq(metric_name)
        ]
        for model in MODELS:
            values = panel.loc[panel["model"].eq(model)].sort_values("epsilon")
            assert len(values) == 3
            x_values = values["epsilon"].to_numpy(dtype=np.float64) * 100.0
            observed = values["observed"].to_numpy(dtype=np.float64)
            lower = values["ci_lower"].to_numpy(dtype=np.float64)
            upper = values["ci_upper"].to_numpy(dtype=np.float64)
            axis.fill_between(
                x_values,
                lower,
                upper,
                color=MODEL_COLORS[model],
                alpha=0.07,
                linewidth=0,
            )
            axis.plot(
                x_values,
                observed,
                color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model],
                linewidth=1.45,
                markersize=4.2,
                label=model,
            )
        axis.set_title(DATASET_LABELS[dataset] if row_index == 0 else "")
        axis.set_ylabel(y_label if column == 0 else "")
        axis.set_xticks([1, 5, 10])
        axis.set_ylim(-0.06, 1.03)
        style_axis(axis)
for axis in axes[-1, :]:
    axis.set_xlabel("Attack epsilon (%)")
figure.suptitle("RQ5 adversarial attack impact across perturbation budgets", y=0.985)
handles, labels = axes[0, 0].get_legend_handles_labels()
figure.legend(
    handles,
    labels,
    loc="lower center",
    ncol=9,
    frameon=False,
    bbox_to_anchor=(0.5, 0.005),
)
figure.tight_layout(rect=(0, 0.075, 1, 0.95))
attack_figure_status = save_or_verify_figure(figure, ATTACK_FIGURE_PATH)
plt.close(figure)

primary_instance = instance.loc[
    instance["stratum"].eq("all_reference_instances")
    & instance["metric"].eq("instance_spearman")
].copy()
figure, axes = plt.subplots(2, 2, figsize=(11.4, 7.4), sharex=True, sharey=True)
for row_index, dataset in enumerate(DATASETS):
    for column, method_name in enumerate(["SHAP", "LIME"]):
        axis = axes[row_index, column]
        panel = primary_instance.loc[
            primary_instance["dataset"].eq(dataset)
            & primary_instance["method"].eq(method_name)
        ]
        for model in MODELS:
            values = panel.loc[panel["model"].eq(model)].sort_values("epsilon")
            assert len(values) == 3
            x_values = values["epsilon"].to_numpy(dtype=np.float64) * 100.0
            observed = values["observed"].to_numpy(dtype=np.float64)
            lower = values["ci_lower"].to_numpy(dtype=np.float64)
            upper = values["ci_upper"].to_numpy(dtype=np.float64)
            axis.fill_between(
                x_values,
                lower,
                upper,
                color=MODEL_COLORS[model],
                alpha=0.07,
                linewidth=0,
            )
            axis.plot(
                x_values,
                observed,
                color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model],
                linewidth=1.45,
                markersize=4.2,
                label=model,
            )
        axis.set_title(f"{DATASET_LABELS[dataset]} | {method_name}")
        axis.set_ylabel(
            "Instance Spearman robustness" if column == 0 else ""
        )
        axis.set_xticks([1, 5, 10])
        axis.set_ylim(0.50, 1.02)
        style_axis(axis)
figure.suptitle("RQ5 explanation robustness under adversarial attack", y=0.985)
figure.supxlabel("Attack epsilon (%)", y=0.066)
handles, labels = axes[0, 0].get_legend_handles_labels()
figure.legend(
    handles,
    labels,
    loc="lower center",
    ncol=9,
    frameon=False,
    bbox_to_anchor=(0.5, 0.005),
)
figure.tight_layout(rect=(0, 0.11, 1, 0.95), w_pad=2.4, h_pad=1.8)
robustness_figure_status = save_or_verify_figure(
    figure, ROBUSTNESS_FIGURE_PATH
)
plt.close(figure)

primary_method = method.loc[
    np.isclose(method["epsilon"], 0.10)
    & method["stratum"].eq("all_reference_instances")
    & method["metric"].eq("instance_spearman")
].copy()
figure, axes = plt.subplots(1, 2, figsize=(11.6, 5.9), sharey=True)
direction_colors = {
    "SHAP_more_robust": "#0072B2",
    "LIME_more_robust": "#D55E00",
    "inconclusive": "#8A8A8A",
}
for column, dataset in enumerate(DATASETS):
    axis = axes[column]
    panel = (
        primary_method.loc[primary_method["dataset"].eq(dataset)]
        .set_index("model")
        .loc[MODELS]
        .reset_index()
    )
    y_positions = np.arange(len(panel))
    observed = panel["observed"].to_numpy(dtype=np.float64)
    lower = panel["ci_lower"].to_numpy(dtype=np.float64)
    upper = panel["ci_upper"].to_numpy(dtype=np.float64)
    colors = [direction_colors[value] for value in panel["direction"]]
    axis.axvline(0.0, color="#222222", linewidth=1.0, linestyle="--", zorder=1)
    for position in range(len(panel)):
        axis.errorbar(
            observed[position],
            y_positions[position],
            xerr=np.array(
                [
                    [observed[position] - lower[position]],
                    [upper[position] - observed[position]],
                ]
            ),
            fmt="o",
            color=colors[position],
            ecolor=colors[position],
            elinewidth=1.5,
            capsize=3,
            markersize=5.5,
            zorder=3,
        )
    axis.set_title(DATASET_LABELS[dataset])
    axis.set_yticks(y_positions, panel["model"])
    axis.set_xlabel("Instance Spearman difference (SHAP - LIME)")
    axis.grid(axis="x", color="#D9D9D9", linewidth=0.7, alpha=0.8)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(0.8)
axes[0].invert_yaxis()
figure.suptitle("Paired explanation robustness difference at epsilon = 10%", y=0.98)
legend_handles = [
    plt.Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor=direction_colors[key],
        markeredgecolor=direction_colors[key],
        markersize=6,
        label=label,
    )
    for key, label in [
        ("SHAP_more_robust", "SHAP more robust"),
        ("LIME_more_robust", "LIME more robust"),
        ("inconclusive", "Inconclusive"),
    ]
]
figure.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 0.005),
)
figure.tight_layout(rect=(0, 0.075, 1, 0.93))
forest_figure_status = save_or_verify_figure(figure, FOREST_FIGURE_PATH)
plt.close(figure)

figure_paths = {
    "attack_impact_curves": ATTACK_FIGURE_PATH,
    "explanation_robustness_curves": ROBUSTNESS_FIGURE_PATH,
    "shap_minus_lime_forest": FOREST_FIGURE_PATH,
}
figure_metadata = {
    name: {
        "path": relative_path(path),
        **image_metadata(path),
    }
    for name, path in figure_paths.items()
}
manifest_core = {
    "analysis": "rq5_adversarial_xai_final_figures",
    "schema_version": 1,
    "status": "complete",
    "figure_count": 3,
    "primary_epsilon": 0.10,
    "primary_stratum": "all_reference_instances",
    "method_direction_counts": table_14["favored_method"].value_counts().to_dict(),
    "source_artifacts": {
        name: {
            "path": relative_path(path),
            "sha256": actual_source_hashes[name],
        }
        for name, path in SOURCE_PATHS.items()
    },
    "figures": figure_metadata,
}
manifest_core["figure_manifest_sha256"] = canonical_json_sha256(manifest_core)
manifest_status = save_or_verify_json(FIGURE_MANIFEST_PATH, manifest_core)

elapsed_seconds = time.perf_counter() - start
temporary_files = list(FIGURE_ROOT.rglob("*.tmp"))
print("\nRQ5 NIHAI SEKIL PAKETI")
print("Sekil sayisi:", 3)
print("Saldiri etki egrileri durumu:", attack_figure_status)
print("Aciklama robustness egrileri durumu:", robustness_figure_status)
print("Paired fark forest durumu:", forest_figure_status)
print("Manifest durumu:", manifest_status)
print(
    "Yontem yon dagilimi:",
    table_14["favored_method"].value_counts().to_dict(),
)
print("Hesaplama suresi (saniye):", round(elapsed_seconds, 3))
for name, metadata in figure_metadata.items():
    print(
        f"{name}: {metadata['width']}x{metadata['height']}, "
        f"degisen piksel={metadata['nonwhite_fraction']:.4f}, "
        f"SHA256={metadata['sha256']}"
    )
print("Sekil manifest SHA256:", file_sha256(FIGURE_MANIFEST_PATH))
print("Gecici dosya:", len(temporary_files))
print(
    "\nRQ5 saldiri etkisi, aciklama robustness egrileri ve paired "
    "SHAP-LIME fark grafigi basariyla kaydedildi."
)
