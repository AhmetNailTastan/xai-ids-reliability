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
RUN_ROOT = PROJECT_ROOT / "revision_runs" / "xai_full_v1"
SYNTHESIS_ROOT = RUN_ROOT / "final_synthesis_v1"
RESULTS_ROOT = SYNTHESIS_ROOT / "results"
REPORTING_ROOT = SYNTHESIS_ROOT / "reporting_v1"
FIGURE_ROOT = REPORTING_ROOT / "figures"

TABLE_12_PATH = RESULTS_ROOT / "table_12_statistical_tests.csv"
TABLE_13_PATH = RESULTS_ROOT / "table_13_xai_score.csv"
COMPONENTS_PATH = RESULTS_ROOT / "supplementary_table_13_xai_score_components.csv"
RESULTS_MANIFEST_PATH = RESULTS_ROOT / "final_synthesis_results_manifest.json"
RESULTS_AUDIT_PATH = (
    SYNTHESIS_ROOT / "audit" / "final_synthesis_deep_audit_summary.json"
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

EFFECT_FIGURE_PATH = FIGURE_ROOT / "table_12_paired_effect_sizes.png"
RANKING_FIGURE_PATH = FIGURE_ROOT / "table_13_xai_score_ranking.png"
COMPONENT_FIGURE_PATH = FIGURE_ROOT / "table_13_xai_score_components.png"
FIGURE_MANIFEST_PATH = FIGURE_ROOT / "final_synthesis_figure_manifest.json"

DATASETS = ["cicids2017", "edgeiiot"]
DATASET_LABELS = {
    "cicids2017": "CIC-IDS-2017",
    "edgeiiot": "Edge-IIoTset",
}
DATASET_COLORS = {
    "cicids2017": "#0072B2",
    "edgeiiot": "#009E73",
}
MODELS = ["CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB"]
DIRECTION_COLORS = {
    "SHAP_higher": "#0072B2",
    "LIME_higher": "#D55E00",
    "not_significant": "#8A8A8A",
}
COMPONENT_SPECS = [
    ("perturbation_contribution", "Perturbation stability", "#0072B2"),
    ("model_variation_contribution", "Model variation", "#009E73"),
    ("fidelity_contribution", "Fidelity", "#D55E00"),
    ("runtime_contribution", "Runtime efficiency", "#E69F00"),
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
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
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


def style_axis(axis: plt.Axes, grid_axis: str = "x") -> None:
    axis.grid(axis=grid_axis, color="#D9D9D9", linewidth=0.7, alpha=0.8)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(0.8)


start = time.perf_counter()
missing_paths = [str(path) for path in SOURCE_PATHS.values() if not path.exists()]
print("Eksik final sekil kaynagi:", missing_paths)
assert not missing_paths

actual_source_hashes = {
    name: file_sha256(path) for name, path in SOURCE_PATHS.items()
}
hash_mismatches = {
    name: {"expected": EXPECTED_SOURCE_HASHES[name], "actual": actual}
    for name, actual in actual_source_hashes.items()
    if actual != EXPECTED_SOURCE_HASHES[name]
}
print("Final sekil kaynak hash uyusmazligi:", hash_mismatches)
assert not hash_mismatches
assert load_json(RESULTS_MANIFEST_PATH)["status"] == "complete"
assert load_json(RESULTS_AUDIT_PATH)["status"] == "passed"

table_12 = pd.read_csv(TABLE_12_PATH)
table_13 = pd.read_csv(TABLE_13_PATH)
components = pd.read_csv(COMPONENTS_PATH)
assert len(table_12) == 18
assert len(table_13) == 18
assert len(components) == 18
assert table_12["direction"].value_counts().to_dict() == {
    "SHAP_higher": 17,
    "LIME_higher": 1,
}
assert table_13.iloc[0]["dataset"] == "edgeiiot"
assert table_13.iloc[0]["model"] == "XGB"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 15,
        "axes.unicode_minus": True,
    }
)

# Table 12 effect sizes.
figure, axes = plt.subplots(1, 2, figsize=(11.6, 5.9), sharey=True, sharex=True)
for column, dataset in enumerate(DATASETS):
    axis = axes[column]
    panel = (
        table_12.loc[table_12["dataset"].eq(dataset)]
        .set_index("model")
        .loc[MODELS]
        .reset_index()
    )
    y_positions = np.arange(len(panel))
    effect_sizes = panel["cohens_dz"].to_numpy(dtype=np.float64)
    colors = [DIRECTION_COLORS[value] for value in panel["direction"]]
    axis.axvline(0.0, color="#222222", linewidth=1.0, linestyle="--")
    for position, effect_size in enumerate(effect_sizes):
        axis.hlines(
            position,
            min(0.0, effect_size),
            max(0.0, effect_size),
            color=colors[position],
            linewidth=1.7,
        )
        axis.scatter(
            effect_size,
            position,
            color=colors[position],
            s=40,
            zorder=3,
        )
    axis.set_title(DATASET_LABELS[dataset])
    axis.set_yticks(y_positions, panel["model"])
    axis.set_xlabel("Paired Cohen's dz (SHAP - LIME)")
    axis.set_xlim(-0.8, 3.2)
    style_axis(axis, grid_axis="x")
axes[0].invert_yaxis()
figure.suptitle("Table 12: paired explanation-stability effect sizes", y=0.98)
legend_handles = [
    plt.Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor=DIRECTION_COLORS[key],
        markeredgecolor=DIRECTION_COLORS[key],
        markersize=6,
        label=label,
    )
    for key, label in [
        ("SHAP_higher", "SHAP higher"),
        ("LIME_higher", "LIME higher"),
    ]
]
figure.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=2,
    frameon=False,
    bbox_to_anchor=(0.5, 0.005),
)
figure.tight_layout(rect=(0, 0.075, 1, 0.93), w_pad=2.2)
effect_status = save_or_verify_figure(figure, EFFECT_FIGURE_PATH)
plt.close(figure)

# Table 13 total-score ranking.
ranking = table_13.sort_values("global_rank", ignore_index=True)
y_positions = np.arange(len(ranking))
labels = [
    f"{DATASET_LABELS[row.dataset]} | {row.model}"
    for row in ranking.itertuples(index=False)
]
colors = [DATASET_COLORS[value] for value in ranking["dataset"]]
figure, axis = plt.subplots(figsize=(10.2, 7.8))
bars = axis.barh(
    y_positions,
    ranking["xai_score"].to_numpy(dtype=np.float64),
    color=colors,
    height=0.68,
)
axis.set_yticks(y_positions, labels)
axis.invert_yaxis()
axis.set_xlim(0.0, 1.0)
axis.set_xlabel("XAI-Score")
axis.set_title("Table 13: SHAP-centered XAI-Score ranking", pad=14)
for bar, score in zip(bars, ranking["xai_score"], strict=True):
    axis.text(
        min(float(score) + 0.012, 0.965),
        bar.get_y() + bar.get_height() / 2.0,
        f"{score:.3f}",
        va="center",
        ha="left",
        fontsize=8.5,
    )
style_axis(axis, grid_axis="x")
legend_handles = [
    plt.Rectangle((0, 0), 1, 1, color=DATASET_COLORS[dataset], label=label)
    for dataset, label in DATASET_LABELS.items()
]
axis.legend(handles=legend_handles, loc="lower right", frameon=False)
figure.tight_layout()
ranking_status = save_or_verify_figure(figure, RANKING_FIGURE_PATH)
plt.close(figure)

# Table 13 weighted component contributions.
component_order = components.merge(
    ranking[["dataset", "model", "global_rank"]],
    on=["dataset", "model"],
    how="inner",
    validate="one_to_one",
    suffixes=("", "_ranking"),
).sort_values("global_rank", ignore_index=True)
figure, axis = plt.subplots(figsize=(11.2, 7.8))
left = np.zeros(len(component_order), dtype=np.float64)
for column, label, color in COMPONENT_SPECS:
    values = component_order[column].to_numpy(dtype=np.float64)
    axis.barh(
        y_positions,
        values,
        left=left,
        height=0.68,
        label=label,
        color=color,
    )
    left += values
axis.set_yticks(y_positions, labels)
axis.invert_yaxis()
axis.set_xlim(0.0, 1.0)
axis.set_xlabel("Weighted contribution to XAI-Score")
axis.set_title("Table 13: composition of the SHAP-centered XAI-Score", pad=14)
for position, score in enumerate(left):
    axis.text(
        min(float(score) + 0.012, 0.965),
        position,
        f"{score:.3f}",
        va="center",
        ha="left",
        fontsize=8.5,
    )
style_axis(axis, grid_axis="x")
axis.legend(loc="lower right", frameon=False, ncol=2)
figure.tight_layout()
component_status = save_or_verify_figure(figure, COMPONENT_FIGURE_PATH)
plt.close(figure)

figure_paths = {
    "paired_effect_sizes": EFFECT_FIGURE_PATH,
    "xai_score_ranking": RANKING_FIGURE_PATH,
    "xai_score_components": COMPONENT_FIGURE_PATH,
}
figure_metadata = {
    name: {"path": relative_path(path), **image_metadata(path)}
    for name, path in figure_paths.items()
}
manifest_core = {
    "analysis": "final_statistical_tests_and_xai_score_figures",
    "schema_version": 1,
    "status": "complete",
    "figure_count": 3,
    "table_12_direction_counts": table_12["direction"].value_counts().to_dict(),
    "xai_score_leader": {
        "dataset": str(table_13.iloc[0]["dataset"]),
        "model": str(table_13.iloc[0]["model"]),
        "score": float(table_13.iloc[0]["xai_score"]),
    },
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
print("\nFINAL TABLE 12/13 SEKIL PAKETI")
print("Sekil sayisi:", 3)
print("Etki buyuklugu durumu:", effect_status)
print("XAI-Score siralama durumu:", ranking_status)
print("XAI-Score bilesen durumu:", component_status)
print("Manifest durumu:", manifest_status)
print(
    "Table 12 yon dagilimi:",
    table_12["direction"].value_counts().to_dict(),
)
print("XAI-Score lideri:", "edgeiiot XGB")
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
    "\nTable 12 etki buyuklukleri ile Table 13 XAI-Score siralamasi "
    "ve bilesen katkilarinin gorselleri basariyla kaydedildi."
)
