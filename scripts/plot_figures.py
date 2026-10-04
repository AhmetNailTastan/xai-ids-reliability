from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "results" / "figure_sources"
OUT = ROOT / "generated_figures"

RQ1 = SOURCES / "rq1_all_instance_metrics.csv"
RQ3_VERTEX = SOURCES / "rq3_model_vertex_metrics.csv"
RQ3_TABLE = SOURCES / "rq3_table_05.csv"
RQ4 = SOURCES / "rq4_deletion_curves.csv"
RQ5 = SOURCES / "rq5_all_instance_metrics.csv"

EXPECTED = {
    RQ1: "c2a4db9c83b1140947b0cd329b9fdbb44e25388a7ba373623cc944d7606c27c4",
    RQ3_VERTEX: "6ba0427bbb77af8a1b4476c38fb510bc89b540e15aeff2b79e1194e15b65cd18",
    RQ3_TABLE: "7b15b63a26dea8bbb394752af565f838227f75df7f2ee0dc944f3a204798596d",
    RQ4: "b296b4294e14229f430bedd2cbc824683ba3f1c2687688202565a22ce2c64f3c",
    RQ5: "2f0fa2cc79b28fa71675c215ef115a462166f79a81082fcb050a4f20f4c7607a",
}

DATASETS = ("cicids2017", "edgeiiot")
LABELS = {"cicids2017": "CIC-IDS-2017", "edgeiiot": "Edge-IIoTset"}
MODELS = ("CB", "DNN", "DT", "ET", "LGBM", "LR", "LSTM", "RF", "XGB")
COLORS = {
    "CB": "#0072B2", "DNN": "#D55E00", "DT": "#009E73",
    "ET": "#CC79A7", "LGBM": "#A36B00", "LR": "#267BB2",
    "LSTM": "#8C564B", "RF": "#353535", "XGB": "#6A3D9A",
}
MARKERS = {
    "CB": "o", "DNN": "s", "DT": "^", "ET": "D", "LGBM": "P",
    "LR": "X", "LSTM": "v", "RF": "<", "XGB": ">",
}
STYLES = {
    "CB": "-", "DNN": "--", "DT": "-", "ET": ":", "LGBM": "-.",
    "LR": "--", "LSTM": "-.", "RF": ":", "XGB": "-",
}


def verify_sources() -> None:
    for path, expected in EXPECTED.items():
        assert path.is_file(), path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path


def model_legend(fig: plt.Figure, y: float = 0.025) -> None:
    handles = [
        Line2D([], [], color=COLORS[m], marker=MARKERS[m], linestyle=STYLES[m],
               linewidth=1.1, markersize=4, label=m)
        for m in MODELS
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y),
               ncol=9, frameon=False, fontsize=8.2, columnspacing=0.65,
               handlelength=1.4, handletextpad=0.3)


def setup_axis(ax: plt.Axes, title: str, ylabel: str | None = None) -> None:
    ax.set_title(title, fontsize=8.7, pad=5)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.65)
    for spine in ax.spines.values():
        spine.set_linewidth(0.65)


def export(fig: plt.Figure, number: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"Fig{number}"
    kwargs = {"facecolor": "white", "pad_inches": 0.025}
    fig.savefig(stem.with_suffix(".png"), dpi=300, **kwargs)
    fig.savefig(stem.with_suffix(".pdf"), **kwargs)
    fig.set_dpi(600)
    fig.canvas.draw()
    rgb = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(), "RGB")
    rgb.save(stem.with_suffix(".tif"), compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    with Image.open(stem.with_suffix(".tif")) as image:
        assert image.mode == "RGB"
        assert image.width >= 3700
        assert image.info["dpi"][0] >= 599
    print(f"Fig{number}: {Image.open(stem.with_suffix('.tif')).size}")


def figure_one() -> None:
    data = pd.read_csv(RQ1)
    data = data.loc[(data.feature_space == "model_local_features")
                    & (data.metric == "instance_spearman")]
    assert len(data) == 54
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.1), sharex=True, sharey=True)
    for row, dataset in enumerate(DATASETS):
        for col, method in enumerate(("SHAP", "LIME")):
            ax = axes[row, col]
            panel = data.loc[data.dataset == dataset]
            assert len(panel) == 27
            for model in MODELS:
                group = panel.loc[panel.model == model].sort_values("noise_level")
                assert len(group) == 3
                x = group.noise_level.to_numpy() * 100
                y = group[f"{method.lower()}_mean"].to_numpy()
                low = group[f"{method.lower()}_ci_lower"].to_numpy()
                high = group[f"{method.lower()}_ci_upper"].to_numpy()
                ax.fill_between(x, low, high, color=COLORS[model], alpha=0.075,
                                linewidth=0)
                ax.plot(x, y, color=COLORS[model], marker=MARKERS[model],
                        linestyle=STYLES[model], linewidth=1.05, markersize=3.4)
            label = chr(ord("a") + row * 2 + col)
            setup_axis(ax, f"({label}) {LABELS[dataset]} | {method}",
                       "Instance Spearman" if col == 0 else None)
            ax.set_ylim(0.30, 1.015)
            ax.set_xticks([1, 3, 5])
            if row == 1:
                ax.set_xlabel("Gaussian noise (%)")
    fig.subplots_adjust(left=0.095, right=0.995, top=0.95, bottom=0.15,
                        wspace=0.13, hspace=0.30)
    model_legend(fig, 0.012)
    export(fig, 1)


def figure_two() -> None:
    vertex = pd.read_csv(RQ3_VERTEX)
    vertex = vertex.loc[(vertex.feature_space == "canonical_union")
                        & (vertex.xai_metric == "instance_spearman_mean")]
    table = pd.read_csv(RQ3_TABLE).set_index("scope_name")
    assert len(vertex) == 900
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9))
    for col, dataset in enumerate(DATASETS):
        ax = axes[col]
        panel = vertex.loc[vertex.dataset == dataset]
        assert len(panel) == 450
        for model in MODELS:
            group = panel.loc[panel.model == model]
            assert len(group) == 50
            ax.scatter(group.f1_macro, group.xai_stability_mean,
                       s=8, marker=MARKERS[model], color=COLORS[model],
                       alpha=0.55, linewidths=0, rasterized=True)
            ax.scatter([group.f1_macro.mean()], [group.xai_stability_mean.mean()],
                       s=32, marker=MARKERS[model], color=COLORS[model],
                       edgecolors="black", linewidths=0.55, zorder=4)
        x = panel.f1_macro.to_numpy()
        y = panel.xai_stability_mean.to_numpy()
        no_lr = panel.loc[panel.model != "LR"]
        for subset, color, style in ((panel, "#202020", "--"),
                                     (no_lr, "#8C3A5A", ":")):
            xx = subset.f1_macro.to_numpy()
            yy = subset.xai_stability_mean.to_numpy()
            slope, intercept = np.polyfit(xx, yy, 1)
            line_x = np.linspace(xx.min(), xx.max(), 100)
            ax.plot(line_x, slope * line_x + intercept,
                    color=color, linestyle=style, linewidth=1.2)
        all_r = table.loc[f"{dataset}_all_models"].marginal_pearson_r
        no_lr_r = table.loc[f"{dataset}_without_lr"].marginal_pearson_r
        assert abs(np.corrcoef(x, y)[0, 1] - all_r) < 1e-12
        assert abs(np.corrcoef(no_lr.f1_macro, no_lr.xai_stability_mean)[0, 1] - no_lr_r) < 1e-12
        ax.text(0.02, 0.025, f"Pearson r: all {all_r:.3f}; no LR {no_lr_r:.3f}",
                transform=ax.transAxes, fontsize=7.4, va="bottom")
        setup_axis(ax, f"({chr(ord('a') + col)}) {LABELS[dataset]}",
                   "Model-level SHAP stability" if col == 0 else None)
        ax.set_xlabel("Fold-safe macro-F1")
        ax.set_xlim(x.min() - 0.07 * np.ptp(x), x.max() + 0.09 * np.ptp(x))
        ax.set_ylim(y.min() - 0.07 * np.ptp(y), min(1.01, y.max() + 0.07 * np.ptp(y)))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.89, bottom=0.28, wspace=0.20)
    model_legend(fig, 0.088)
    fig.legend(handles=[
        Line2D([], [], color="#202020", linestyle="--", label="All models"),
        Line2D([], [], color="#8C3A5A", linestyle=":", label="Excluding LR"),
    ], loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2,
        frameon=False, fontsize=8.2)
    export(fig, 2)


def figure_three() -> None:
    data = pd.read_csv(RQ4)
    data = data.loc[(data.metric == "delta_f1_macro")
                    & (data.series.isin(("SHAP_top", "LIME_top")))]
    assert len(data) == 720
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.2), sharex=True, sharey=True)
    for row, dataset in enumerate(DATASETS):
        for col, method in enumerate(("SHAP", "LIME")):
            ax = axes[row, col]
            panel = data.loc[(data.dataset == dataset)
                             & (data.series == f"{method}_top")]
            assert len(panel) == 180
            for model in MODELS:
                group = panel.loc[panel.model == model].sort_values("k")
                assert group.k.tolist() == list(range(1, 21))
                ax.plot(group.k, group.observed, color=COLORS[model],
                        marker=MARKERS[model], linestyle=STYLES[model],
                        markevery=[0, 4, 9, 14, 19], markersize=3.2,
                        linewidth=1.05)
            label = chr(ord("a") + row * 2 + col)
            setup_axis(ax, f"({label}) {LABELS[dataset]} | {method}",
                       "Macro-F1 decrease" if col == 0 else None)
            ax.set_ylim(-0.04, 1.04)
            ax.set_xlim(0.6, 20.5)
            ax.set_xticks([1, 5, 10, 15, 20])
            if row == 1:
                ax.set_xlabel("Masked features (k)")
    fig.subplots_adjust(left=0.095, right=0.97, top=0.95, bottom=0.15,
                        wspace=0.13, hspace=0.30)
    model_legend(fig, 0.012)
    export(fig, 3)


def figure_four() -> None:
    data = pd.read_csv(RQ5)
    data = data.loc[(data.stratum == "all_reference_instances")
                    & (data.metric == "instance_spearman")]
    assert len(data) == 108
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.1), sharex=True, sharey=True)
    for row, dataset in enumerate(DATASETS):
        for col, method in enumerate(("SHAP", "LIME")):
            ax = axes[row, col]
            panel = data.loc[(data.dataset == dataset) & (data.method == method)]
            assert len(panel) == 27
            for model in MODELS:
                group = panel.loc[panel.model == model].sort_values("epsilon")
                assert len(group) == 3
                x = group.epsilon.to_numpy()
                ax.fill_between(x, group.ci_lower.to_numpy(), group.ci_upper.to_numpy(),
                                color=COLORS[model], alpha=0.075, linewidth=0)
                ax.plot(x, group.observed.to_numpy(), color=COLORS[model],
                        marker=MARKERS[model], linestyle=STYLES[model],
                        linewidth=1.05, markersize=3.4)
            label = chr(ord("a") + row * 2 + col)
            setup_axis(ax, f"({label}) {LABELS[dataset]} | {method}",
                       "Instance Spearman" if col == 0 else None)
            ax.set_ylim(0.50, 1.015)
            ax.set_xticks([0.01, 0.05, 0.10], labels=["0.01", "0.05", "0.10"])
            if row == 1:
                ax.set_xlabel("Standardized-coordinate epsilon")
    fig.subplots_adjust(left=0.095, right=0.995, top=0.95, bottom=0.15,
                        wspace=0.13, hspace=0.30)
    model_legend(fig, 0.012)
    export(fig, 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recreate four paper figures from aggregate results.")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out_dir.resolve()
    verify_sources()
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.5,
        "axes.titlesize": 8.7, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8.2,
        "ps.fonttype": 42, "pdf.fonttype": 42,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })
    figure_one()
    figure_two()
    figure_three()
    figure_four()
