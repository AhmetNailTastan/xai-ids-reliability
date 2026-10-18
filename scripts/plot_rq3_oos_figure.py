"""Render the nine-seed both-held-out RQ3 scatter figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

from plot_figures import COLORS, DATASETS, LABELS, MARKERS, MODELS, model_legend, setup_axis


def render(vertices_path: Path, ci_path: Path, output: Path) -> None:
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.5,
        "axes.titlesize": 8.7, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8.2,
        "ps.fonttype": 42, "pdf.fonttype": 42,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })
    vertices = pd.read_csv(vertices_path)
    ci = pd.read_csv(ci_path).set_index(["scope_name", "estimand"])
    if len(vertices) != 810 or set(vertices.seed) != set(range(1, 10)):
        raise ValueError("Expected 45 held-out vertices for each of 18 model-dataset groups")
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9))
    for col, dataset in enumerate(DATASETS):
        ax = axes[col]
        panel = vertices.loc[vertices.dataset == dataset]
        if len(panel) != 405:
            raise ValueError(f"Unexpected vertex count: {dataset}")
        for model in MODELS:
            group = panel.loc[panel.model == model]
            if len(group) != 45:
                raise ValueError(f"Unexpected model vertex count: {dataset} {model}")
            ax.scatter(group.f1_macro, group.oos_stability, s=8,
                       marker=MARKERS[model], color=COLORS[model],
                       alpha=0.55, linewidths=0, rasterized=True)
            ax.scatter([group.f1_macro.mean()], [group.oos_stability.mean()],
                       s=32, marker=MARKERS[model], color=COLORS[model],
                       edgecolors="black", linewidths=0.55, zorder=4)
        no_lr = panel.loc[panel.model != "LR"]
        for subset, color, style in ((panel, "#202020", "--"),
                                     (no_lr, "#8C3A5A", ":")):
            slope, intercept = np.polyfit(subset.f1_macro, subset.oos_stability, 1)
            line_x = np.linspace(subset.f1_macro.min(), subset.f1_macro.max(), 100)
            ax.plot(line_x, slope * line_x + intercept,
                    color=color, linestyle=style, linewidth=1.2)
        all_r = ci.loc[(f"{dataset}_all_models", "marginal_pearson"), "observed_correlation"]
        no_lr_r = ci.loc[(f"{dataset}_without_lr", "marginal_pearson"), "observed_correlation"]
        if abs(np.corrcoef(panel.f1_macro, panel.oos_stability)[0, 1] - all_r) > 1e-12:
            raise ValueError(f"All-model correlation does not match source: {dataset}")
        if abs(np.corrcoef(no_lr.f1_macro, no_lr.oos_stability)[0, 1] - no_lr_r) > 1e-12:
            raise ValueError(f"No-LR correlation does not match source: {dataset}")
        ax.text(0.02, 0.025, f"Pearson r: all {all_r:.3f}; no LR {no_lr_r:.3f}",
                transform=ax.transAxes, fontsize=7.4, va="bottom")
        setup_axis(ax, f"({chr(ord('a') + col)}) {LABELS[dataset]}",
                   "Both-held-out SHAP stability" if col == 0 else None)
        ax.set_xlabel("Fold-safe macro-F1")
        x, y = panel.f1_macro.to_numpy(), panel.oos_stability.to_numpy()
        ax.set_xlim(x.min() - 0.07 * np.ptp(x), x.max() + 0.09 * np.ptp(x))
        ax.set_ylim(y.min() - 0.07 * np.ptp(y), min(1.01, y.max() + 0.07 * np.ptp(y)))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.89, bottom=0.28, wspace=0.20)
    model_legend(fig, 0.088)
    fig.legend(handles=[
        Line2D([], [], color="#202020", linestyle="--", label="All models"),
        Line2D([], [], color="#8C3A5A", linestyle=":", label="Excluding LR"),
    ], loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2,
        frameon=False, fontsize=8.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    stem = output.with_suffix("")
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white", pad_inches=0.025)
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, facecolor="white", pad_inches=0.025)
    fig.set_dpi(600)
    fig.canvas.draw()
    rgb = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(), "RGB")
    rgb.save(stem.with_suffix(".tif"), compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    print(f"Rendered {stem.with_suffix('.png')} and {stem.with_suffix('.tif')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vertices", type=Path, required=True)
    parser.add_argument("--ci", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.vertices, args.ci, args.output)
