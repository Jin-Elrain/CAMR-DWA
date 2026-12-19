#!/usr/bin/env python3
"""Replot navigation success rates as panels (a)/(b), with one legend row.

Run: python plot_navigation_subplots.py
Dependencies: numpy, matplotlib. Outputs: PNG (600 dpi), PDF and SVG.

Data reproduce plot_navigation_subgroups.py in the same visualization folder.
Percentages are calculated from archived success counts, not read from images.
The predictive methods repeat three frozen model seeds; these repetitions are
not independent environments. This script does not rerun the simulation.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np


METHODS = [
    "DWA (no soft risk)",
    "DWA + Current Risk",
    "DWA + Top-1",
    "DWA + Multi-modal Risk",
]
COLORS = ["#999999", "#E69F00", "#009E73", "#0072B2"]

# Columns follow METHODS. Each row is a condition/composition.
DATA = {
    "motion": {
        "en": ["Constant velocity", "Smooth deceleration", "Left shift", "Right shift"],
        "zh": ["匀速", "平滑减速", "左侧移", "右侧移"],
        "successes": [[20, 48, 204, 210], [12, 70, 210, 210],
                      [28, 45, 186, 203], [66, 57, 196, 209]],
        "denominators": [70, 70, 210, 210],
        "reported": [[28.57, 68.57, 97.14, 100.00],
                     [17.14, 100.00, 100.00, 100.00],
                     [40.00, 64.29, 88.57, 96.67],
                     [94.29, 81.43, 93.33, 99.52]],
    },
    "composition": {
        "en": ["Crossing vehicle", "Crossing pedestrian", "Head-on vehicle",
               "Head-on pedestrian", "Multiple vehicles", "Multiple pedestrians",
               "Mixed traffic"],
        "zh": ["交叉车辆", "交叉行人", "迎面车辆", "迎面行人", "多车辆", "多行人", "车人混合"],
        "successes": [[21, 40, 120, 120], [38, 40, 120, 120],
                      [16, 18, 115, 120], [20, 40, 120, 120],
                      [10, 30, 87, 112], [11, 34, 120, 120], [10, 18, 114, 120]],
        "denominators": [40, 40, 120, 120],
        "reported": [[52.50, 100.00, 100.00, 100.00],
                     [95.00, 100.00, 100.00, 100.00],
                     [40.00, 45.00, 95.83, 100.00],
                     [50.00, 100.00, 100.00, 100.00],
                     [25.00, 75.00, 72.50, 93.33],
                     [27.50, 85.00, 100.00, 100.00],
                     [25.00, 45.00, 95.00, 100.00]],
    },
}


def rates_for(key):
    data = DATA[key]
    successes = np.asarray(data["successes"], dtype=int)
    totals = np.asarray(data["denominators"], dtype=int)
    if successes.shape != (len(data["en"]), 4):
        raise ValueError("Unexpected number of groups/methods")
    if not np.all((successes >= 0) & (successes <= totals)):
        raise ValueError("Success counts must be between zero and the episode total")
    np.testing.assert_array_equal(successes.sum(axis=0), [126, 220, 796, 832])
    values = successes / totals * 100.0
    np.testing.assert_allclose(np.round(values, 2), data["reported"], atol=1e-8)
    return values


def configure(language):
    family = "DejaVu Sans"
    if language == "zh":
        available = {font.name for font in font_manager.fontManager.ttflist}
        candidates = ("Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei",
                      "PingFang SC", "SimHei")
        family = next((name for name in candidates if name in available), None)
        if family is None:
            raise RuntimeError("Chinese labels require a CJK font; use --language en instead")
    plt.rcParams.update({
        "font.family": family,
        "font.size": 8.6,
        "axes.labelsize": 8.6,
        "axes.labelcolor": "#26323B",
        "axes.linewidth": 0.65,
        "axes.unicode_minus": False,
        "xtick.color": "#52606C",
        "ytick.color": "#26323B",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "savefig.facecolor": "white",
    })


def draw_panel(ax, key, language):
    values = rates_for(key)
    n = len(values)
    positions = np.arange(n, dtype=float)
    # Equal physical bar thickness in the two equally tall axes, despite 4/7 rows.
    pitch = 0.215 * n / 7.0
    height = 0.170 * n / 7.0
    labels = []
    for row, y in enumerate(positions):
        if row % 2 == 0:
            ax.axhspan(y - 0.48, y + 0.48, color="#FFFFFF", zorder=0)
    for column, color in enumerate(COLORS):
        bars = ax.barh(positions + (column - 1.5) * pitch, values[:, column],
                       height=height, color=color, edgecolor="white",
                       linewidth=0.35, zorder=3)
        for bar, value in zip(bars, values[:, column]):
            labels.append(ax.text(value + 1.1, bar.get_y() + bar.get_height() / 2,
                                  f"{value:.2f}", va="center", ha="left",
                                  color="#394650", fontsize=7.1))
    ax.set_yticks(positions, DATA[key][language])
    ax.tick_params(axis="y", length=0, pad=5.5, labelsize=8.4)
    ax.tick_params(axis="x", length=3, labelsize=8.0)
    ax.set_ylim(n - 0.50, -0.50)
    ax.set_xlim(0, 114)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel("Success rate (%)" if language == "en" else "成功率（%）", labelpad=4)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E0E5E9", linewidth=0.6)
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#7B858D")
    return labels


def build_figure(language):
    configure(language)
    fig = plt.figure(figsize=(8.1, 4.65), facecolor="white")
    grid = fig.add_gridspec(1, 2, left=0.160, right=0.985, bottom=0.180,
                           top=0.870, wspace=0.650)
    axes = [fig.add_subplot(grid[0, column]) for column in range(2)]
    numeric_labels = []
    for ax, key in zip(axes, ("motion", "composition")):
        numeric_labels.extend(draw_panel(ax, key, language))

    method_names = METHODS if language == "en" else [
        "DWA 无软风险", "DWA + Current Risk", "DWA + Top-1", "DWA + Multi-modal Risk"]
    legend = fig.legend([Patch(facecolor=color) for color in COLORS], method_names,
                        loc="upper center", bbox_to_anchor=(0.520, 0.995),
                        ncol=4, frameon=False, fontsize=8.4,
                        handlelength=1.3, handletextpad=0.45,
                        columnspacing=1.1, borderaxespad=0.35)
    titles = (["(a) Motion conditions", "(b) Target compositions"] if language == "en"
              else ["(a) 运动条件", "(b) 目标组成"])
    panel_titles = []
    for ax, title in zip(axes, titles):
        box = ax.get_position()
        panel_titles.append(fig.text((box.x0 + box.x1) / 2, 0.045, title,
                                     ha="center", va="center", fontsize=9.5,
                                     color="#202830"))

    # Check the final typeset figure for clipped text and an accidental legend wrap.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    texts = [*legend.get_texts(), *panel_titles, *numeric_labels]
    for ax in axes:
        texts.extend([*ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.label])
    for text in texts:
        if not text.get_text():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < bounds.x0 - 1 or box.x1 > bounds.x1 + 1 or box.y0 < bounds.y0 - 1 or box.y1 > bounds.y1 + 1:
            raise RuntimeError(f"Text extends outside the figure: {text.get_text()}")
    if len(numeric_labels) != 44:
        raise RuntimeError("Expected 44 success-rate labels")
    legend_y = [text.get_window_extent(renderer).y0 for text in legend.get_texts()]
    if max(legend_y) - min(legend_y) > 1:
        raise RuntimeError("The shared legend must occupy one row")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "figures_combined")
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    fig = build_figure(args.language)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"navigation_subgroups_ab_{args.language}"
    for suffix in ("png", "pdf", "svg"):
        path = args.output_dir / f"{stem}.{suffix}"
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.06)
        print(path.resolve())
    plt.close(fig)
    print("Validated 44 percentages, subgroup totals, panel labels and the single-row legend.")


if __name__ == "__main__":
    main()
