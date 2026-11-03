#!/usr/bin/env python3
"""Create two heatmaps from R_matrix_all_factors.csv.

Outputs:
1) factors on vertical axis, indicators on horizontal axis
2) indicators on vertical axis, factors on horizontal axis

Color scale: light gray for low R, bright light green for high R.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, PowerNorm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create two orientations of a Morris R heatmap.")
    p.add_argument("r_matrix", type=Path, help="Path to R_matrix_all_factors.csv")
    p.add_argument("--output-dir", type=Path, default=Path("R_heatmaps"))
    p.add_argument("--plan-name", default="", help="Optional plan label in titles")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument(
        "--annotate",
        action="store_true",
        help="Write numerical R values inside cells (recommended only for smaller matrices)",
    )
    return p.parse_args()


def add_values(ax, data: pd.DataFrame) -> None:
    for row in range(data.shape[0]):
        for col in range(data.shape[1]):
            value = float(data.iloc[row, col])
            text_color = "#1a1a1a" if value < 0.72 else "#003300"
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=7, color=text_color)


def draw_heatmap(
    data: pd.DataFrame,
    output_path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    figsize: tuple[float, float],
    cmap,
    dpi: int,
    annotate: bool,
) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    norm = PowerNorm(gamma=0.45, vmin=0, vmax=1)
    im = ax.imshow(
        data.to_numpy(), cmap=cmap, norm=norm,
        aspect="auto", interpolation="nearest"
    )

    ax.set_xticks(range(data.shape[1]))
    ax.set_xticklabels(data.columns, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(data.shape[0]))
    ax.set_yticklabels(data.index)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=14)

    # Thin white boundaries improve cell readability without dominating the map.
    ax.set_xticks([x - 0.5 for x in range(1, data.shape[1])], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, data.shape[0])], minor=True)
    ax.grid(which="minor", color="white", linewidth=0.55)
    ax.tick_params(which="minor", bottom=False, left=False)

    if annotate:
        add_values(ax, data)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Relative importance R")
    cbar.set_ticks([0, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00])

    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not args.r_matrix.is_file():
        raise FileNotFoundError(f"Input file not found: {args.r_matrix}")

    df = pd.read_csv(args.r_matrix)
    df.columns = df.columns.astype(str).str.strip()
    if "factor" not in df.columns:
        raise KeyError("The input CSV must contain a column named 'factor'.")
    if df["factor"].duplicated().any():
        duplicates = df.loc[df["factor"].duplicated(), "factor"].tolist()
        raise ValueError(f"Duplicated factors: {duplicates}")

    matrix = df.set_index("factor").apply(pd.to_numeric, errors="coerce")
    if matrix.isna().any().any():
        bad = matrix.columns[matrix.isna().any()].tolist()
        raise ValueError(f"Missing or non-numeric R values in columns: {bad}")
    if ((matrix < 0) | (matrix > 1 + 1e-9)).any().any():
        raise ValueError("R values must lie in the interval [0, 1].")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Low importance: light gray. High importance: vivid light green.
    # Intermediate tones provide a continuous importance gradient.
    cmap = LinearSegmentedColormap.from_list(
        "importance_gray_green",
        [
            (0.00, "#eeeeee"),
            (0.12, "#e1ebe1"),
            (0.30, "#c8e8c8"),
            (0.50, "#9fe39f"),
            (0.75, "#68df68"),
            (1.00, "#24e324"),
        ],
    )

    # Order uncertain factors by decreasing maximum R across indicators.
    # The same order is retained in both heatmap orientations.
    factor_rmax = matrix.max(axis=1)
    matrix = matrix.loc[factor_rmax.sort_values(ascending=False, kind="stable").index]

    prefix = f"{args.plan_name} | " if args.plan_name else ""

    # Version 1: uncertain factors vertically, indicators horizontally.
    height_1 = max(8.0, 0.33 * matrix.shape[0] + 2.5)
    width_1 = max(11.0, 1.35 * matrix.shape[1] + 3.0)
    draw_heatmap(
        matrix,
        args.output_dir / "R_heatmap_v2_factors_vertical_indicators_horizontal.png",
        f"{prefix}Morris relative importance (R), factors ordered by Rmax",
        "Indicator",
        "Uncertain factor",
        (width_1, height_1),
        cmap,
        args.dpi,
        args.annotate,
    )

    # Version 2: indicators vertically, uncertain factors horizontally.
    transposed = matrix.T
    width_2 = max(16.0, 0.42 * transposed.shape[1] + 4.0)
    height_2 = max(6.0, 0.70 * transposed.shape[0] + 2.5)
    draw_heatmap(
        transposed,
        args.output_dir / "R_heatmap_v2_indicators_vertical_factors_horizontal.png",
        f"{prefix}Morris relative importance (R), factors ordered by Rmax",
        "Uncertain factor",
        "Indicator",
        (width_2, height_2),
        cmap,
        args.dpi,
        args.annotate,
    )

    print(f"Completed. Heatmaps saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
