#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

SUMMARY_STEM = "indicators_recalculated_new_summary"
NGT_COLUMN = "production_share_NGT"
NGT_CCS_COLUMN = "production_share_NGT_CCS"
AGGREGATE_COLUMN = "production_share_NGT_and_NGT_CCS"

PLAN_LABELS = {
    "PNIEC": "PNIEC 2030",
    "PNIEC2030": "PNIEC 2030",
    "PNIEC_2030": "PNIEC 2030",
    "DE": "DDS-DE 2040",
    "DDS-DE": "DDS-DE 2040",
    "DDS_DE": "DDS-DE 2040",
    "GA": "DDS-GA 2040",
    "DDS-GA": "DDS-GA 2040",
    "DDS_GA": "DDS-GA 2040",
    "NUC": "PNIEC-NUC 2050",
    "RES": "PNIEC-RES 2050",
}

PLAN_ORDER = [
    "PNIEC 2030",
    "DDS-DE 2040",
    "DDS-GA 2040",
    "PNIEC-NUC 2050",
    "PNIEC-RES 2050",
]

PLAN_COLORS = {
    "PNIEC 2030": "#4472C4",
    "DDS-DE 2040": "#70AD47",
    "DDS-GA 2040": "#ED7D31",
    "PNIEC-NUC 2050": "#7030A0",
    "PNIEC-RES 2050": "#00A6A6",
}

# Values supplied by the user, already expressed as percentages.
NOMINAL_PERCENT = {
    "PNIEC 2030": 29.0,
    "DDS-DE 2040": 17.6,
    "DDS-GA 2040": 20.4,
    "PNIEC-NUC 2050": 18.5,
    "PNIEC-RES 2050": 24.3,
}


def normalise_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def plan_label(folder_name: str) -> str:
    direct = PLAN_LABELS.get(folder_name)
    if direct:
        return direct
    aliases = {normalise_key(key): value for key, value in PLAN_LABELS.items()}
    return aliases.get(normalise_key(folder_name), folder_name)


def find_summary_file(plan_dir: Path) -> Path | None:
    candidates = [
        path
        for path in plan_dir.iterdir()
        if path.is_file()
        and not path.name.startswith("~$")
        and path.stem.casefold() == SUMMARY_STEM.casefold()
        and path.suffix.casefold() in {".csv", ".xlsx", ".xls"}
    ]
    if not candidates:
        return None
    if len(candidates) > 1:
        names = ", ".join(path.name for path in candidates)
        raise RuntimeError(f"Multiple summary files found in {plan_dir}: {names}")
    return candidates[0]


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.casefold() == ".csv":
        return pd.read_csv(path)
    if path.suffix.casefold() == ".xlsx":
        return pd.read_excel(path, sheet_name="Summary", engine="openpyxl")
    return pd.read_excel(path, sheet_name="Summary", engine="xlrd")


def load_plan(path: Path, label: str, expected_runs: int) -> pd.DataFrame:
    frame = read_table(path)

    # A missing technology column means that the technology is structurally absent.
    for column in (NGT_COLUMN, NGT_CCS_COLUMN):
        if column not in frame.columns:
            frame[column] = 0.0
            print(f"INFO: {label}: {column} absent; set to zero for all scenarios.")
        else:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if "run_id" in frame.columns and frame["run_id"].duplicated().any():
        duplicated = frame.loc[frame["run_id"].duplicated(), "run_id"].tolist()
        raise ValueError(f"{path}: duplicated run_id values: {duplicated[:10]}")

    if len(frame) != expected_runs:
        print(
            f"WARNING: {label} contains {len(frame)} scenarios rather than "
            f"the expected {expected_runs}. All available scenarios will be used."
        )

    # Both source columns are fractions in [0, 1]. Preserve NaN at row level:
    # a missing cell is not silently interpreted as zero.
    frame[AGGREGATE_COLUMN] = frame[NGT_COLUMN] + frame[NGT_CCS_COLUMN]

    invalid = frame[AGGREGATE_COLUMN].notna() & (
        (frame[AGGREGATE_COLUMN] < -1e-9) | (frame[AGGREGATE_COLUMN] > 1 + 1e-9)
    )
    if invalid.any():
        bad = frame.loc[invalid, AGGREGATE_COLUMN].head().tolist()
        raise ValueError(f"{path}: aggregate shares outside [0, 1], examples: {bad}")

    result = pd.DataFrame(
        {
            "Plan": label,
            "run_id": frame["run_id"] if "run_id" in frame.columns else np.arange(1, len(frame) + 1),
            NGT_COLUMN: frame[NGT_COLUMN],
            NGT_CCS_COLUMN: frame[NGT_CCS_COLUMN],
            AGGREGATE_COLUMN: frame[AGGREGATE_COLUMN],
        }
    )
    return result


def create_violin_plot(data: pd.DataFrame, plans: list[str], output: Path, dpi: int) -> None:
    arrays: list[np.ndarray] = []
    valid_plans: list[str] = []

    for plan in plans:
        values = pd.to_numeric(
            data.loc[data["Plan"] == plan, AGGREGATE_COLUMN], errors="coerce"
        ).to_numpy(dtype=float)
        values = values[np.isfinite(values)] * 100.0
        if values.size == 0:
            print(f"WARNING: no finite aggregate shares for {plan}; plan omitted.")
            continue
        arrays.append(values)
        valid_plans.append(plan)

    if not arrays:
        raise ValueError("No finite aggregate NGT + NGT_CCS shares are available.")

    positions = np.arange(1, len(valid_plans) + 1)
    fig_width = max(8.0, 1.45 * len(valid_plans) + 3.2)
    fig, ax = plt.subplots(figsize=(fig_width, 6.2))

    violin = ax.violinplot(
        arrays,
        positions=positions,
        widths=0.82,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        points=200,
    )
    for body, plan in zip(violin["bodies"], valid_plans):
        body.set_facecolor(PLAN_COLORS.get(plan, "#808080"))
        body.set_edgecolor("black")
        body.set_linewidth(0.8)
        body.set_alpha(0.58)

    box = ax.boxplot(
        arrays,
        positions=positions,
        widths=0.18,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": 1.6},
        whiskerprops={"color": "black", "linewidth": 1.0},
        capprops={"color": "black", "linewidth": 1.0},
    )
    for patch in box["boxes"]:
        patch.set_facecolor("#303030")
        patch.set_edgecolor("black")
        patch.set_alpha(0.9)

    nominal_x = []
    nominal_y = []
    for position, plan in zip(positions, valid_plans):
        if plan in NOMINAL_PERCENT:
            nominal_x.append(position)
            nominal_y.append(NOMINAL_PERCENT[plan])

    ax.scatter(
        nominal_x,
        nominal_y,
        marker="D",
        s=58,
        facecolor="#FFD700",
        edgecolor="black",
        linewidth=0.9,
        zorder=6,
    )
    nominal_handle = Line2D(
        [0], [0], marker="D", linestyle="None", markersize=7,
        markerfacecolor="#FFD700", markeredgecolor="black", label="Nominal case"
    )
    ax.legend(handles=[nominal_handle], loc="best", frameon=True)

    ax.set_xticks(positions, labels=valid_plans)
    ax.tick_params(axis="x", rotation=18)
    ax.set_title("Aggregate Natural Gas Production Share (NGT + NGT with CCS)", pad=13)
    ax.set_xlabel("Plan")
    ax.set_ylabel("Share of electricity production (%)")
    ax.grid(axis="y", alpha=0.28)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Traverse all plan folders, calculate production_share_NGT + "
            "production_share_NGT_CCS for every scenario, and create a violin plot."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Morris Results directory containing the plan subfolders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: <root>/plots/aggregate_ngt_ngt_ccs_share",
    )
    parser.add_argument("--expected-runs", type=int, default=350)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Root directory not found: {root}")

    frames: list[pd.DataFrame] = []
    sources: list[dict[str, object]] = []

    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.casefold() == "plots":
            continue
        summary = find_summary_file(child)
        if summary is None:
            continue
        label = plan_label(child.name)
        frame = load_plan(summary, label, args.expected_runs)
        frames.append(frame)
        sources.append({"plan": label, "source_file": str(summary), "rows": len(frame)})

    if not frames:
        raise FileNotFoundError(
            f"No {SUMMARY_STEM}.csv/.xlsx/.xls files found in plan subfolders of {root}."
        )

    data = pd.concat(frames, ignore_index=True)
    present = list(dict.fromkeys(data["Plan"].tolist()))
    plans = [plan for plan in PLAN_ORDER if plan in present]
    plans.extend(sorted(plan for plan in present if plan not in plans))

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else root / "plots" / "aggregate_ngt_ngt_ccs_share"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    scenario_output = output_dir / "aggregate_ngt_ngt_ccs_share_all_scenarios.csv"
    data.to_csv(scenario_output, index=False)

    stats = (
        data.assign(aggregate_share_percent=data[AGGREGATE_COLUMN] * 100.0)
        .groupby("Plan", sort=False)["aggregate_share_percent"]
        .agg(n="count", minimum="min", q1=lambda x: x.quantile(0.25), median="median",
             mean="mean", q3=lambda x: x.quantile(0.75), maximum="max", std="std")
        .reset_index()
    )
    stats["nominal_percent"] = stats["Plan"].map(NOMINAL_PERCENT)
    stats_output = output_dir / "aggregate_ngt_ngt_ccs_share_statistics.csv"
    stats.to_csv(stats_output, index=False)

    sources_output = output_dir / "processed_sources.csv"
    pd.DataFrame(sources).to_csv(sources_output, index=False)

    plot_output = output_dir / "violin_boxplot_aggregate_NGT_NGT_CCS_share.png"
    create_violin_plot(data, plans, plot_output, args.dpi)

    print("Loaded plans:")
    for source in sources:
        print(f"  - {source['plan']}: {source['rows']} scenarios from {source['source_file']}")
    print(f"Scenario-level values saved to: {scenario_output}")
    print(f"Statistics saved to: {stats_output}")
    print(f"Processed sources saved to: {sources_output}")
    print(f"Violin plot saved to: {plot_output}")


if __name__ == "__main__":
    main()
