#!/usr/bin/env python3
from pathlib import Path
import argparse
import inspect
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PLAN_LABELS = {
    "PNIEC": "PNIEC 2030", "PNIEC2030": "PNIEC 2030", "PNIEC_2030": "PNIEC 2030",
    "DE": "DDS-DE 2040", "GA": "DDS-GA 2040",
    "NUC": "PNIEC-NUC 2050", "RES": "PNIEC-RES 2050",
}
PLAN_ORDER = ["PNIEC 2030", "DDS-DE 2040", "DDS-GA 2040", "PNIEC-NUC 2050", "PNIEC-RES 2050"]
PLAN_COLORS = {
    "PNIEC 2030": "#4472C4", "DDS-DE 2040": "#70AD47", "DDS-GA 2040": "#ED7D31",
    "PNIEC-NUC 2050": "#7030A0", "PNIEC-RES 2050": "#00A6A6",
}
INDICATORS = {
    "capacity_factor_dispatchable": (
        "Dispatchable Technologies Capacity Factor", "Capacity factor (%)", 100.0),
    "capacity_factor_dispatchable_including_import": (
        "Dispatchable Technologies and Import Capacity Factor", "Capacity factor (%)", 100.0),
    "capacity_factor_NGT_NGT_CCS": (
        "Natural Gas Technologies Capacity Factor", "Capacity factor (%)", 100.0),
}
SOURCE_FILENAME = "dispatchable_capacity_factors.csv"


def normalise_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def plan_label(folder_name: str) -> str:
    direct = PLAN_LABELS.get(folder_name)
    if direct:
        return direct
    aliases = {normalise_key(k): v for k, v in PLAN_LABELS.items()}
    return aliases.get(normalise_key(folder_name), folder_name)


def read_plan(path: Path, label: str, expected_runs: int) -> pd.DataFrame:
    frame = pd.read_csv(path)
    lookup = {normalise_key(c): c for c in frame.columns}
    rename = {}
    missing = []
    for indicator in INDICATORS:
        actual = lookup.get(normalise_key(indicator))
        if actual is None:
            missing.append(indicator)
        else:
            rename[actual] = indicator
    if missing:
        raise ValueError(f"Missing indicators in {path}: {', '.join(missing)}")
    frame = frame.rename(columns=rename)
    if "run_id" in frame.columns and frame["run_id"].duplicated().any():
        raise ValueError(f"Duplicated run_id values in {path}")
    if len(frame) != expected_runs:
        print(f"WARNING: {label} has {len(frame)} rows; expected {expected_runs}.")
    result = frame[list(INDICATORS)].copy()
    for indicator in INDICATORS:
        result[indicator] = pd.to_numeric(result[indicator], errors="coerce")
        invalid = result[indicator].notna() & ~result[indicator].between(0.0, 1.000001)
        if invalid.any():
            raise ValueError(f"{indicator} outside [0, 1] in {path}: {int(invalid.sum())} rows")
    result["Plan"] = label
    return result


def available_plan_order(data: pd.DataFrame) -> list[str]:
    present = list(dict.fromkeys(data["Plan"].tolist()))
    ordered = [p for p in PLAN_ORDER if p in present]
    ordered.extend(sorted(p for p in present if p not in ordered))
    return ordered


def indicator_arrays(data, indicator, plans, scale):
    arrays, valid_plans = [], []
    for plan in plans:
        values = pd.to_numeric(data.loc[data["Plan"] == plan, indicator], errors="coerce").dropna().to_numpy(float)
        values = values[np.isfinite(values)] * scale
        if values.size:
            arrays.append(values); valid_plans.append(plan)
        else:
            print(f"WARNING: {indicator} has no finite values for {plan}; omitted.")
    return arrays, valid_plans


def style_axes(ax, title, y_label):
    ax.set_title(title, pad=13); ax.set_xlabel("Plan"); ax.set_ylabel(y_label)
    ax.grid(axis="y", alpha=0.28); ax.set_axisbelow(True); ax.tick_params(axis="x", rotation=18)


def safe_filename(value):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")


def create_boxplot(arrays, plans, title, y_label, indicator, output_dir, dpi):
    fig, ax = plt.subplots(figsize=(max(8.0, 1.45 * len(plans) + 3.2), 6.2))
    label_kw = "tick_labels" if "tick_labels" in inspect.signature(ax.boxplot).parameters else "labels"
    box = ax.boxplot(arrays, **{label_kw: plans}, patch_artist=True, showfliers=True, widths=0.58,
                     medianprops={"color": "black", "linewidth": 1.5},
                     whiskerprops={"linewidth": 1.0}, capprops={"linewidth": 1.0},
                     flierprops={"marker": "o", "markersize": 3, "alpha": 0.35})
    for patch, plan in zip(box["boxes"], plans):
        patch.set_facecolor(PLAN_COLORS.get(plan, "#808080")); patch.set_alpha(0.72); patch.set_edgecolor("black")
    style_axes(ax, title, y_label); fig.tight_layout()
    output = output_dir / f"boxplot_{safe_filename(indicator)}.png"
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white"); plt.close(fig)
    return output


def create_violin_boxplot(arrays, plans, title, y_label, indicator, output_dir, dpi):
    fig, ax = plt.subplots(figsize=(max(8.0, 1.45 * len(plans) + 3.2), 6.2))
    positions = np.arange(1, len(plans) + 1)
    violin = ax.violinplot(arrays, positions=positions, widths=0.82, showmeans=False,
                           showmedians=False, showextrema=False, points=200)
    for body, plan in zip(violin["bodies"], plans):
        body.set_facecolor(PLAN_COLORS.get(plan, "#808080")); body.set_edgecolor("black")
        body.set_linewidth(0.8); body.set_alpha(0.58)
    box = ax.boxplot(arrays, positions=positions, widths=0.18, patch_artist=True, showfliers=False,
                     medianprops={"color": "white", "linewidth": 1.6},
                     whiskerprops={"color": "black", "linewidth": 1.0},
                     capprops={"color": "black", "linewidth": 1.0})
    for patch in box["boxes"]:
        patch.set_facecolor("#303030"); patch.set_edgecolor("black"); patch.set_alpha(0.9)
    ax.set_xticks(positions, labels=plans); style_axes(ax, title, y_label); fig.tight_layout()
    output = output_dir / f"violin_boxplot_{safe_filename(indicator)}.png"
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white"); plt.close(fig)
    return output


def descriptive_statistics(data, plans):
    rows = []
    for indicator, (_, _, scale) in INDICATORS.items():
        for plan in plans:
            values = pd.to_numeric(data.loc[data["Plan"] == plan, indicator], errors="coerce").dropna()
            values = values[np.isfinite(values)] * scale
            if values.empty: continue
            rows.append({"indicator": indicator, "plan": plan, "n": int(values.size),
                         "minimum": values.min(), "q1": values.quantile(.25), "median": values.median(),
                         "mean": values.mean(), "q3": values.quantile(.75), "maximum": values.max(),
                         "std": values.std(ddof=1)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Plot distributions of the three aggregate capacity-factor indicators.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Morris Results directory.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Default: <root>/plots/gsa_capacity_factor_distributions")
    parser.add_argument("--source-file", default=SOURCE_FILENAME)
    parser.add_argument("--expected-runs", type=int, default=350)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir(): raise NotADirectoryError(f"Morris Results directory not found: {root}")
    frames, sources = [], []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.casefold() in {"plots", "scripts"}: continue
        source = child / args.source_file
        if not source.is_file(): continue
        label = plan_label(child.name)
        frame = read_plan(source, label, args.expected_runs)
        frames.append(frame); sources.append((label, source, len(frame)))
    if not frames:
        raise FileNotFoundError(f"No {args.source_file} found in plan subfolders of {root}")
    data = pd.concat(frames, ignore_index=True); plans = available_plan_order(data)
    output_dir = args.output_dir.expanduser().resolve() if args.output_dir else root / "plots" / "gsa_capacity_factor_distributions"
    box_dir, violin_dir = output_dir / "boxplots", output_dir / "violin_boxplots"
    box_dir.mkdir(parents=True, exist_ok=True); violin_dir.mkdir(parents=True, exist_ok=True)
    print("Loaded plans:")
    for label, source, count in sources: print(f"  - {label}: {count} scenarios from {source}")
    created = 0
    for indicator, (title, y_label, scale) in INDICATORS.items():
        arrays, valid_plans = indicator_arrays(data, indicator, plans, scale)
        if not arrays: continue
        print(f"Box plot saved to: {create_boxplot(arrays, valid_plans, title, y_label, indicator, box_dir, args.dpi)}")
        print(f"Violin plot saved to: {create_violin_boxplot(arrays, valid_plans, title, y_label, indicator, violin_dir, args.dpi)}")
        created += 2
    stats_path = output_dir / "capacity_factor_descriptive_statistics.csv"
    descriptive_statistics(data, plans).to_csv(stats_path, index=False)
    sources_path = output_dir / "processed_sources.csv"
    pd.DataFrame([{"plan": l, "source_file": str(s), "rows": n} for l, s, n in sources]).to_csv(sources_path, index=False)
    print(f"Descriptive statistics saved to: {stats_path}")
    print(f"Processed sources saved to: {sources_path}")
    print(f"Completed: {created} figures created for {len(frames)} plans.")


if __name__ == "__main__":
    main()
