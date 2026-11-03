from pathlib import Path
import argparse
import inspect
import math
import re

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


# Folder names currently used, plus likely names for the two future plans.
# Add or modify aliases here if the actual folder names differ.
PLAN_LABELS = {
    "PNIEC": "PNIEC 2030",
    "PNIEC2030": "PNIEC 2030",
    "PNIEC_2030": "PNIEC 2030",
    "DE": "DDS-DE 2040",
    "GA": "DDS-GA 2040",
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

# indicator: (English title, y-axis label, display scale)
# The two natural-gas component shares are retained, together with their sum.
INDICATORS = {
    # Economic indicators
    "total_operational_cost": ("Total Operational Cost", "Cost (EUR)", 1.0),
    "total_co2_emissions": ("Total CO2 Emissions", "CO2 emissions (kg CO2)", 1.0),
    "total_carbon_cost": ("Total Carbon Cost", "Carbon cost (EUR)", 1.0),
    "total_operational_cost_including_carbon": (
        "Total Operational Cost Including Carbon",
        "Operational and carbon cost (EUR)",
        1.0,
    ),
    "average_operational_cost_electricity_supply": (
        "Average Operational Cost of Electricity Supply",
        "Average operational cost (EUR/MWh)", 1.0,
    ),
    "average_operational_cost_including_carbon_electricity_supply": (
        "Average Operational Cost of Electricity Supply Including Carbon",
        "Average operational cost including carbon (EUR/MWh)", 1.0,
    ),
    "average_emission_factor_electricity_supply": (
        "Average Emission Factor of Electricity Supply",
        "Average emission factor (kg CO2/MWh)", 1.0,
    ),

    # Generation and imports
    "domestic_generation": ("Domestic Generation", "Energy (model energy units)", 1.0),
    "import_generation": ("Total Import Generation", "Energy (model energy units)", 1.0),
    "total_generation_including_import": (
        "Total Generation Including Imports", "Energy (model energy units)", 1.0
    ),
    "import_dependence": ("Import Dependence", "Import dependence (%)", 100.0),

    # Natural-gas indicators supplied directly by the summary file
    "NG_generation": ("Natural Gas Generation", "Energy (model energy units)", 1.0),
    "NG_share": ("Natural Gas Share", "Share of electricity production (%)", 100.0),
    "NG_CCS_generation": (
        "Natural Gas with CCS Generation", "Energy (model energy units)", 1.0
    ),
    "NG_CCS_share": (
        "Natural Gas with CCS Share", "Share of electricity production (%)", 100.0
    ),
    "NG_aggregate_generation": (
        "Aggregate Natural Gas Generation", "Energy (model energy units)", 1.0
    ),
    "NG_aggregate_share": (
        "Aggregate Natural Gas Share", "Share of electricity production (%)", 100.0
    ),

    # Transmission and storage
    "transmitted_energy_total": (
        "Total Transmitted Energy", "Energy (model energy units)", 1.0
    ),
    "transmission_capacity_total": (
        "Total Transmission Capacity", "Transmission capacity (model power units)", 1.0
    ),
    "transmission_use_aggregate": (
        "Aggregate Transmission Use", "Aggregate transmission use (%)", 100.0
    ),
    "storage_use_BESS": (
        "BESS Storage Use", "Equivalent full discharge cycles", 1.0
    ),
    "storage_use_PHS": (
        "PHS Storage Use", "Equivalent full discharge cycles", 1.0
    ),

    # Production shares by technology
    "production_share_Biomass": ("Biomass Production Share", "Share of electricity production (%)", 100.0),
    "production_share_Biomass_CCS": ("Biomass with CCS Production Share", "Share of electricity production (%)", 100.0),
    "production_share_Coal": ("Coal Production Share", "Share of electricity production (%)", 100.0),
    "production_share_Geothermal": ("Geothermal Production Share", "Share of electricity production (%)", 100.0),
    "production_share_Hydro_dam": ("Reservoir Hydropower Production Share", "Share of electricity production (%)", 100.0),
    "production_share_Hydro_ror": ("Run-of-river Hydropower Production Share", "Share of electricity production (%)", 100.0),
    "production_share_NGT": ("Traditional Natural Gas Production Share", "Share of electricity production (%)", 100.0),
    "production_share_NGT_CCS": ("Natural Gas with CCS Production Share", "Share of electricity production (%)", 100.0),
    "production_share_Oil": ("Oil Production Share", "Share of electricity production (%)", 100.0),
    "production_share_PV_utility": ("Utility-scale PV Production Share", "Share of electricity production (%)", 100.0),
    "production_share_SMR": ("SMR Production Share", "Share of electricity production (%)", 100.0),
    "production_share_WTE": ("Waste-to-Energy Production Share", "Share of electricity production (%)", 100.0),
    "production_share_Wind_offshore": ("Offshore Wind Production Share", "Share of electricity production (%)", 100.0),
    "production_share_Wind_onshore": ("Onshore Wind Production Share", "Share of electricity production (%)", 100.0),

    # Curtailment
    "curtailment_Wind_onshore": ("Onshore Wind Curtailment", "Curtailment (%)", 100.0),
    "curtailment_PV_utility": ("Utility-scale PV Curtailment", "Curtailment (%)", 100.0),
    "curtailment_Hydro_ror": ("Run-of-river Hydropower Curtailment", "Curtailment (%)", 100.0),
    "curtailment_Hydro_dam": ("Reservoir Hydropower Curtailment", "Curtailment (%)", 100.0),
    "curtailment_AGGREGATE": ("Aggregate Curtailment", "Curtailment (%)", 100.0),

    # Derived indicator retained from the original script
    "natural_gas_generation_traditional_ccs": (
        "Natural Gas Generation (Traditional + CCS)",
        "Share of electricity production (%)",
        100.0,
    ),
}

SUMMARY_STEM = "indicators_recalculated_new_summary"


def normalise_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def plan_label(folder_name: str) -> str:
    direct = PLAN_LABELS.get(folder_name)
    if direct:
        return direct
    aliases = {normalise_key(k): v for k, v in PLAN_LABELS.items()}
    return aliases.get(normalise_key(folder_name), folder_name)


def find_summary_file(plan_dir: Path) -> Path | None:
    candidates = [
        p for p in plan_dir.iterdir()
        if p.is_file()
        and p.stem.casefold() == SUMMARY_STEM.casefold()
        and p.suffix.casefold() in {".csv", ".xlsx", ".xls"}
        and not p.name.startswith("~$")
    ]
    if not candidates:
        return None
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise RuntimeError(f"Multiple recalculated summaries found in {plan_dir}: {names}")
    return candidates[0]


def read_summary(path: Path) -> pd.DataFrame:
    if path.suffix.casefold() == ".csv":
        return pd.read_csv(path)
    if path.suffix.casefold() == ".xlsx":
        return pd.read_excel(path, engine="openpyxl")
    return pd.read_excel(path, engine="xlrd")


def prepare_plan_data(path: Path, label: str, expected_runs: int) -> pd.DataFrame:
    frame = read_summary(path)
    derived_indicators = {
        "natural_gas_generation_traditional_ccs",
        "average_operational_cost_electricity_supply",
        "average_operational_cost_including_carbon_electricity_supply",
        "average_emission_factor_electricity_supply",
    }
    required = [indicator for indicator in INDICATORS if indicator not in derived_indicators]
    # Technology-specific columns are optional because a technology may be
    # absent from a plan. Missing columns therefore represent structural zeros,
    # not incomplete data. System-wide indicators remain mandatory.
    optional_zero_columns = {
        column for column in required
        if column.startswith(("production_share_", "curtailment_", "storage_use_", "NG_"))
    }
    mandatory = [column for column in required if column not in optional_zero_columns]
    missing = [column for column in mandatory if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Missing mandatory system-level indicator columns in {path}: {', '.join(missing)}"
        )

    for column in sorted(optional_zero_columns):
        if column not in frame.columns:
            frame[column] = 0.0
            print(
                f"INFO: {label} has no {column} column; "
                "it is set to 0 for all runs because the corresponding technology "
                "is absent from the plan."
            )

    if "run_id" in frame.columns and frame["run_id"].duplicated().any():
        duplicates = int(frame["run_id"].duplicated().sum())
        raise ValueError(f"{path} contains {duplicates} duplicated run_id values.")

    if len(frame) != expected_runs:
        print(
            f"WARNING: {label} contains {len(frame)} rows rather than "
            f"the expected {expected_runs}. All available rows will be used."
        )

    keep = [column for column in required if column in frame.columns]
    result = frame[keep].copy()
    for column in keep:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    valid_supply = result["total_generation_including_import"].where(
        (result["total_generation_including_import"] > 0)
        & np.isfinite(result["total_generation_including_import"])
    )
    result["average_operational_cost_electricity_supply"] = result["total_operational_cost"] / valid_supply
    result["average_operational_cost_including_carbon_electricity_supply"] = result["total_operational_cost_including_carbon"] / valid_supply
    result["average_emission_factor_electricity_supply"] = result["total_co2_emissions"] / valid_supply

    # Combined gas generation. A missing CCS column has already been converted
    # to structural zeros. Isolated NaN values remain distinguishable from a
    # technology that is absent from the plan.
    result["natural_gas_generation_traditional_ccs"] = (
        result["production_share_NGT"] + result["production_share_NGT_CCS"]
    )
    result["Plan"] = label
    return result


def find_nominal_values_file(root: Path, explicit_path: Path | None) -> Path:
    """Locate the CSV produced by the nominal-indicator dot-plot script."""
    if explicit_path is not None:
        path = explicit_path.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Nominal indicator file not found: {path}")
        return path

    preferred = (
        root / "plots" / "nominal" / "nominal_indicator_dotplots"
        / "nominal_indicator_values.csv"
    )
    if preferred.is_file():
        return preferred

    candidates = list(root.glob("plots/**/nominal_indicator_values.csv"))
    if not candidates:
        raise FileNotFoundError(
            "No nominal_indicator_values.csv found. Expected location: "
            f"{preferred}"
        )
    if len(candidates) > 1:
        choices = "\n  - ".join(str(path) for path in candidates)
        raise RuntimeError(
            "Multiple nominal indicator files found; use --nominal-file:\n  - "
            + choices
        )
    return candidates[0]


def read_nominal_values(path: Path) -> pd.DataFrame:
    """Read and validate one nominal value per plan."""
    nominal = pd.read_csv(path)
    scenario_column = next(
        (column for column in nominal.columns if column.casefold() in {"scenario", "plan"}),
        None,
    )
    if scenario_column is None:
        raise ValueError(
            f"{path} must contain a 'Scenario' or 'Plan' column. "
            f"Columns found: {list(nominal.columns)}"
        )
    nominal = nominal.rename(columns={scenario_column: "Plan"})
    nominal["Plan"] = nominal["Plan"].astype(str).map(plan_label)

    if nominal["Plan"].duplicated().any():
        duplicates = nominal.loc[nominal["Plan"].duplicated(), "Plan"].tolist()
        raise ValueError(f"Duplicated nominal plans in {path}: {duplicates}")

    # Apply the same structural-zero rule to technology-specific nominal values.
    nominal_optional_zero_columns = {
        column for column in INDICATORS
        if column.startswith(("production_share_", "curtailment_", "storage_use_", "NG_"))
    }
    for column in nominal_optional_zero_columns:
        if column not in nominal.columns:
            nominal[column] = 0.0
        else:
            nominal[column] = pd.to_numeric(
                nominal[column], errors="coerce"
            ).fillna(0.0)

    # Both components now exist, even when the corresponding technologies are absent.
    nominal["natural_gas_generation_traditional_ccs"] = (
        nominal["production_share_NGT"] + nominal["production_share_NGT_CCS"]
    )

    for column in ("total_operational_cost", "total_operational_cost_including_carbon", "total_co2_emissions", "total_generation_including_import"):
        if column not in nominal.columns:
            nominal[column] = np.nan
        nominal[column] = pd.to_numeric(nominal[column], errors="coerce")
    nominal_supply = nominal["total_generation_including_import"].where(
        (nominal["total_generation_including_import"] > 0)
        & np.isfinite(nominal["total_generation_including_import"])
    )
    nominal["average_operational_cost_electricity_supply"] = nominal["total_operational_cost"] / nominal_supply
    nominal["average_operational_cost_including_carbon_electricity_supply"] = nominal["total_operational_cost_including_carbon"] / nominal_supply
    nominal["average_emission_factor_electricity_supply"] = nominal["total_co2_emissions"] / nominal_supply

    for indicator in INDICATORS:
        if indicator not in nominal.columns:
            nominal[indicator] = np.nan
        nominal[indicator] = pd.to_numeric(nominal[indicator], errors="coerce")
    return nominal


def nominal_points(
    nominal: pd.DataFrame, indicator: str, plans: list[str], scale: float
) -> tuple[list[float], list[float]]:
    """Return x positions and scaled values for available nominal plans."""
    xs: list[float] = []
    ys: list[float] = []
    indexed = nominal.set_index("Plan")
    for position, plan in enumerate(plans, start=1):
        if plan not in indexed.index:
            print(f"WARNING: nominal value for {plan} is unavailable; marker omitted.")
            continue
        value = indexed.at[plan, indicator]
        if isinstance(value, pd.Series):
            value = value.iloc[0]
        if pd.notna(value) and np.isfinite(float(value)):
            xs.append(float(position))
            ys.append(float(value) * scale)
        else:
            print(f"WARNING: nominal {indicator} is unavailable for {plan}; marker omitted.")
    return xs, ys


def add_nominal_markers(
    ax: plt.Axes, nominal: pd.DataFrame, indicator: str,
    plans: list[str], scale: float
) -> None:
    xs, ys = nominal_points(nominal, indicator, plans, scale)
    if xs:
        ax.scatter(
            xs, ys, marker="D", s=58, facecolor="#FFD700", edgecolor="black",
            linewidth=0.9, zorder=6, label="Nominal case"
        )
        handle = Line2D(
            [0], [0], marker="D", linestyle="None", markersize=7,
            markerfacecolor="#FFD700", markeredgecolor="black",
            label="Nominal case"
        )
        ax.legend(handles=[handle], loc="best", frameon=True)


def safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")


def available_plan_order(data: pd.DataFrame) -> list[str]:
    present = list(dict.fromkeys(data["Plan"].tolist()))
    ordered = [plan for plan in PLAN_ORDER if plan in present]
    ordered.extend(sorted(plan for plan in present if plan not in ordered))
    return ordered


def indicator_arrays(
    data: pd.DataFrame, indicator: str, plans: list[str], scale: float
) -> tuple[list[np.ndarray], list[str]]:
    arrays = []
    valid_plans = []
    for plan in plans:
        values = pd.to_numeric(
            data.loc[data["Plan"] == plan, indicator], errors="coerce"
        ).dropna().to_numpy(dtype=float)
        values = values[np.isfinite(values)] * scale
        if values.size:
            arrays.append(values)
            valid_plans.append(plan)
        else:
            print(f"WARNING: {indicator} has no finite values for {plan}; omitted.")
    return arrays, valid_plans


def style_axes(ax: plt.Axes, title: str, y_label: str) -> None:
    ax.set_title(title, pad=13)
    ax.set_xlabel("Plan")
    ax.set_ylabel(y_label)
    ax.grid(axis="y", alpha=0.28)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", rotation=18)


def create_boxplot(
    arrays: list[np.ndarray], plans: list[str], title: str, y_label: str,
    indicator: str, output_dir: Path, dpi: int,
    nominal: pd.DataFrame, scale: float
) -> Path:
    fig_width = max(8.0, 1.45 * len(plans) + 3.2)
    fig, ax = plt.subplots(figsize=(fig_width, 6.2))
    # Matplotlib renamed `labels` to `tick_labels` in recent versions.
    # Select the supported keyword at runtime for cross-version compatibility.
    label_keyword = (
        "tick_labels"
        if "tick_labels" in inspect.signature(ax.boxplot).parameters
        else "labels"
    )
    box = ax.boxplot(
        arrays,
        **{label_keyword: plans},
        patch_artist=True,
        showfliers=True,
        widths=0.58,
        medianprops={"color": "black", "linewidth": 1.5},
        whiskerprops={"linewidth": 1.0},
        capprops={"linewidth": 1.0},
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.35},
    )
    for patch, plan in zip(box["boxes"], plans):
        patch.set_facecolor(PLAN_COLORS.get(plan, "#808080"))
        patch.set_alpha(0.72)
        patch.set_edgecolor("black")
    style_axes(ax, title, y_label)
    add_nominal_markers(ax, nominal, indicator, plans, scale)
    fig.tight_layout()
    output = output_dir / f"boxplot_{safe_filename(indicator)}.png"
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def create_violin_boxplot(
    arrays: list[np.ndarray], plans: list[str], title: str, y_label: str,
    indicator: str, output_dir: Path, dpi: int,
    nominal: pd.DataFrame, scale: float
) -> Path:
    fig_width = max(8.0, 1.45 * len(plans) + 3.2)
    fig, ax = plt.subplots(figsize=(fig_width, 6.2))
    positions = np.arange(1, len(plans) + 1)
    violin = ax.violinplot(
        arrays,
        positions=positions,
        widths=0.82,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        points=200,
    )
    for body, plan in zip(violin["bodies"], plans):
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

    ax.set_xticks(positions, labels=plans)
    style_axes(ax, title, y_label)
    add_nominal_markers(ax, nominal, indicator, plans, scale)
    fig.tight_layout()
    output = output_dir / f"violin_boxplot_{safe_filename(indicator)}.png"
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def descriptive_statistics(data: pd.DataFrame, plans: list[str]) -> pd.DataFrame:
    rows = []
    for indicator, (_, _, scale) in INDICATORS.items():
        for plan in plans:
            values = pd.to_numeric(
                data.loc[data["Plan"] == plan, indicator], errors="coerce"
            ).dropna()
            values = values[np.isfinite(values)] * scale
            if values.empty:
                continue
            rows.append({
                "indicator": indicator,
                "plan": plan,
                "n": int(values.size),
                "minimum": values.min(),
                "q1": values.quantile(0.25),
                "median": values.median(),
                "mean": values.mean(),
                "q3": values.quantile(0.75),
                "maximum": values.max(),
                "std": values.std(ddof=1),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create separate box plots and violin plots with internal box plots "
            "for GSA operational indicators across plans."
        )
    )
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent,
        help="Morris Results directory. Default: directory containing this script.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Default: <root>/plots/gsa_indicator_distributions.",
    )
    parser.add_argument(
        "--nominal-file", type=Path, default=None,
        help=("Nominal values CSV. Default: <root>/plots/nominal/"
              "nominal_indicator_dotplots/nominal_indicator_values.csv."),
    )
    parser.add_argument("--expected-runs", type=int, default=350)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Morris Results directory not found: {root}")

    frames = []
    sources = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.casefold() == "plots":
            continue
        summary = find_summary_file(child)
        if summary is None:
            continue
        label = plan_label(child.name)
        frame = prepare_plan_data(summary, label, args.expected_runs)
        frames.append(frame)
        sources.append((label, summary, len(frame)))

    if not frames:
        raise FileNotFoundError(
            f"No {SUMMARY_STEM}.csv/.xlsx files found in plan subfolders of {root}."
        )

    data = pd.concat(frames, ignore_index=True)
    plans = available_plan_order(data)
    nominal_file = find_nominal_values_file(root, args.nominal_file)
    nominal = read_nominal_values(nominal_file)
    print(f"Nominal values loaded from: {nominal_file}")
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else root / "plots" / "gsa_indicator_distributions"
    )
    box_dir = output_dir / "boxplots"
    violin_dir = output_dir / "violin_boxplots"
    box_dir.mkdir(parents=True, exist_ok=True)
    violin_dir.mkdir(parents=True, exist_ok=True)

    print("Loaded plans:")
    for label, source, count in sources:
        print(f"  - {label}: {count} scenarios from {source}")

    created = 0
    for indicator, (title, y_label, scale) in INDICATORS.items():
        arrays, valid_plans = indicator_arrays(data, indicator, plans, scale)
        if not arrays:
            print(f"WARNING: {indicator} has no usable values; skipped.")
            continue
        box_output = create_boxplot(
            arrays, valid_plans, title, y_label, indicator, box_dir, args.dpi,
            nominal, scale
        )
        violin_output = create_violin_boxplot(
            arrays, valid_plans, title, y_label, indicator, violin_dir, args.dpi,
            nominal, scale
        )
        print(f"Box plot saved to: {box_output}")
        print(f"Violin plot saved to: {violin_output}")
        created += 2

    stats = descriptive_statistics(data, plans)
    stats_output = output_dir / "gsa_indicator_descriptive_statistics.csv"
    stats.to_csv(stats_output, index=False)

    source_output = output_dir / "processed_sources.csv"
    pd.DataFrame(
        [{"plan": label, "source_file": str(source), "rows": count}
         for label, source, count in sources]
    ).to_csv(source_output, index=False)

    print(f"Descriptive statistics saved to: {stats_output}")
    print(f"Processed sources saved to: {source_output}")
    print(f"Completed: {created} figures created for {len(frames)} plans.")


if __name__ == "__main__":
    main()
