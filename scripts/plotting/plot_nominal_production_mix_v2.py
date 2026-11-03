from pathlib import Path
import argparse
import re

import matplotlib.pyplot as plt
import pandas as pd

# Display names used in the chart, in the preferred scenario order.
CASE_LABELS = {
    "results_PNIEC_nom": "PNIEC 2030",
    "results_DE_nom": "DDS-DE 2040",
    "results_GA_nom": "DDS-GA 2040",
    "results_NUC_nom": "PNIEC-NUC 2050",
    "results_RES_nom": "PNIEC-RES 2050",
}

# More readable technology names. Unknown technologies are formatted automatically.
TECH_LABELS = {
    "Biomass": "Biomass",
    "Biomass_CCS": "Biomass with CCS",
    "Coal": "Coal",
    "NGT": "Natural gas",
    "NGT_CCS": "Natural gas with CCS",
    "Oil": "Oil",
    "SMR": "Nuclear",
    "Geothermal": "Geothermal",
    "Hydro_dam": "Reservoir hydro",
    "Hydro_ror": "Run-of-river hydro",
    "PV_utility": "Solar PV",
    "Wind_onshore": "Onshore wind",
    "Wind_offshore": "Offshore wind",
    "WTE": "Waste-to-energy",
}

# Stable colour mapping. Technologies not listed here use Matplotlib's default palette.
TECH_COLORS = {
    "Coal": "#080808",
    "Oil": "#424605",
    "Natural gas": "#7F8268",
    "Natural gas with CCS": "#75B95A",
    "Nuclear": "#7B61A8",
    "Biomass": "#574713",
    "Biomass with CCS": "#516C1A",
    "Geothermal": "#DC5314",
    "Reservoir hydro": "#2C33B8",
    "Run-of-river hydro": "#1069C3",
    "Solar PV": "#F7E920",
    "Onshore wind": "#36EECA",
    "Offshore wind": "#009389",
    "Waste-to-energy": "#696502",
}

PREFERRED_TECH_ORDER = [
    "Coal",
    "Oil",
    "Natural gas",
    "Natural gas with CCS",
    "Nuclear",
    "Biomass",
    "Biomass with CCS",
    "Geothermal",
    "Reservoir hydro",
    "Run-of-river hydro",
    "Solar PV",
    "Onshore wind",
    "Offshore wind",
    "Waste-to-energy",
]


def normalise_name(value: object) -> str:
    """Convert a raw technology code to an English display label."""
    raw = str(value).strip()
    if raw in TECH_LABELS:
        return TECH_LABELS[raw]
    key = raw.casefold()
    lower_mapping = {str(k).casefold(): v for k, v in TECH_LABELS.items()}
    if key in lower_mapping:
        return lower_mapping[key]
    return re.sub(r"[_-]+", " ", raw).strip().title()


def find_indicator_workbook(results_dir: Path) -> Path:
    """Find the recalculated operational-indicator workbook in one result folder."""
    preferred = results_dir / "operational_indicators_recalculated_new.xlsx"
    if preferred.is_file():
        return preferred

    candidates = sorted(results_dir.glob("operational_indicators*.xlsx"))
    candidates = [p for p in candidates if not p.name.startswith("~$")]
    if not candidates:
        raise FileNotFoundError(
            f"No operational-indicator workbook found in: {results_dir}"
        )
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise RuntimeError(
            f"Multiple operational-indicator workbooks found in {results_dir}: {names}. "
            "Keep only the intended file or rename it to "
            "'operational_indicators_recalculated_new.xlsx'."
        )
    return candidates[0]


def identify_columns(frame: pd.DataFrame) -> tuple[str, str]:
    """Identify technology and production-share columns without assuming column order."""
    lookup = {str(c).strip().casefold(): c for c in frame.columns}

    tech_col = next(
        (lookup[name] for name in ("tech", "technology") if name in lookup),
        None,
    )
    share_col = next(
        (
            lookup[name]
            for name in ("production_share", "production share", "share")
            if name in lookup
        ),
        None,
    )
    if tech_col is None or share_col is None:
        raise ValueError(
            "The 'Production Mix' sheet must contain a technology column "
            "('tech' or 'technology') and a share column ('production_share'). "
            f"Columns found: {list(frame.columns)}"
        )
    return tech_col, share_col


def read_case(results_dir: Path, case_label: str) -> pd.DataFrame:
    workbook = find_indicator_workbook(results_dir)
    frame = pd.read_excel(workbook, sheet_name="Production Mix", engine="openpyxl")
    tech_col, share_col = identify_columns(frame)

    data = frame[[tech_col, share_col]].copy()
    data.columns = ["Technology", "Production share"]
    data["Technology"] = data["Technology"].map(normalise_name)
    data["Production share"] = pd.to_numeric(data["Production share"], errors="coerce")
    data = data.dropna(subset=["Technology", "Production share"])

    # Accept both fractions (0-1) and percentages (0-100).
    if not data.empty and data["Production share"].abs().max() > 1.5:
        data["Production share"] = data["Production share"] / 100.0

    # Merge duplicate labels, e.g. differently capitalised technology codes.
    data = data.groupby("Technology", as_index=False)["Production share"].sum()
    data["Scenario"] = case_label
    data["Source workbook"] = workbook.name
    return data


def ordered_technologies(columns: list[str]) -> list[str]:
    preferred = [name for name in PREFERRED_TECH_ORDER if name in columns]
    remaining = sorted(name for name in columns if name not in preferred)
    return preferred + remaining


def technology_colors(technologies: list[str]) -> list[object]:
    """Return one valid, deterministic colour for every technology."""
    unknown = [tech for tech in technologies if tech not in TECH_COLORS]
    fallback = plt.get_cmap("tab20")
    fallback_colors = {
        tech: fallback(i % fallback.N) for i, tech in enumerate(sorted(unknown))
    }
    return [
        TECH_COLORS[tech] if tech in TECH_COLORS else fallback_colors[tech]
        for tech in technologies
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an English stacked bar chart from nominal Production Mix sheets."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Model_Thesis directory. Default: directory containing this script.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output PNG path. Default: nominal_production_mix.png inside --root.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PNG resolution. Default: 300 dpi.",
    )
    parser.add_argument(
        "--title",
        default="Electricity Production Mix in Nominal Scenarios",
        help="Chart title.",
    )
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Model_Thesis directory not found: {root}")

    frames = []
    missing = []
    for folder, label in CASE_LABELS.items():
        results_dir = root / folder
        if not results_dir.is_dir():
            missing.append(folder)
            continue
        frames.append(read_case(results_dir, label))

    if not frames:
        raise FileNotFoundError(
            f"No recognised nominal result folders were found under {root}. "
            f"Expected folders: {', '.join(CASE_LABELS)}"
        )

    long_data = pd.concat(frames, ignore_index=True)
    scenario_order = [
        label for folder, label in CASE_LABELS.items() if (root / folder).is_dir()
    ]

    plot_data = long_data.pivot_table(
        index="Scenario",
        columns="Technology",
        values="Production share",
        aggfunc="sum",
        fill_value=0.0,
    )
    plot_data = plot_data.reindex(scenario_order)
    plot_data = plot_data[ordered_technologies(list(plot_data.columns))]

    # Small rounding deviations are retained rather than silently renormalised.
    totals = plot_data.sum(axis=1)
    for scenario, total in totals.items():
        if abs(total - 1.0) > 0.02:
            print(
                f"WARNING: production shares for {scenario} sum to {total:.3f}, "
                "not approximately 1.0. The original values are plotted unchanged."
            )

    colors = technology_colors(list(plot_data.columns))
    fig_width = max(9.0, 1.25 * len(plot_data.index) + 4.5)
    fig, ax = plt.subplots(figsize=(fig_width, 6.2))
    plot_data.mul(100).plot(
        kind="bar",
        stacked=True,
        ax=ax,
        width=0.72,
        color=colors,
        edgecolor="white",
        linewidth=0.35,
    )

    ax.set_title(args.title, pad=14)
    ax.set_xlabel("Nominal scenario")
    ax.set_ylabel("Share of electricity production (%)")
    ax.set_ylim(0, max(100.0, plot_data.sum(axis=1).max() * 100 * 1.03))
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(
        title="Technology",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        frameon=False,
    )

    fig.tight_layout()
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else root / "nominal_production_mix.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    data_output = output.with_name(output.stem + "_data.csv")
    plot_data.mul(100).reset_index().to_csv(data_output, index=False)

    print(f"Comparative chart saved to: {output}")
    print(f"Plotted data saved to: {data_output}")

    # Create one additional stacked bar chart for each available scenario.
    # The complete technology set and colour mapping are retained across figures,
    # so every individual chart is directly comparable with the combined chart.
    individual_dir = output.parent / "individual_production_mix"
    individual_dir.mkdir(parents=True, exist_ok=True)

    for scenario in plot_data.index:
        scenario_data = plot_data.loc[[scenario]]
        scenario_percent = scenario_data.mul(100)
        scenario_colors = technology_colors(list(scenario_data.columns))

        individual_fig, individual_ax = plt.subplots(figsize=(8.5, 6.2))
        scenario_percent.plot(
            kind="bar",
            stacked=True,
            ax=individual_ax,
            width=0.55,
            color=scenario_colors,
            edgecolor="white",
            linewidth=0.35,
        )

        individual_ax.set_title(f"Electricity Production Mix: {scenario}", pad=14)
        individual_ax.set_xlabel("Nominal scenario")
        individual_ax.set_ylabel("Share of electricity production (%)")
        individual_ax.set_ylim(
            0,
            max(100.0, float(scenario_data.sum(axis=1).iloc[0]) * 100 * 1.03),
        )
        individual_ax.tick_params(axis="x", rotation=0)
        individual_ax.grid(axis="y", alpha=0.25)
        individual_ax.set_axisbelow(True)
        individual_ax.legend(
            title="Technology",
            bbox_to_anchor=(1.02, 1.0),
            loc="upper left",
            frameon=False,
        )

        individual_fig.tight_layout()
        safe_scenario = re.sub(r"[^A-Za-z0-9]+", "_", scenario).strip("_").lower()
        individual_output = individual_dir / f"production_mix_{safe_scenario}.png"
        individual_fig.savefig(individual_output, dpi=args.dpi, bbox_inches="tight")
        plt.close(individual_fig)
        print(f"Individual chart saved to: {individual_output}")

    if missing:
        print("Skipped missing result folders: " + ", ".join(missing))


if __name__ == "__main__":
    main()
