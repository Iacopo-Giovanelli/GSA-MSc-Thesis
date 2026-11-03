#!/usr/bin/env python3
from __future__ import annotations
import argparse
import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_INDICATORS = [
    "total_operational_cost",
    "total_operational_cost_including_carbon",
    "total_co2_emissions",
    "production_share_NGT",
    "production_share_NGT_CCS",
    "storage_use_BESS",
    "transmission_use_aggregate",
]
DISPLAY_NAMES = {
    "total_operational_cost": "Total operational cost (excluding carbon cost)",
    "total_operational_cost_including_carbon": "Total operational cost (including carbon cost)",
    "total_co2_emissions": "Total CO2 emissions",
    "production_share_NGT": "NGT production share",
    "production_share_NGT_CCS": "NGT-CCS production share",
    "storage_use_BESS": "BESS storage use",
    "transmission_use_aggregate": "Aggregate transmission use",
}


def safe_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Calculate R = mu_star/max(mu_star), filter R > threshold, and plot seven Morris indicators."
    )
    p.add_argument("mu_star_matrix", type=Path)
    p.add_argument(
        "--output-dir", type=Path, default=Path("morris_relative_importance")
    )
    p.add_argument("--threshold", type=float, default=0.05)
    p.add_argument("--plan-name", default="")
    p.add_argument("--storage-column", default="storage_use_BESS")
    p.add_argument("--dpi", type=int, default=300)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.threshold < 1:
        raise ValueError("--threshold must be in [0, 1).")
    if not args.mu_star_matrix.is_file():
        raise FileNotFoundError(f"Input file not found: {args.mu_star_matrix}")

    out = args.output_dir
    plots_dir = out / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.mu_star_matrix)
    df.columns = df.columns.astype(str).str.strip()
    if "factor" not in df.columns:
        raise KeyError("The input CSV must contain a column named 'factor'.")
    if df["factor"].duplicated().any():
        duplicates = df.loc[df["factor"].duplicated(), "factor"].tolist()
        raise ValueError(f"Duplicated factors found: {duplicates}")

    indicators = [
        args.storage_column if x == "storage_use_BESS" else x for x in BASE_INDICATORS
    ]
    display_names = dict(DISPLAY_NAMES)
    if args.storage_column != "storage_use_BESS":
        display_names[args.storage_column] = args.storage_column

    missing = [x for x in indicators if x not in df.columns]
    if missing:
        print(
            "Warning: indicators absent from input; reported as not applicable with mu-star = 0 and R = 0:"
        )
        for indicator in missing:
            print(f"  - {indicator}")
            df[indicator] = 0.0

    values = df.set_index("factor")[indicators].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any():
        bad = values.columns[values.isna().any()].tolist()
        raise ValueError(f"Missing or non-numeric mu-star values in columns: {bad}")
    if (values < 0).any().any():
        raise ValueError("mu-star values must be non-negative.")

    maxima = values.max(axis=0)
    zero_max = maxima[maxima <= 0].index.tolist()
    r_matrix = values.divide(maxima.replace(0, np.nan), axis=1).fillna(0.0)
    r_matrix.index.name = "factor"
    r_matrix.to_csv(out / "R_matrix_all_factors.csv", float_format="%.10g")

    selected_rows = []
    for indicator in indicators:
        selected = r_matrix.index[r_matrix[indicator] > args.threshold].tolist()
        for factor in selected:
            selected_rows.append(
                {
                    "plan": args.plan_name,
                    "indicator": indicator,
                    "factor": factor,
                    "mu_star": values.loc[factor, indicator],
                    "R": r_matrix.loc[factor, indicator],
                    "threshold": args.threshold,
                }
            )

        plot_df = pd.DataFrame(
            {
                "mu_star": values.loc[selected, indicator],
                "R": r_matrix.loc[selected, indicator],
            }
        ).sort_values("mu_star")
        fig, ax = plt.subplots(
            figsize=(10, max(3.5, 0.48 * max(len(plot_df), 1) + 1.8))
        )
        if plot_df.empty:
            message = (
                "Indicator not available in this plan"
                if indicator in missing
                else f"No factor satisfies R > {args.threshold:.0%}"
            )
            ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
        else:
            bars = ax.barh(plot_df.index, plot_df["mu_star"], color="#4C92C3")
            ax.set_xlabel(r"Mean absolute elementary effect, $\mu^*$")
            ax.set_ylabel("Uncertain factor")
            ax.grid(axis="x", alpha=0.22)
            ax.set_axisbelow(True)
            x_max = float(plot_df["mu_star"].max())
            ax.set_xlim(0, x_max * 1.18 if x_max > 0 else 1)
            for bar, rval in zip(bars, plot_df["R"]):
                ax.text(
                    bar.get_width() + x_max * 0.012,
                    bar.get_y() + bar.get_height() / 2,
                    f"R={rval:.3f}",
                    va="center",
                    fontsize=8,
                )
        title_name = display_names.get(indicator, indicator)
        prefix = f"{args.plan_name} | " if args.plan_name else ""
        ax.set_title(
            f"{prefix}Morris $\\mu^*$: {title_name}\nFactors with R > {args.threshold:.0%}"
        )
        fig.tight_layout()
        fig.savefig(
            plots_dir / f"{safe_filename(indicator)}_R_gt_{args.threshold:g}.png",
            dpi=args.dpi,
        )
        plt.close(fig)

    pd.DataFrame(
        selected_rows,
        columns=["plan", "indicator", "factor", "mu_star", "R", "threshold"],
    ).to_csv(
        out / "selected_factors_by_indicator.csv", index=False, float_format="%.10g"
    )

    selected_matrix = r_matrix.loc[(r_matrix > args.threshold).any(axis=1)].copy()
    if not selected_matrix.empty:
        selected_matrix["max_R_across_7_indicators"] = selected_matrix.max(axis=1)
        selected_matrix = selected_matrix.sort_values(
            "max_R_across_7_indicators", ascending=False
        )
    selected_matrix.to_csv(out / "R_matrix_selected_union.csv", float_format="%.10g")

    summary = pd.DataFrame(
        {
            "plan": args.plan_name,
            "indicator": indicators,
            "indicator_status": [
                "missing_from_input_not_applicable" if x in missing else "available"
                for x in indicators
            ],
            "max_mu_star": [maxima[x] for x in indicators],
            "selected_factor_count": [
                (r_matrix[x] > args.threshold).sum() for x in indicators
            ],
            "zero_maximum": [x in zero_max for x in indicators],
        }
    )
    summary.to_csv(out / "summary.csv", index=False, float_format="%.10g")

    print(f"Completed. Results saved in: {out.resolve()}")
    print(f"Strict threshold: R > {args.threshold} ({args.threshold:.1%})")
    if zero_max:
        print(f"Zero mu-star maximum for {zero_max}; corresponding R values set to 0.")


if __name__ == "__main__":
    main()
