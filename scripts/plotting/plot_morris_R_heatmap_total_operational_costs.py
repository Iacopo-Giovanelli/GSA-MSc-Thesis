#!/usr/bin/env python3
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

PLANS = ["GA", "DE", "PNIEC", "NUC", "RES"]
INDICATOR = "total_operational_cost_including_carbon"
TITLE = "Total operational costs"


def args():
    p = argparse.ArgumentParser(
        description="Heatmap Morris R = mu*/mu*max for total operational costs including carbon"
    )
    for plan in PLANS:
        p.add_argument(
            f"--{plan.lower()}",
            type=Path,
            required=True,
            help=f"Morris mu_star_matrix.csv for {plan}",
        )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("morris_R_heatmap_total_operational_costs"),
    )
    p.add_argument("--filter-threshold", type=float, default=0.1)
    p.add_argument("--annotate", action="store_true")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument(
        "--formats",
        nargs="+",
        choices=["png", "pdf", "svg"],
        default=["png", "pdf"],
    )
    return p.parse_args()


def read_matrix(path, label):
    if not path.is_file():
        raise FileNotFoundError(f"{label}: file non trovato: {path}")

    df = pd.read_csv(path)
    df.columns = df.columns.astype(str).str.strip()

    factor_col = next(
        (c for c in ["factor", "Factor", "name", "parameter"] if c in df.columns),
        None,
    )
    if factor_col is None:
        raise KeyError(f"{label}: manca la colonna factor. Colonne: {list(df.columns)}")

    df[factor_col] = df[factor_col].astype(str).str.strip()
    if df[factor_col].duplicated().any():
        raise ValueError(f"{label}: fattori duplicati")

    return df.set_index(factor_col)


def numeric(df, col, label):
    if col not in df.columns:
        raise KeyError(f"{label}: colonna '{col}' assente. Colonne: {list(df.columns)}")

    s = pd.to_numeric(df[col], errors="coerce")
    if s.isna().any() or (s < 0).any():
        raise ValueError(f"{label}: valori mu_star non validi in '{col}'")

    s.name = col
    return s.astype(float)


def relative(s):
    maximum = float(s.max())
    return s * 0.0 if maximum <= 0 else s / maximum


def plot(matrix, title, stem, annotate, formats, dpi):
    nr, nc = matrix.shape
    fig, ax = plt.subplots(
        figsize=(max(11, 0.52 * nc + 3.2), max(4.2, 0.62 * nr + 2)),
        constrained_layout=True,
    )

    im = ax.imshow(
        matrix.to_numpy(float),
        cmap="viridis",
        norm=Normalize(0, 1),
        aspect="auto",
    )

    ax.set_xticks(
        range(nc),
        matrix.columns,
        rotation=45,
        ha="right",
        rotation_mode="anchor",
        fontsize=9,
    )
    ax.set_yticks(range(nr), matrix.index, fontsize=10)
    ax.set_xlabel("Uncertain factor")
    ax.set_ylabel("National plan")
    ax.set_title(title, pad=12)

    ax.set_xticks(np.arange(-0.5, nc, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nr, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    colorbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    colorbar.set_label(r"Relative importance, $R=\mu^*/\mu^*_{\max}$")

    if annotate:
        for i in range(nr):
            for j in range(nc):
                value = matrix.iat[i, j]
                if pd.notna(value):
                    ax.text(
                        j,
                        i,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="white",
                    )

    for extension in formats:
        fig.savefig(
            stem.with_suffix("." + extension),
            dpi=dpi,
            bbox_inches="tight",
        )
    plt.close(fig)


def main():
    a = args()

    if not 0 <= a.filter_threshold <= 1:
        raise ValueError("filter-threshold deve essere in [0,1]")

    paths = {plan: getattr(a, plan.lower()) for plan in PLANS}
    dataframes = {plan: read_matrix(path, plan) for plan, path in paths.items()}

    factors = []
    for df in dataframes.values():
        for factor in df.index:
            if factor not in factors:
                factors.append(factor)

    matrix = pd.DataFrame(index=PLANS, columns=factors, dtype=float)
    log = []

    for plan in PLANS:
        series = numeric(dataframes[plan], INDICATOR, plan)
        relative_series = relative(series)
        matrix.loc[plan, relative_series.index] = relative_series

        log.append(
            {
                "plan": plan,
                "indicator": INDICATOR,
                "source_file": str(paths[plan].resolve()),
                "source_column": series.name,
                "max_mu_star": float(series.max()),
            }
        )

    output = matrix.loc[:, matrix.max(axis=0, skipna=True) >= a.filter_threshold]
    if output.empty:
        raise ValueError(
            f"Nessun fattore raggiunge R >= {a.filter_threshold} per {INDICATOR}"
        )

    a.output_dir.mkdir(parents=True, exist_ok=True)

    output.index.name = "plan"
    output.columns.name = "factor"
    output.to_csv(
        a.output_dir / f"R_heatmap_matrix_{INDICATOR}.csv",
        float_format="%.10g",
    )

    plot(
        output,
        TITLE,
        a.output_dir / f"R_heatmap_{INDICATOR}",
        a.annotate,
        a.formats,
        a.dpi,
    )

    pd.DataFrame(log).to_csv(
        a.output_dir / "calculation_log.csv",
        index=False,
    )

    print(f"Completato: {a.output_dir.resolve()}")
    print(f"Indicatore: {INDICATOR}")
    print(f"Filtro: R >= {a.filter_threshold} in almeno un piano")


if __name__ == "__main__":
    main()
