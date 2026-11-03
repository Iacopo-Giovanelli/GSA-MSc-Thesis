#!/usr/bin/env python3
from pathlib import Path
import argparse, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

PLANS = ["GA", "DE", "PNIEC", "NUC", "RES"]
TITLES = {
    "total_operational_cost": "Total operational costs",
    "total_co2_emissions": r"Total CO$_2$ emissions",
    "natural_gas_dependence": "Natural gas dependence\n(NGT + NGT-CCS share of electricity production)",
    "transmission_capacity_factor": "Transmission capacity factor",
    "bess_equivalent_full_cycles": "BESS equivalent full cycles",
    "dispatchable_capacity_factor": "Dispatchable generation capacity factor",
}
GAS_ALIASES = [
    # Nome effettivo presente nei mu_star_matrix.csv di DE e PNIEC.
    "production_share_NGT",
    # Variante alternativa mantenuta per compatibilita.
    "NGT_production_share",
    "NGT_and_NGT_CCS_production_share",
    "NGT_plus_NGT_CCS_production_share",
    "NGT_NGT_CCS_production_share",
    "production_share_NGT_and_NGT_CCS",
    "production_share_NGT_NGT_CCS",
    "natural_gas_dependence",
    "natural_gas_production_share",
    "mu_star",
    "mu*",
    "Mu_star",
]

def args():
    p = argparse.ArgumentParser(description="Heatmap Morris R = mu*/mu*max")
    for x in PLANS:
        p.add_argument(f"--{x.lower()}", type=Path, required=True,
                       help=f"Main Morris summary/mu-star matrix for {x}")
    p.add_argument("--ga-gas", type=Path, required=True,
                   help="Separate NGT+NGT_CCS Morris matrix for GA")
    p.add_argument("--nuc-gas", type=Path, required=True,
                   help="Separate NGT+NGT_CCS Morris matrix for NUC")
    p.add_argument("--res-gas", type=Path, required=True,
                   help="Separate NGT+NGT_CCS Morris matrix for RES")
    for x in PLANS:
        p.add_argument(
            f"--{x.lower()}-capacity-factors", type=Path, required=True,
            help=f"Capacity-factor mu_star_matrix.csv for {x}"
        )
    p.add_argument("--output-dir", type=Path, default=Path("morris_R_heatmaps"))
    p.add_argument("--filter-threshold", type=float, default=0.1)
    p.add_argument("--annotate", action="store_true")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--formats", nargs="+", choices=["png","pdf","svg"], default=["png","pdf"])
    return p.parse_args()

def read_matrix(path, label):
    if not path.is_file():
        raise FileNotFoundError(f"{label}: file non trovato: {path}")
    df = pd.read_csv(path)
    df.columns = df.columns.astype(str).str.strip()
    factor_col = next((c for c in ["factor","Factor","name","parameter"] if c in df.columns), None)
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

def find_gas(df, label):
    # Match esatto, poi match normalizzato per spazi/maiuscole.
    for col in GAS_ALIASES:
        if col in df.columns:
            return numeric(df, col, label), col
    norm = lambda s: re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")
    alias_norm = {norm(x) for x in GAS_ALIASES}
    for col in df.columns:
        if norm(col) in alias_norm:
            return numeric(df, col, label), col
    raise KeyError(
        f"{label}: indicatore gas non trovato. Colonne: {list(df.columns)}. "
        f"Nomi riconosciuti: {GAS_ALIASES}"
    )

def numeric_alias(df, aliases, label):
    """Return the first available numeric column among accepted aliases."""
    for col in aliases:
        if col in df.columns:
            return numeric(df, col, label), col
    norm = lambda s: re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")
    wanted = {norm(x) for x in aliases}
    for col in df.columns:
        if norm(col) in wanted:
            return numeric(df, col, label), col
    raise KeyError(
        f"{label}: nessuna colonna riconosciuta. Colonne: {list(df.columns)}. "
        f"Alias accettati: {aliases}"
    )

def relative(s):
    m = float(s.max())
    return s * 0.0 if m <= 0 else s / m

def plot(matrix, title, stem, annotate, formats, dpi):
    nr, nc = matrix.shape
    fig, ax = plt.subplots(figsize=(max(11, .52*nc+3.2), max(4.2, .62*nr+2)), constrained_layout=True)
    im = ax.imshow(matrix.to_numpy(float), cmap="viridis", norm=Normalize(0,1), aspect="auto")
    ax.set_xticks(range(nc), matrix.columns, rotation=45, ha="right", rotation_mode="anchor", fontsize=9)
    ax.set_yticks(range(nr), matrix.index, fontsize=10)
    ax.set_xlabel("Uncertain factor"); ax.set_ylabel("National plan"); ax.set_title(title, pad=12)
    ax.set_xticks(np.arange(-.5,nc,1), minor=True); ax.set_yticks(np.arange(-.5,nr,1), minor=True)
    ax.grid(which="minor", color="white", linewidth=.8); ax.tick_params(which="minor", bottom=False, left=False)
    cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.025)
    cb.set_label(r"Relative importance, $R=\mu^*/\mu^*_{\max}$")
    if annotate:
        for i in range(nr):
            for j in range(nc):
                v = matrix.iat[i,j]
                if pd.notna(v): ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=7.5,color="white")
    for ext in formats: fig.savefig(stem.with_suffix("."+ext), dpi=dpi, bbox_inches="tight")
    plt.close(fig)

def main():
    a = args()
    if not 0 <= a.filter_threshold <= 1: raise ValueError("filter-threshold deve essere in [0,1]")
    main_paths = {p:getattr(a,p.lower()) for p in PLANS}
    gas_paths = {"GA":a.ga_gas, "NUC":a.nuc_gas, "RES":a.res_gas}
    main_df = {p:read_matrix(x,p) for p,x in main_paths.items()}
    gas_df = {p:read_matrix(x,f"{p} gas") for p,x in gas_paths.items()}
    capacity_paths = {
        p: getattr(a, f"{p.lower()}_capacity_factors") for p in PLANS
    }
    capacity_df = {
        p: read_matrix(x, f"{p} capacity factors")
        for p, x in capacity_paths.items()
    }

    # Unione ordinata dei fattori presenti nei file principali e separati.
    factors=[]
    for df in list(main_df.values()) + list(gas_df.values()) + list(capacity_df.values()):
        for f in df.index:
            if f not in factors: factors.append(f)
    mats={k:pd.DataFrame(index=PLANS, columns=factors, dtype=float) for k in TITLES}
    log=[]

    for p in PLANS:
        df=main_df[p]; path=main_paths[p]
        cost=numeric(df,"total_operational_cost",p)
        co2=numeric(df,"total_co2_emissions",p)
        # DE e PNIEC: production_share_NGT nel file principale.
        # GA, NUC e RES: indicatore aggregato nel file separato.
        gdf = gas_df[p] if p in gas_df else df
        gpath = gas_paths[p] if p in gas_paths else path
        gas,gcol=find_gas(gdf,f"{p} gas")

        transmission, transmission_col = numeric_alias(
            df,
            ["transmission_use_aggregate", "Transmission_use_aggregate"],
            f"{p} transmission"
        )
        bess, bess_col = numeric_alias(
            df,
            ["BESS_use", "storage_use_BESS", "bess_use"],
            f"{p} BESS"
        )
        capacity_path = capacity_paths[p]
        dispatchable, dispatchable_col = numeric_alias(
            capacity_df[p],
            ["capacity_factor_dispatchable", "dispatchable_capacity_factor"],
            f"{p} dispatchable capacity factor"
        )

        for key,s,source,col in [
            ("total_operational_cost",cost,path,cost.name),
            ("total_co2_emissions",co2,path,co2.name),
            ("natural_gas_dependence",gas,gpath,gcol),
            ("transmission_capacity_factor",transmission,path,transmission_col),
            ("bess_equivalent_full_cycles",bess,path,bess_col),
            ("dispatchable_capacity_factor",dispatchable,capacity_path,dispatchable_col),
        ]:
            r=relative(s); mats[key].loc[p,r.index]=r
            log.append({"plan":p,"indicator":key,"source_file":str(source.resolve()),"source_column":col,"max_mu_star":float(s.max())})

    a.output_dir.mkdir(parents=True,exist_ok=True)
    # I tre indicatori aggiunti successivamente usano una soglia piu selettiva.
    thresholds_by_indicator = {
        "transmission_capacity_factor": 0.2,
        "bess_equivalent_full_cycles": 0.2,
        "dispatchable_capacity_factor": 0.2,
    }

    for key,m in mats.items():
        # Per gli indicatori originali resta la soglia generale, di default 0.1.
        # Per transmission, BESS e dispatchable la soglia e fissata a 0.2.
        threshold = thresholds_by_indicator.get(key, a.filter_threshold)
        out=m.loc[:,m.max(axis=0,skipna=True)>=threshold]
        if out.empty: raise ValueError(f"Nessun fattore raggiunge R >= {threshold} per {key}")
        out.index.name="plan"; out.columns.name="factor"
        out.to_csv(a.output_dir/f"R_heatmap_matrix_{key}.csv",float_format="%.10g")
        plot(out,TITLES[key],a.output_dir/f"R_heatmap_{key}",a.annotate,a.formats,a.dpi)
    pd.DataFrame(log).to_csv(a.output_dir/"calculation_log.csv",index=False)
    print(f"Completato: {a.output_dir.resolve()}")
    print(f"Filtro indicatori originali: R >= {a.filter_threshold} in almeno un piano")
    print("Filtro transmission, BESS e dispatchable: R >= 0.2 in almeno un piano")

if __name__ == "__main__": main()
