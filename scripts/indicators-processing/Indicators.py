# -*- coding: utf-8 -*-
"""
Created on Wed Feb 14 17:05:48 2024

@author: baioc
"""
# %%

"""
Created on Wed Feb 14 17:05:48 2024

@author: baioc
"""
# %%



import os
import yaml
import pandas as pd
from pathlib import Path


# CONFIG


BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "Results"
CONFIG_DIR = BASE_DIR / "Model_config"
TIMESERIES_DIR = BASE_DIR / "Timeseries"

CARRIER_PROD_CSV = os.path.join(RESULTS_DIR, "results_carrier_prod.csv")
COST_VAR_CSV     = os.path.join(RESULTS_DIR, "results_cost_var.csv")

LOCATION_CONSTRAINTS_YAML = os.path.join(CONFIG_DIR, "Location_Constraints.yaml")
TRANSMISSION_LINKS_YAML   = os.path.join(CONFIG_DIR, "Transmission_links.yaml")

OUTPUT_XLSX = os.path.join(RESULTS_DIR, "operational_indicators.xlsx")

CARRIER = "Electricity"

STORAGE_TECHS = {"BESS", "PHS"}


BESS_ENERGY_CAP_RATIO = 0.25


RESOURCE_FILES = {
    "PV_farm_utility": "Solar.csv",
    "PV_rooftop_utility": "Solar.csv",
    "Wind_onshore_PP": "Wind_onshore.csv",
    "Hydro_dam_PP": "Hydro.csv",
    "Hydro_ror_PP": "Hydro.csv",
}


def is_transmission(tech: str) -> bool:
    return tech.startswith("HV:") or tech.startswith("Submarine:")


# 1) TOTAL OPERATIVE COSTS


def total_operative_costs(cost_var_path=COST_VAR_CSV):
    
    df = pd.read_csv(cost_var_path)
    monetary = df[df["costs"] == "monetary"]

    total = monetary["cost_var"].sum()
    by_tech = (
        monetary.groupby("techs")["cost_var"].sum()
        .sort_values(ascending=False)
        .rename("Operative Cost")
        .reset_index()
        .rename(columns={"techs": "Technology"})
    )
    return total, by_tech



# 2) TOTAL CO2 EMISSIONS


def total_co2_emissions(cost_var_path=COST_VAR_CSV):
    
    df = pd.read_csv(cost_var_path)
    co2 = df[df["costs"] == "co2"]

    total = co2["cost_var"].sum()
    by_tech = (
        co2.groupby("techs")["cost_var"].sum()
        .sort_values(ascending=False)
        .rename("CO2 Emissions")
        .reset_index()
        .rename(columns={"techs": "Technology"})
    )
    return total, by_tech



# 3) PRODUCTION MIX (solo Powerplants + Import)


def production_mix(carrier_prod_path=CARRIER_PROD_CSV, carrier=CARRIER):
    df = pd.read_csv(carrier_prod_path)
    elec = df[df["carriers"] == carrier].copy()

    exclude = set(STORAGE_TECHS)
    exclude |= {t for t in elec["techs"].unique() if is_transmission(t)}

    prod = elec[~elec["techs"].isin(exclude)]

    by_tech = (
        prod.groupby("techs")["carrier_prod"].sum()
        .sort_values(ascending=False)
        .rename("Total Production (kWh)")
        .reset_index()
        .rename(columns={"techs": "Technology"})
    )
    total = by_tech["Total Production (kWh)"].sum()
    by_tech["Share (%)"] = (by_tech["Total Production (kWh)"] / total * 100).round(2)

    by_loc_tech = (
        prod.groupby(["locs", "techs"])["carrier_prod"].sum()
        .reset_index()
        .rename(columns={"locs": "Location", "techs": "Technology",
                          "carrier_prod": "Total Production (kWh)"})
        .sort_values(["Technology", "Location"])
    )
    by_loc_tech["Share (%)"] = (by_loc_tech["Total Production (kWh)"] / total * 100).round(2)

    return by_tech, by_loc_tech




def load_location_capacities(location_constraints_path=LOCATION_CONSTRAINTS_YAML,
                              bess_energy_cap_ratio=BESS_ENERGY_CAP_RATIO):

    with open(location_constraints_path, "r") as f:
        locations = yaml.safe_load(f)["locations"]

    rows = []
    for loc, loc_data in locations.items():
        techs = (loc_data or {}).get("techs", {}) or {}
        for tech, tech_data in techs.items():
            constraints = (tech_data or {}).get("constraints", {}) or {}
            energy_cap = constraints.get("energy_cap_equals")
            storage_cap = constraints.get("storage_cap_equals")

            if energy_cap is None and tech == "BESS" and storage_cap is not None \
                    and bess_energy_cap_ratio is not None:
                energy_cap = bess_energy_cap_ratio * storage_cap

            rows.append({"Location": loc, "Technology": tech,
                         "Energy_Cap_kW": energy_cap, "Storage_Cap_kWh": storage_cap})

    return pd.DataFrame(rows)


def load_transmission_capacities(transmission_links_path=TRANSMISSION_LINKS_YAML):
    
    with open(transmission_links_path, "r") as f:
        data = yaml.safe_load(f)

    links = data.get("links", {}) or {}
    rows = []
    for link_key, link_data in links.items():
        loc_a, loc_b = [s.strip() for s in link_key.split(",")]
        link_techs = (link_data or {}).get("techs", {}) or {}
        for tech_type, tech_data in link_techs.items():
            cap = ((tech_data or {}).get("constraints", {}) or {}).get("energy_cap_equals")
            if cap is None:
                continue
            rows.append({"Location": loc_a, "Technology": f"{tech_type}:{loc_b}",
                         "Energy_Cap_kW": cap, "Storage_Cap_kWh": None})
            rows.append({"Location": loc_b, "Technology": f"{tech_type}:{loc_a}",
                         "Energy_Cap_kW": cap, "Storage_Cap_kWh": None})

    return pd.DataFrame(rows)


def load_all_capacities():
    loc_cap = load_location_capacities()
    trans_cap = load_transmission_capacities()
    return pd.concat([loc_cap, trans_cap], ignore_index=True)




def capacity_factor(carrier_prod_path, techs, capacity_df, carrier=CARRIER):

    df = pd.read_csv(carrier_prod_path)
    elec = df[(df["carriers"] == carrier) & (df["techs"].isin(techs))]
    n_hours = elec["timesteps"].nunique()

    prod = (
        elec.groupby(["locs", "techs"])["carrier_prod"].sum()
        .reset_index()
        .rename(columns={"locs": "Location", "techs": "Technology",
                          "carrier_prod": "Total Output (kWh)"})
    )

    merged = prod.merge(capacity_df, on=["Location", "Technology"], how="left")

    missing = merged[merged["Energy_Cap_kW"].isna()]
    if not missing.empty:
        print(f"[AVVISO] Capacità mancante per {len(missing)} coppie (Location, Technology) "
              f"— capacity factor non calcolato per queste righe:")
        print(missing[["Location", "Technology"]].to_string(index=False))

    merged["Capacity Factor"] = merged["Total Output (kWh)"] / (merged["Energy_Cap_kW"] * n_hours)
    return merged


def storage_use(carrier_prod_path=CARRIER_PROD_CSV, capacity_df=None):
    if capacity_df is None:
        capacity_df = load_all_capacities()
    return capacity_factor(carrier_prod_path, STORAGE_TECHS, capacity_df)


def transmission_use(carrier_prod_path=CARRIER_PROD_CSV, capacity_df=None):
    if capacity_df is None:
        capacity_df = load_all_capacities()
    df = pd.read_csv(carrier_prod_path)
    trans_techs = sorted({t for t in df["techs"].unique() if is_transmission(t)})
    return capacity_factor(carrier_prod_path, trans_techs, capacity_df)



CURTAILABLE_TECHS = {
    "PV_utility",
    "Wind_onshore",
}


def load_resource_references(location_constraints_path=LOCATION_CONSTRAINTS_YAML):
   
    with open(location_constraints_path, "r") as f:
        locations = yaml.safe_load(f)["locations"]

    rows = []
    for loc, loc_data in locations.items():
        techs = (loc_data or {}).get("techs", {}) or {}
        for tech, tech_data in techs.items():
            if tech not in CURTAILABLE_TECHS:
                continue
            constraints = (tech_data or {}).get("constraints", {}) or {}
            resource = constraints.get("resource")
            if not resource or not str(resource).startswith("file="):
                continue
            file_part = str(resource)[len("file="):]
            if ":" in file_part:
                res_file, res_col = file_part.split(":", 1)
            else:
                res_file, res_col = file_part, loc
            rows.append({"Location": loc, "Technology": tech,
                         "Resource_File": res_file, "Resource_Column": res_col})

    return pd.DataFrame(rows)


def _load_resource_timeseries(path):
    
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index)
    return df


def curtailment(carrier_prod_path=CARRIER_PROD_CSV, capacity_df=None,
                 resource_files: dict = None, timeseries_dir=TIMESERIES_DIR,
                 carrier=CARRIER, location_constraints_path=LOCATION_CONSTRAINTS_YAML):
   
    if resource_files is None:
        resource_files = RESOURCE_FILES
    if capacity_df is None:
        capacity_df = load_all_capacities()

    refs = load_resource_references(location_constraints_path)

    prod_df = pd.read_csv(carrier_prod_path)
    prod_df = prod_df[prod_df["carriers"] == carrier]
    prod_df["timesteps"] = pd.to_datetime(prod_df["timesteps"])

    # Cache dei file di risorsa già caricati, per non rileggerli ad ogni riga
    loaded_files = {}
    results = []
    skipped_missing_file = set()

    for _, ref in refs.iterrows():
        loc, tech = ref["Location"], ref["Technology"]
        res_file, res_col = ref["Resource_File"], ref["Resource_Column"]

        res_path = os.path.join(timeseries_dir, res_file)
       
        if not os.path.exists(res_path):
            res_path = res_file

        if not os.path.exists(res_path):
            skipped_missing_file.add(f"{tech} (serve {res_file})")
            continue

        if res_path not in loaded_files:
            loaded_files[res_path] = _load_resource_timeseries(res_path)
        resource_ts = loaded_files[res_path]

        if res_col not in resource_ts.columns:
            print(f"[AVVISO] Colonna '{res_col}' non trovata in {res_file} "
                  f"per {loc}/{tech} — riga saltata.")
            continue

        cap_row = capacity_df[(capacity_df["Location"] == loc) &
                               (capacity_df["Technology"] == tech)]
        if cap_row.empty or pd.isna(cap_row["Energy_Cap_kW"].iloc[0]):
            print(f"[AVVISO] Capacità mancante per {loc}/{tech} — curtailment non calcolato.")
            continue
        energy_cap = cap_row["Energy_Cap_kW"].iloc[0]

        potential = (resource_ts[res_col] * energy_cap).sum()

        actual = prod_df.loc[(prod_df["locs"] == loc) & (prod_df["techs"] == tech),
                              "carrier_prod"].sum()

        curt = potential - actual
        curt_pct = (curt / potential * 100) if potential > 0 else 0.0

        results.append({
            "Location": loc, "Technology": tech,
            "Potential Production (kWh)": potential,
            "Actual Production (kWh)": actual,
            "Curtailment (kWh)": curt,
            "Curtailment (%)": round(curt_pct, 2),
        })

    if skipped_missing_file:
        print("[AVVISO] Tech saltate per file di risorsa mancante:")
        for s in sorted(skipped_missing_file):
            print(f"  - {s}")

    return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    opex_total, opex_by_tech = total_operative_costs()
    co2_total, co2_by_tech = total_co2_emissions()
    prod_by_tech, prod_by_loc_tech = production_mix()

    capacity_df = load_all_capacities()
    storage_cf = storage_use(capacity_df=capacity_df)
    transmission_cf = transmission_use(capacity_df=capacity_df)
    curt = curtailment(capacity_df=capacity_df)

    print(f"Total operative cost: {opex_total:,.2f}")
    print(f"Total CO2 emissions:  {co2_total:,.2f}")

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        pd.DataFrame({"Total Operative Cost": [opex_total]}).to_excel(
            writer, sheet_name="Summary", index=False, startrow=0)
        opex_by_tech.to_excel(writer, sheet_name="Opex by Tech", index=False)

        pd.DataFrame({"Total CO2 Emissions": [co2_total]}).to_excel(
            writer, sheet_name="Summary", index=False, startrow=4)
        co2_by_tech.to_excel(writer, sheet_name="CO2 by Tech", index=False)

        prod_by_tech.to_excel(writer, sheet_name="Production Mix", index=False)
        prod_by_loc_tech.to_excel(writer, sheet_name="Production Mix by Loc", index=False)

        storage_cf.to_excel(writer, sheet_name="Storage Use", index=False)
        transmission_cf.to_excel(writer, sheet_name="Transmission Use", index=False)
        curt.to_excel(writer, sheet_name="Curtailment", index=False)

    print(f"Salvato: {OUTPUT_XLSX}")


if __name__ == "__main__":
    main()
# %%
# %%
