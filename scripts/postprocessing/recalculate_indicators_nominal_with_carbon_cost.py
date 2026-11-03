# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

RENEWABLES = ("Wind_onshore", "PV_utility", "Hydro_ror", "Hydro_dam")
STORAGE_TECHS = ("BESS", "PHS")
NG_TECHS = ("NG", "NG_CCS")


def load_config(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = path.parent.resolve()
    for key in ("base_model_dir", "factors_csv", "output_dir"):
        if key in cfg:
            p = Path(str(cfg[key])).expanduser()
            cfg[key] = str((base / p).resolve() if not p.is_absolute() else p.resolve())
    return cfg


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def read_nominal_co2_price(model_dir: Path) -> float:
    """Read the nominal CO2 price from model.yaml, in EUR/kgCO2."""
    model_path = find_file_case_insensitive(model_dir, "model.yaml")
    if model_path is None:
        raise FileNotFoundError(f"model.yaml non trovato in {model_dir}")
    model = yaml.safe_load(model_path.read_text(encoding="utf-8")) or {}
    try:
        value = model["run"]["objective_options"]["cost_class"]["co2"]
    except (KeyError, TypeError) as exc:
        raise KeyError(
            "Prezzo CO2 non trovato in model.yaml alla voce "
            "run.objective_options.cost_class.co2"
        ) from exc
    try:
        price = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Prezzo CO2 nominale non numerico: {value!r}") from exc
    if not math.isfinite(price) or price < 0:
        raise ValueError(f"Prezzo CO2 nominale non valido: {price}")
    return price


def value_col(df: pd.DataFrame, preferred: str) -> str:
    if preferred in df.columns:
        return preferred
    candidates = [c for c in df.columns if c.lower() == preferred.lower()]
    if candidates:
        return candidates[0]
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric) == 1:
        return numeric[0]
    raise KeyError(f"Colonna valore {preferred!r} non trovata. Colonne: {list(df.columns)}")


def col(df: pd.DataFrame, *names: str, required: bool = True) -> str | None:
    lookup = {c.lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]
    if required:
        raise KeyError(f"Nessuna delle colonne {names} trovata in {list(df.columns)}")
    return None


def timestep_hours(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series, errors="coerce")
    if ts.notna().sum() < 2:
        return pd.Series(1.0, index=series.index)
    unique = pd.Series(ts.dropna().sort_values().unique())
    diffs = unique.diff().dt.total_seconds().div(3600)
    positive = diffs[diffs > 0]
    default = float(positive.median()) if not positive.empty else 1.0
    mapping = {}
    vals = unique.tolist()
    for i, t in enumerate(vals):
        if i + 1 < len(vals):
            h = (vals[i + 1] - t).total_seconds() / 3600
            mapping[t] = h if h > 0 else default
        else:
            mapping[t] = default
    return ts.map(mapping).fillna(default).astype(float)


def electricity_rows(df: pd.DataFrame, carrier: str) -> pd.DataFrame:
    carrier_col = col(df, "carriers", "carrier", required=False)
    if carrier_col is None:
        return df.copy()
    return df[df[carrier_col].astype(str).str.casefold() == carrier.casefold()].copy()


def is_transmission(tech: str, patterns: tuple[str, ...]) -> bool:
    text = str(tech)
    return ":" in text or any(re.search(p, text, re.I) for p in patterns)


def is_import(tech: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(p, str(tech), re.I) for p in patterns)


def energy_by_tech(prod: pd.DataFrame, carrier: str) -> tuple[pd.DataFrame, float]:
    d = electricity_rows(prod, carrier)
    tech = col(d, "techs", "tech")
    val = value_col(d, "carrier_prod")
    time = col(d, "timesteps", "timestep", required=False)
    d[val] = pd.to_numeric(d[val], errors="coerce").fillna(0.0)
    d["_hours"] = timestep_hours(d[time]) if time else 1.0
    d["_energy"] = d[val] * d["_hours"]
    return d.groupby(tech, as_index=False)["_energy"].sum(), float(d["_hours"].groupby(d[time]).first().sum()) if time else 1.0


def costs_and_emissions(cost: pd.DataFrame) -> tuple[float, float, pd.DataFrame, pd.DataFrame]:
    cost_class = col(cost, "costs", "cost", "cost_class")
    tech = col(cost, "techs", "tech")
    val = value_col(cost, "cost_var")
    d = cost.copy()
    d[val] = pd.to_numeric(d[val], errors="coerce").fillna(0.0)
    cls = d[cost_class].astype(str).str.casefold()
    monetary_mask = cls.str.contains(r"monetary|money", regex=True)
    emission_mask = cls.str.contains(r"emission|co2", regex=True)
    if not monetary_mask.any():
        raise ValueError(f"Classe monetary non trovata in {sorted(d[cost_class].astype(str).unique())}")
    if not emission_mask.any():
        raise ValueError(f"Classe emission/co2 non trovata in {sorted(d[cost_class].astype(str).unique())}")
    money = d.loc[monetary_mask].groupby(tech, as_index=False)[val].sum().rename(columns={val: "operational_cost"})
    emis = d.loc[emission_mask].groupby(tech, as_index=False)[val].sum().rename(columns={val: "co2_emissions"})
    return float(money.operational_cost.sum()), float(emis.co2_emissions.sum()), money, emis


def capacity_table(path: Path, preferred: str) -> pd.DataFrame:
    d = read_csv(path)
    loc = col(d, "locs", "loc")
    tech = col(d, "techs", "tech")
    val = value_col(d, preferred)
    out = d[[loc, tech, val]].copy()
    out.columns = ["loc", "tech", "capacity"]
    out["capacity"] = pd.to_numeric(out["capacity"], errors="coerce").fillna(0.0)
    return out


def production_indicators(prod: pd.DataFrame, carrier: str, import_patterns: tuple[str, ...], trans_patterns: tuple[str, ...]):
    by_tech, horizon = energy_by_tech(prod, carrier)
    by_tech.columns = ["tech", "generation"]
    by_tech["is_storage"] = by_tech.tech.isin(STORAGE_TECHS)
    by_tech["is_transmission"] = by_tech.tech.map(lambda x: is_transmission(x, trans_patterns))
    by_tech["is_import"] = by_tech.tech.map(lambda x: is_import(x, import_patterns))
    generation = by_tech[~by_tech.is_storage & ~by_tech.is_transmission].copy()
    domestic = generation[~generation.is_import].copy()
    denominator = float(domestic.generation.sum())
    generation["production_share"] = np.where(denominator != 0, generation.generation / denominator, np.nan)
    domestic["production_share"] = np.where(denominator != 0, domestic.generation / denominator, np.nan)
    imports = float(generation.loc[generation.is_import, "generation"].sum())
    total_supply = denominator + imports
    summary = {
        "domestic_generation": denominator,
        "import_generation": imports,
        "total_generation_including_import": total_supply,
        "import_dependence": imports / total_supply if total_supply else np.nan,
    }
    for tech in NG_TECHS:
        amount = float(domestic.loc[domestic.tech == tech, "generation"].sum())
        summary[f"{tech}_generation"] = amount
        summary[f"{tech}_share"] = amount / denominator if denominator else np.nan
    summary["NG_aggregate_generation"] = summary["NG_generation"] + summary["NG_CCS_generation"]
    summary["NG_aggregate_share"] = summary["NG_aggregate_generation"] / denominator if denominator else np.nan
    return by_tech, domestic[["tech", "generation", "production_share"]], summary, horizon


def storage_use(prod: pd.DataFrame, storage_caps: pd.DataFrame, carrier: str) -> pd.DataFrame:
    by_tech, _ = energy_by_tech(prod, carrier)
    by_tech.columns = ["tech", "discharged_energy"]
    caps = storage_caps.groupby("tech", as_index=False).capacity.sum().rename(columns={"capacity": "storage_capacity"})
    out = pd.DataFrame({"tech": list(STORAGE_TECHS)}).merge(by_tech, on="tech", how="left").merge(caps, on="tech", how="left").fillna(0.0)
    out["equivalent_full_cycles"] = np.where(out.storage_capacity > 0, out.discharged_energy / out.storage_capacity, np.nan)
    return out


def canonical_link(loc: str, tech: str) -> tuple[str, str, str]:
    text = str(tech)
    family, other = text.split(":", 1) if ":" in text else (text, text)
    a, b = sorted((str(loc), str(other)))
    return family, a, b


def transmission_use(prod: pd.DataFrame, energy_caps: pd.DataFrame, carrier: str, horizon: float, trans_patterns: tuple[str, ...]):
    d = electricity_rows(prod, carrier)
    loc = col(d, "locs", "loc")
    tech = col(d, "techs", "tech")
    val = value_col(d, "carrier_prod")
    time = col(d, "timesteps", "timestep", required=False)
    d = d[d[tech].map(lambda x: is_transmission(x, trans_patterns))].copy()
    d[val] = pd.to_numeric(d[val], errors="coerce").fillna(0.0)
    d["_hours"] = timestep_hours(d[time]) if time else 1.0
    d["transmitted_energy"] = d[val].clip(lower=0) * d["_hours"]
    if d.empty:
        return pd.DataFrame(), {"transmission_use_aggregate": np.nan}
    keys = d.apply(lambda r: canonical_link(r[loc], r[tech]), axis=1, result_type="expand")
    keys.columns = ["family", "end_a", "end_b"]
    d = pd.concat([d.reset_index(drop=True), keys.reset_index(drop=True)], axis=1)
    flows = d.groupby(["family", "end_a", "end_b"], as_index=False).transmitted_energy.sum()
    c = energy_caps[energy_caps.tech.map(lambda x: is_transmission(x, trans_patterns))].copy()
    keys = c.apply(lambda r: canonical_link(r["loc"], r["tech"]), axis=1, result_type="expand")
    keys.columns = ["family", "end_a", "end_b"]
    c = pd.concat([c.reset_index(drop=True), keys.reset_index(drop=True)], axis=1)
    # Una capacità fisica è normalmente esportata alle due estremità: max evita il doppio conteggio.
    caps = c.groupby(["family", "end_a", "end_b"], as_index=False).capacity.max()
    out = flows.merge(caps, on=["family", "end_a", "end_b"], how="outer")
    out["transmission_use"] = np.where(out.capacity > 0, out.transmitted_energy / (out.capacity * horizon), np.nan)
    cap_total = float(out.capacity.fillna(0).sum())
    energy_total = float(out.transmitted_energy.fillna(0).sum())
    summary = {
        "transmitted_energy_total": energy_total,
        "transmission_capacity_total": cap_total,
        "transmission_use_aggregate": energy_total / (cap_total * horizon) if cap_total and horizon else np.nan,
    }
    return out, summary


def find_file_case_insensitive(directory: Path, filename: str) -> Path | None:
    """Return a file in *directory* matching *filename* without case sensitivity."""
    if not directory.exists():
        return None
    target = filename.casefold()
    return next((p for p in directory.iterdir() if p.is_file() and p.name.casefold() == target), None)


def discover_resource_specs(model_dir: Path, loc_constraints_file: str) -> dict[tuple[str, str], str]:
    config_dir = model_dir / "Model_config"
    path = find_file_case_insensitive(config_dir, loc_constraints_file)
    if path is None:
        return {}
    root = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    found: dict[tuple[str, str], str] = {}
    def walk(obj: Any, path_parts: list[str]):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).casefold() == "resource" and isinstance(v, str):
                    loc = next((x for x in path_parts if x in {"Calabria","Centro_Nord","Centro_Sud","Nord","Sardegna","Sicilia","Sud"}), None)
                    tech = next((x for x in path_parts if x in RENEWABLES), None)
                    if loc and tech:
                        found[(loc, tech)] = v
                walk(v, path_parts + [str(k)])
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, path_parts + [str(i)])
    walk(root, [])
    return found

def parse_file_resource(spec: str) -> tuple[str, str] | None:
    m = re.search(r"file\s*=\s*([^:]+):(.+)$", str(spec).strip())
    return (m.group(1).strip(), m.group(2).strip()) if m else None


def load_profile(csv_path: Path, column: str) -> tuple[pd.Series, pd.Series]:
    d = read_csv(csv_path)
    if column not in d.columns:
        raise KeyError(f"Colonna {column!r} non trovata in {csv_path}")
    time_col = next((c for c in d.columns if c.lower() in {"timesteps", "timestep", "datetime", "date", "time"}), d.columns[0])
    return pd.to_datetime(d[time_col], errors="coerce"), pd.to_numeric(d[column], errors="coerce").fillna(0.0)


def curtailment(prod: pd.DataFrame, caps: pd.DataFrame, carrier: str, model_dir: Path, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    specs = discover_resource_specs(model_dir, cfg.get("location_constraints_file", "Location_Constraints.yaml"))
    d = electricity_rows(prod, carrier)
    loc_c, tech_c, val_c = col(d, "locs", "loc"), col(d, "techs", "tech"), value_col(d, "carrier_prod")
    time_c = col(d, "timesteps", "timestep", required=False)
    d[val_c] = pd.to_numeric(d[val_c], errors="coerce").fillna(0.0)
    d["_hours"] = timestep_hours(d[time_c]) if time_c else 1.0
    rows = []
    ts_dir = model_dir / cfg.get("timeseries_subdir", "Timeseries")
    for tech in RENEWABLES:
        actual = float((d.loc[d[tech_c] == tech, val_c] * d.loc[d[tech_c] == tech, "_hours"]).sum())
        potential = 0.0
        valid = True
        for _, cr in caps[caps.tech == tech].iterrows():
            spec = parse_file_resource(specs.get((str(cr["loc"]), tech), ""))
            if not spec:
                warnings.append(f"Curtailment {tech}: resource file non trovato per {cr['loc']}")
                valid = False
                continue
            file_name, column = spec
            p = ts_dir / file_name
            try:
                times, profile = load_profile(p, column)
                hours = timestep_hours(times)
                potential += float(cr.capacity * (profile.clip(lower=0) * hours).sum())
            except Exception as exc:
                warnings.append(f"Curtailment {tech}, {cr['loc']}: {exc}")
                valid = False
        curtailed = potential - actual if valid else np.nan
        share = curtailed / potential if valid and potential > 0 else np.nan
        rows.append({"tech": tech, "actual_generation": actual, "potential_generation": potential if valid else np.nan, "curtailed_energy": curtailed, "curtailment_share": share, "valid": valid})
    out = pd.DataFrame(rows)
    ok = out[out.valid & out.potential_generation.notna()]
    aggregate_potential = float(ok.potential_generation.sum())
    aggregate_actual = float(ok.actual_generation.sum())
    aggregate = {"tech": "AGGREGATE", "actual_generation": aggregate_actual, "potential_generation": aggregate_potential, "curtailed_energy": aggregate_potential - aggregate_actual, "curtailment_share": (aggregate_potential - aggregate_actual) / aggregate_potential if aggregate_potential else np.nan, "valid": len(ok) == len(RENEWABLES)}
    return pd.concat([out, pd.DataFrame([aggregate])], ignore_index=True), warnings


def atomic_csv(df: pd.DataFrame, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


CASE_TO_RESULTS = {
    "dds_de_2040_nominal": "results_DE_nom",
    "dds_ga_2040_nominal": "results_GA_nom",
    "pniec2030_nominal": "results_PNIEC_nom",
    "pniecnuc2050_nominal": "results_NUC_nom",
    "pniecres2050_nominal": "results_RES_nom",
}

REQUIRED_RESULT_FILES = (
    "results_carrier_prod.csv",
    "results_cost_var.csv",
    "results_energy_cap.csv",
    "results_storage_cap.csv",
)


def infer_results_dir(model_dir: Path) -> Path:
    """Map the current nominal-model directory to its sibling results directory."""
    key = model_dir.name.casefold()
    if key not in CASE_TO_RESULTS:
        known = ", ".join(sorted(CASE_TO_RESULTS))
        raise ValueError(
            f"Cartella modello non riconosciuta: {model_dir.name!r}. "
            f"Nomi supportati: {known}. Usa --results-dir per indicare manualmente i risultati."
        )
    thesis_model_dir = model_dir.parent
    return thesis_model_dir / "Model_Thesis" / CASE_TO_RESULTS[key]


def locate_result_files(results_dir: Path) -> Path:
    """Find the single directory containing all required Calliope CSV exports."""
    candidates = [results_dir, results_dir / "calliope_results"]
    candidates.extend(p.parent for p in results_dir.rglob("results_carrier_prod.csv"))
    valid = []
    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if all((candidate / name).is_file() for name in REQUIRED_RESULT_FILES):
            valid.append(candidate)
    if not valid:
        missing = ", ".join(REQUIRED_RESULT_FILES)
        raise FileNotFoundError(
            f"Nessuna cartella sotto {results_dir} contiene tutti i file richiesti: {missing}"
        )
    if len(valid) > 1:
        choices = "\n - ".join(str(p) for p in valid)
        raise RuntimeError(
            "Trovati più set completi di risultati. Specifica quello corretto con --results-dir:\n - "
            + choices
        )
    return valid[0]


def main():
    ap = argparse.ArgumentParser(
        description="Ricalcola gli indicatori per un singolo caso nominale Calliope."
    )
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Cartella del modello nominale; default: cartella contenente lo script.",
    )
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Override della cartella dei risultati. Normalmente viene dedotta dal nome del modello.",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="File Excel di output; default: operational_indicators_recalculated_new.xlsx nella cartella risultati.",
    )
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--carrier", default="Electricity")
    ap.add_argument("--location-constraints-file", default="Location_Constraints.yaml")
    ap.add_argument("--timeseries-subdir", default="Timeseries")
    args = ap.parse_args()

    model_dir = args.model_dir.expanduser().resolve()
    if not model_dir.is_dir():
        raise NotADirectoryError(f"Cartella modello inesistente: {model_dir}")

    results_root = (
        args.results_dir.expanduser().resolve()
        if args.results_dir is not None
        else infer_results_dir(model_dir).resolve()
    )
    if not results_root.is_dir():
        raise NotADirectoryError(f"Cartella risultati inesistente: {results_root}")

    results = locate_result_files(results_root)
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else results_root / "operational_indicators_recalculated_new.xlsx"
    )
    if output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output già esistente: {output}. Usa --overwrite per sostituirlo."
        )
    output.parent.mkdir(parents=True, exist_ok=True)

    carrier = args.carrier
    import_patterns = (r"^import(?:_|$)", r"importazione", r"foreign")
    trans_patterns = (r"^HV:", r"^Submarine:")
    cfg = {
        "location_constraints_file": args.location_constraints_file,
        "timeseries_subdir": args.timeseries_subdir,
    }

    print(f"Modello:   {model_dir}")
    print(f"Risultati: {results}")
    print(f"Output:    {output}")

    prod = read_csv(results / "results_carrier_prod.csv")
    cost = read_csv(results / "results_cost_var.csv")
    energy_caps = capacity_table(results / "results_energy_cap.csv", "energy_cap")
    storage_caps = capacity_table(results / "results_storage_cap.csv", "storage_cap")

    total_cost, total_co2, cost_by_tech, co2_by_tech = costs_and_emissions(cost)
    co2_price_eur_per_kg = read_nominal_co2_price(model_dir)
    co2_price_eur_per_t = co2_price_eur_per_kg * 1000.0
    total_carbon_cost = total_co2 * co2_price_eur_per_kg
    total_cost_including_carbon = total_cost + total_carbon_cost
    raw_mix, mix, ps, horizon = production_indicators(
        prod, carrier, import_patterns, trans_patterns
    )
    storage = storage_use(prod, storage_caps, carrier)
    transmission, trans_summary = transmission_use(
        prod, energy_caps, carrier, horizon, trans_patterns
    )
    curt, curt_warnings = curtailment(prod, energy_caps, carrier, model_dir, cfg)

    summary = {
        "case": model_dir.name,
        "results_folder": results_root.name,
        "co2_price_eur_per_kg": co2_price_eur_per_kg,
        "co2_price_eur_per_t": co2_price_eur_per_t,
        "total_operational_cost": total_cost,
        "total_co2_emissions": total_co2,
        "total_carbon_cost": total_carbon_cost,
        "total_operational_cost_including_carbon": total_cost_including_carbon,
        **ps,
        **trans_summary,
    }
    for row in storage.itertuples(index=False):
        summary[f"storage_use_{row.tech}"] = row.equivalent_full_cycles
    for row in mix.itertuples(index=False):
        summary[f"production_share_{row.tech}"] = row.production_share
    for row in curt.itertuples(index=False):
        summary[f"curtailment_{row.tech}"] = row.curtailment_share

    formulas = pd.DataFrame([
        ["storage_use_s", "sum_t,l Electricity production(s,l,t)*dt / sum_l storage_cap(s,l)", "Equivalent full discharge cycles"],
        ["transmission_use_k", "transmitted_energy_k / (physical_capacity_k * horizon_hours)", "Physical link capacity uses max of duplicated directional endpoint capacities"],
        ["transmission_use_aggregate", "sum_k transmitted_energy_k / (sum_k physical_capacity_k * horizon_hours)", "Capacity-weighted aggregate"],
        ["curtailment_r", "(potential_generation_r - actual_generation_r) / potential_generation_r", "Potential = sum_l,t energy_cap(r,l)*resource_profile(r,l,t)*dt"],
        ["curtailment_AGGREGATE", "sum_r curtailed_energy_r / sum_r potential_generation_r", "Potential-generation-weighted aggregate"],
        ["total_carbon_cost", "total_co2_emissions * co2_price_eur_per_kg", "CO2 price read from model.yaml: run.objective_options.cost_class.co2"],
        ["total_operational_cost_including_carbon", "total_operational_cost + total_carbon_cost", "Monetary operational cost including the monetised CO2 component"],
    ], columns=["indicator", "formula", "note"])
    warnings_df = pd.DataFrame({"warning": curt_warnings})

    temporary = output.with_name(output.stem + ".tmp" + output.suffix)
    with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
        pd.DataFrame([summary]).to_excel(writer, sheet_name="Summary", index=False)
        mix.to_excel(writer, sheet_name="Production Mix", index=False)
        raw_mix.to_excel(writer, sheet_name="All Production", index=False)
        cost_by_tech.to_excel(writer, sheet_name="Operational Cost", index=False)
        co2_by_tech.to_excel(writer, sheet_name="CO2 Emissions", index=False)
        storage.to_excel(writer, sheet_name="Storage Use", index=False)
        transmission.to_excel(writer, sheet_name="Transmission Use", index=False)
        curt.to_excel(writer, sheet_name="Curtailment", index=False)
        formulas.to_excel(writer, sheet_name="Definitions", index=False)
        warnings_df.to_excel(writer, sheet_name="Warnings", index=False)
    temporary.replace(output)

    if curt_warnings:
        print(f"Completato con {len(curt_warnings)} avvisi sul curtailment.")
        for warning in curt_warnings:
            print(f"WARNING: {warning}")
    else:
        print("Completato senza avvisi.")
    print(f"Indicatori salvati in: {output}")


if __name__ == "__main__":
    main()
