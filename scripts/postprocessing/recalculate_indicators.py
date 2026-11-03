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


def ordered_runs(out: Path) -> pd.DataFrame:
    status_path = out / "run_status.csv"
    design_path = out / "design_selected.csv"
    if status_path.exists():
        d = read_csv(status_path)
    elif design_path.exists():
        d = read_csv(design_path)
    else:
        raise FileNotFoundError(f"Mancano run_status.csv e design_selected.csv in {out}")
    run_col = col(d, "run_id")
    d = d.rename(columns={run_col: "run_id"})
    d.insert(0, "execution_order", np.arange(1, len(d) + 1))
    return d


def discover_resource_specs(model_dir: Path, loc_constraints_file: str) -> dict[tuple[str, str], str]:
    path = model_dir / "Model_config" / loc_constraints_file
    if not path.exists():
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="plan_config.yaml")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    config_path = Path(args.config).resolve()
    cfg = load_config(config_path)
    out = Path(cfg["output_dir"])
    model_dir = Path(cfg["base_model_dir"])
    carrier = cfg.get("carrier", "Electricity")
    pp = cfg.get("indicator_postprocessing", {}) or {}
    import_patterns = tuple(pp.get("import_patterns", [r"^import(?:_|$)", r"importazione", r"foreign"]))
    trans_patterns = tuple(pp.get("transmission_patterns", [r"^HV:", r"^Submarine:"]))
    runs = ordered_runs(out)
    summaries = []
    issues = []
    for r in runs.itertuples(index=False):
        rid = str(r.run_id)
        run_dir = out / "runs" / rid
        results = run_dir / "calliope_results"
        output = run_dir / "operational_indicators_recalculated_new.xlsx"
        if output.exists() and not args.overwrite:
            print(f"SKIP {rid}: output esistente")
            continue
        try:
            prod = read_csv(results / "results_carrier_prod.csv")
            cost = read_csv(results / "results_cost_var.csv")
            energy_caps = capacity_table(results / "results_energy_cap.csv", "energy_cap")
            storage_caps = capacity_table(results / "results_storage_cap.csv", "storage_cap")
            total_cost, total_co2, cost_by_tech, co2_by_tech = costs_and_emissions(cost)
            raw_mix, mix, ps, horizon = production_indicators(prod, carrier, import_patterns, trans_patterns)
            storage = storage_use(prod, storage_caps, carrier)
            transmission, trans_summary = transmission_use(prod, energy_caps, carrier, horizon, trans_patterns)
            curt, curt_warnings = curtailment(prod, energy_caps, carrier, model_dir, cfg)
            summary = {"execution_order": int(r.execution_order), "run_id": rid, "total_operational_cost": total_cost, "total_co2_emissions": total_co2, **ps, **trans_summary}
            for x in storage.itertuples(index=False):
                summary[f"storage_use_{x.tech}"] = x.equivalent_full_cycles
            for x in mix.itertuples(index=False):
                summary[f"production_share_{x.tech}"] = x.production_share
            for x in curt.itertuples(index=False):
                summary[f"curtailment_{x.tech}"] = x.curtailment_share
            formulas = pd.DataFrame([
                ["storage_use_s", "sum_t,l Electricity production(s,l,t)*dt / sum_l storage_cap(s,l)", "Equivalent full discharge cycles"],
                ["transmission_use_k", "transmitted_energy_k / (physical_capacity_k * horizon_hours)", "Physical link capacity uses max of duplicated directional endpoint capacities"],
                ["transmission_use_aggregate", "sum_k transmitted_energy_k / (sum_k physical_capacity_k * horizon_hours)", "Capacity-weighted aggregate"],
                ["curtailment_r", "(potential_generation_r - actual_generation_r) / potential_generation_r", "Potential = sum_l,t energy_cap(r,l)*resource_profile(r,l,t)*dt"],
                ["curtailment_AGGREGATE", "sum_r curtailed_energy_r / sum_r potential_generation_r", "Potential-generation-weighted aggregate"],
            ], columns=["indicator", "formula", "note"])
            with pd.ExcelWriter(output, engine="openpyxl") as w:
                pd.DataFrame([summary]).to_excel(w, "Summary", index=False)
                mix.to_excel(w, "Production Mix", index=False)
                raw_mix.to_excel(w, "All Production", index=False)
                cost_by_tech.to_excel(w, "Operational Cost", index=False)
                co2_by_tech.to_excel(w, "CO2 Emissions", index=False)
                storage.to_excel(w, "Storage Use", index=False)
                transmission.to_excel(w, "Transmission Use", index=False)
                curt.to_excel(w, "Curtailment", index=False)
                formulas.to_excel(w, "Definitions", index=False)
            summaries.append(summary)
            for msg in curt_warnings:
                issues.append({"execution_order": int(r.execution_order), "run_id": rid, "level": "warning", "message": msg})
            print(f"OK {rid}")
        except Exception as exc:
            issues.append({"execution_order": int(r.execution_order), "run_id": rid, "level": "error", "message": repr(exc)})
            print(f"ERROR {rid}: {exc}")
    if summaries:
        summary_df = pd.DataFrame(summaries).sort_values("execution_order")
        atomic_csv(summary_df, out / "indicators_recalculated_new_summary.csv")
    atomic_csv(pd.DataFrame(issues, columns=["execution_order", "run_id", "level", "message"]), out / "indicators_recalculation_new_log.csv")


if __name__ == "__main__":
    main()
