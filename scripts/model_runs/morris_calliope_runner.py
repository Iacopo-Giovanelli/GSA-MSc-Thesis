# -*- coding: utf-8 -*-
"""
Morris + Calliope runner, per UN singolo piano nazionale.

Genera 1000 traiettorie candidate, ne seleziona 10 ottimizzate nello spazio
(Campolongo/Ruano tramite SALib), applica i 4 livelli ai file del modello,
esegue 350 run Calliope, calcola gli indicatori e supporta il resume.

Esecuzione:
    python morris_calliope_runner.py --config plan_config.yaml
"""
# %%

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import calliope
import numpy as np
import pandas as pd
import yaml
from SALib.sample.morris import sample as morris_sample


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = path.parent.resolve()
    for key in ["base_model_dir", "factors_csv", "indicators_script", "output_dir"]:
        p = Path(cfg[key]).expanduser()
        cfg[key] = str((base / p).resolve() if not p.is_absolute() else p.resolve())
    return cfg


def configure_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("morris_calliope")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    sh = logging.StreamHandler(sys.stdout)
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def read_factors(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {
        "factor_name",
        "kind",
        "target_file",
        "target",
        "level_1",
        "level_2",
        "level_3",
        "level_4",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colonne mancanti in factors.csv: {sorted(missing)}")
    if df["factor_name"].duplicated().any():
        raise ValueError("factor_name deve essere univoco.")
    allowed = {"scalar", "multi_scalar", "timeseries"}
    bad = set(df["kind"].str.lower()) - allowed
    if bad:
        raise ValueError(f"kind non validi: {sorted(bad)}")
    if len(df) != 34:
        raise ValueError(
            f"Attesi 34 fattori, trovati {len(df)}. Con 10 traiettorie servono 10*(k+1) run."
        )
    return df


def create_or_load_design(factors: pd.DataFrame, out: Path, cfg: dict) -> pd.DataFrame:
    design_path = out / "design_selected.csv"
    meta_path = out / "design_metadata.json"
    if design_path.exists():
        d = pd.read_csv(design_path)
        expected = list(factors["factor_name"])
        if [c for c in d.columns if c in expected] != expected or len(d) != 10 * (
            len(expected) + 1
        ):
            raise RuntimeError(
                "Il design esistente non è compatibile con factors.csv. Non viene rigenerato per evitare un resume errato."
            )
        return d

    names = factors["factor_name"].tolist()
    problem = {
        "num_vars": len(names),
        "names": names,
        "bounds": [[0.0, 1.0]] * len(names),
    }
    x = morris_sample(
        problem,
        N=int(cfg.get("candidate_trajectories", 1000)),
        num_levels=4,
        optimal_trajectories=int(cfg.get("selected_trajectories", 10)),
        local_optimization=True,
        seed=int(cfg.get("seed", 20260921)),
    )
    k = len(names)
    d = pd.DataFrame(x, columns=names)
    d.insert(0, "step_id", np.tile(np.arange(k + 1), len(d) // (k + 1)))
    d.insert(0, "trajectory_id", np.repeat(np.arange(len(d) // (k + 1)), k + 1))
    d.insert(
        0, "run_id", [f"T{t:02d}_S{s:02d}" for t, s in zip(d.trajectory_id, d.step_id)]
    )
    # Mappa robustamente 0, 1/3, 2/3, 1 ai livelli 1..4.
    for name in names:
        d[f"{name}__level"] = np.rint(d[name].to_numpy() * 3).astype(int) + 1
    atomic_write_csv(d, design_path)
    atomic_write_json(
        {
            "method": "SALib Morris optimized trajectories",
            "candidate_trajectories": int(cfg.get("candidate_trajectories", 1000)),
            "selected_trajectories": int(cfg.get("selected_trajectories", 10)),
            "num_levels": 4,
            "local_optimization": True,
            "seed": int(cfg.get("seed", 20260921)),
            "num_factors": k,
            "num_runs": len(d),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        },
        meta_path,
    )
    return d


def parse_scalar(text: str) -> Any:
    # YAML interpreta numeri, booleani, null e stringhe quotate in modo naturale.
    return yaml.safe_load(text)


def set_nested(obj: Any, dotted_path: str, value: Any) -> None:
    keys = dotted_path.split(".")
    cur = obj
    for key in keys[:-1]:
        if isinstance(cur, list):
            cur = cur[int(key)]
        else:
            if key not in cur:
                raise KeyError(f"Chiave YAML inesistente: {key} in {dotted_path}")
            cur = cur[key]
    last = keys[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        if last not in cur:
            raise KeyError(f"Chiave YAML inesistente: {dotted_path}")
        cur[last] = value


def apply_inputs(
    run_model: Path, factors: pd.DataFrame, row: pd.Series
) -> pd.DataFrame:
    records = []
    yaml_cache: dict[Path, Any] = {}
    ts_cache: dict[Path, pd.DataFrame] = {}

    for _, f in factors.iterrows():
        level = int(row[f"{f.factor_name}__level"])
        selected = f[f"level_{level}"]
        target_file = run_model / f.target_file
        kind = f.kind.lower()
        rec = {
            "run_id": row.run_id,
            "factor_name": f.factor_name,
            "kind": kind,
            "level": level,
            "normalized_value": float(row[f.factor_name]),
            "selected_value": selected,
            "target_file": f.target_file,
            "target": f.target,
        }

        if kind == "scalar":
            if target_file not in yaml_cache:
                yaml_cache[target_file] = yaml.safe_load(
                    target_file.read_text(encoding="utf-8")
                )
            set_nested(yaml_cache[target_file], f.target, parse_scalar(selected))
        elif kind == "multi_scalar":
            if target_file not in yaml_cache:
                yaml_cache[target_file] = yaml.safe_load(
                    target_file.read_text(encoding="utf-8")
                )

            targets = [item.strip() for item in f.target.split("|")]
            selected_values = [item.strip() for item in selected.split("|")]

            if len(targets) != len(selected_values):
                raise ValueError(
                    f"Numero di target e valori incompatibile per "
                    f"{f.factor_name}: "
                    f"{len(targets)} target, "
                    f"{len(selected_values)} valori"
                )

            for target, selected_value in zip(targets, selected_values):
                set_nested(
                    yaml_cache[target_file], target, parse_scalar(selected_value)
                )
        else:
            source_file = f.get("source_file", "")
            if not source_file:
                raise ValueError(
                    f"source_file mancante per la timeseries {f.factor_name}"
                )
            source_path = run_model / source_file
            if source_path not in ts_cache:
                ts_cache[source_path] = pd.read_csv(source_path)
            if target_file not in ts_cache:
                ts_cache[target_file] = pd.read_csv(target_file)
            src, tgt = ts_cache[source_path], ts_cache[target_file]
            if selected not in src.columns:
                raise KeyError(f"Colonna {selected!r} non trovata in {source_file}")
            if f.target not in tgt.columns:
                raise KeyError(
                    f"Colonna target {f.target!r} non trovata in {f.target_file}"
                )
            if len(src) != len(tgt):
                raise ValueError(
                    f"Lunghezze incompatibili: {source_file}={len(src)}, {f.target_file}={len(tgt)}"
                )
            tgt[f.target] = src[selected].to_numpy()
        records.append(rec)

    for path, data in yaml_cache.items():
        path.write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    for path, df in ts_cache.items():
        df.to_csv(path, index=False)
    return pd.DataFrame(records)


def import_indicators(path: Path):
    spec = importlib.util.spec_from_file_location("user_indicators", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def calculate_indicators(
    mod, results_dir: Path, model_dir: Path, cfg: dict, output_xlsx: Path
) -> dict:
    carrier_prod = results_dir / "results_carrier_prod.csv"
    cost_var = results_dir / "results_cost_var.csv"
    config_dir = model_dir / cfg.get("model_config_subdir", "Model_config")
    timeseries_dir = model_dir / cfg.get("timeseries_subdir", "Timeseries")
    loc_yaml = config_dir / cfg.get(
        "location_constraints_file", "Location_Constraints.yaml"
    )
    trans_yaml = config_dir / cfg.get(
        "transmission_links_file", "Transmission_links.yaml"
    )
    bess_ratio = cfg.get("bess_energy_cap_ratio", 0.25)

    opex_total, opex_by_tech = mod.total_operative_costs(str(cost_var))
    co2_total, co2_by_tech = mod.total_co2_emissions(str(cost_var))
    prod_by_tech, prod_by_loc = mod.production_mix(
        str(carrier_prod), cfg.get("carrier", "Electricity")
    )
    loc_cap = mod.load_location_capacities(str(loc_yaml), bess_ratio)
    trans_cap = mod.load_transmission_capacities(str(trans_yaml))
    caps = pd.concat([loc_cap, trans_cap], ignore_index=True)
    storage = mod.storage_use(str(carrier_prod), caps)
    transmission = mod.transmission_use(str(carrier_prod), caps)
    curt = mod.curtailment(
        carrier_prod_path=str(carrier_prod),
        capacity_df=caps,
        timeseries_dir=str(timeseries_dir),
        carrier=cfg.get("carrier", "Electricity"),
        location_constraints_path=str(loc_yaml),
    )
    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as w:
        pd.DataFrame(
            {"Total Operative Cost": [opex_total], "Total CO2 Emissions": [co2_total]}
        ).to_excel(w, "Summary", index=False)
        opex_by_tech.to_excel(w, "Opex by Tech", index=False)
        co2_by_tech.to_excel(w, "CO2 by Tech", index=False)
        prod_by_tech.to_excel(w, "Production Mix", index=False)
        prod_by_loc.to_excel(w, "Production Mix by Loc", index=False)
        storage.to_excel(w, "Storage Use", index=False)
        transmission.to_excel(w, "Transmission Use", index=False)
        curt.to_excel(w, "Curtailment", index=False)
    return {
        "total_operative_cost": float(opex_total),
        "total_co2_emissions": float(co2_total),
    }


def initial_status(design: pd.DataFrame, path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path, dtype={"run_id": str})
    df = design[["run_id", "trajectory_id", "step_id"]].copy()
    df["status"] = "pending"
    df["attempts"] = 0
    df["started_utc"] = ""
    df["finished_utc"] = ""
    df["error"] = ""
    atomic_write_csv(df, path)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--retry-failed",
        action="store_true",
        help="Ritenta anche le run marcate failed",
    )
    args = ap.parse_args()
    config_path = Path(args.config).resolve()
    cfg = load_config(config_path)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(out / "master.log")
    factors_path = Path(cfg["factors_csv"])
    factors = read_factors(factors_path)
    design = create_or_load_design(factors, out, cfg)
    status_path = out / "run_status.csv"
    status = initial_status(design, status_path)
    indicators_mod = import_indicators(Path(cfg["indicators_script"]))

    atomic_write_json(
        {
            "plan_name": cfg["plan_name"],
            "scenario": cfg["scenario"],
            "config_sha256": sha256(config_path),
            "factors_sha256": sha256(factors_path),
            "python": sys.version,
            "calliope_version": getattr(calliope, "__version__", "unknown"),
        },
        out / "experiment_metadata.json",
    )

    summaries_path = out / "indicators_summary.csv"
    all_inputs_path = out / "realized_inputs.csv"
    base = Path(cfg["base_model_dir"])
    keep_raw = bool(cfg.get("keep_raw_calliope_csv", True))

    for _, row in design.iterrows():
        rid = row.run_id
        idx = status.index[status.run_id == rid][0]
        current = status.at[idx, "status"]
        complete_marker = out / "runs" / rid / "COMPLETE.json"
        if current == "complete" and complete_marker.exists():
            logger.info("SKIP %s: gia completata", rid)
            continue
        if current == "failed" and not args.retry_failed:
            logger.info("SKIP %s: failed; usare --retry-failed", rid)
            continue

        run_dir = out / "runs" / rid
        work = run_dir / "model"
        results = run_dir / "calliope_results"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        status.at[idx, "status"] = "running"
        status.at[idx, "attempts"] = int(status.at[idx, "attempts"]) + 1
        status.at[idx, "started_utc"] = datetime.now(timezone.utc).isoformat()
        status.at[idx, "error"] = ""
        atomic_write_csv(status, status_path)
        start = time.time()
        logger.info("START %s", rid)

        try:
            shutil.copytree(base, work)
            realized = apply_inputs(work, factors, row)
            atomic_write_csv(realized, run_dir / "realized_inputs.csv")
            combined_inputs = (
                pd.concat([pd.read_csv(all_inputs_path), realized], ignore_index=True)
                if all_inputs_path.exists()
                else realized
            )
            combined_inputs = combined_inputs.drop_duplicates(
                ["run_id", "factor_name"], keep="last"
            )
            atomic_write_csv(combined_inputs, all_inputs_path)

            try:
                calliope.set_log_level("Error")
            except Exception:
                calliope.set_log_verbosity("Error")
            old_cwd = Path.cwd()
            os.chdir(work)
            try:
                model = calliope.Model(
                    cfg.get("model_file", "model.yaml"), scenario=cfg["scenario"]
                )
                model.run()
                model.to_csv(str(results))
            finally:
                os.chdir(old_cwd)

            summary = calculate_indicators(
                indicators_mod,
                results,
                work,
                cfg,
                run_dir / "operational_indicators.xlsx",
            )
            summary.update(
                {
                    "run_id": rid,
                    "trajectory_id": int(row.trajectory_id),
                    "step_id": int(row.step_id),
                    "runtime_seconds": time.time() - start,
                }
            )
            new = pd.DataFrame([summary])
            summaries = (
                pd.concat([pd.read_csv(summaries_path), new], ignore_index=True)
                if summaries_path.exists()
                else new
            )
            summaries = summaries.drop_duplicates("run_id", keep="last")
            atomic_write_csv(summaries, summaries_path)

            if not keep_raw:
                shutil.rmtree(results)
            if not bool(cfg.get("keep_model_copy", False)):
                shutil.rmtree(work)
            marker = {
                "run_id": rid,
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "summary": summary,
            }
            atomic_write_json(marker, complete_marker)
            status.at[idx, "status"] = "complete"
            status.at[idx, "finished_utc"] = marker["completed_utc"]
            atomic_write_csv(status, status_path)
            logger.info("COMPLETE %s in %.1f s", rid, time.time() - start)
        except Exception as exc:
            err = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            (run_dir / "ERROR.txt").write_text(err, encoding="utf-8")
            status.at[idx, "status"] = "failed"
            status.at[idx, "finished_utc"] = datetime.now(timezone.utc).isoformat()
            status.at[idx, "error"] = str(exc).replace("\n", " ")[:1000]
            atomic_write_csv(status, status_path)
            logger.error("FAILED %s: %s", rid, exc)
            if bool(cfg.get("stop_on_error", False)):
                raise

    counts = status["status"].value_counts().to_dict()
    logger.info("FINE: %s", counts)


if __name__ == "__main__":
    main()

# %%
