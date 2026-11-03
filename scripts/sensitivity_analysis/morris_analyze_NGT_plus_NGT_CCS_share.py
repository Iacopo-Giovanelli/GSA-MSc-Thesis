#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analisi di Morris sullo share elettrico aggregato NGT + NGT_CCS.

Per ogni run Txx_Syy legge:
  - realized_inputs.csv
  - operational_indicators_recalculated_new.xlsx, foglio Summary

Indicatore analizzato:
  natural_gas_generation_share = production_share_NGT + production_share_NGT_CCS

Le quote devono avere lo stesso denominatore. Nel post-processing esistente sono
quote della produzione domestica, esclusi gli import. Valori 0-100 sono convertiti
in frazioni 0-1 solo quando almeno una delle due quote supera 1.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUN_RE = re.compile(r"^T(?P<traj>\d+)_S(?P<step>\d+)$", re.IGNORECASE)
INPUT_FILE = "realized_inputs.csv"
INDICATOR_FILES = (
    "operational_indicators_recalculated_new.xlsx",
    "operational_indicators.xlsx",
)
TARGET_INDICATOR = "production_share_NGT_plus_NGT_CCS"
NUM_LEVELS = 4
EXPECTED_FACTORS = 34
EXPECTED_TRAJECTORIES = 10
EXPECTED_STEPS = EXPECTED_FACTORS + 1
EXPECTED_RUNS = EXPECTED_TRAJECTORIES * EXPECTED_STEPS
BOOTSTRAP_RESAMPLES = 1000
CONF_LEVEL = 0.95
SEED = 20261030

ID_COLS = {
    "run_id", "trajectory", "trajectory_id", "step", "step_id",
    "execution_order", "plan", "plan_name", "scenario", "override"
}
FACTOR_COL_CANDIDATES = ("factor", "factor_name", "name", "parameter", "input")
COORD_COL_CANDIDATES = (
    "normalized_value", "normalized", "coordinate", "morris_coordinate",
    "sample_value", "level_normalized", "x"
)
LEVEL_COL_CANDIDATES = ("level", "level_index", "level_code", "morris_level")


def norm_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def first_existing(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lookup = {norm_name(c): str(c) for c in columns}
    for candidate in candidates:
        found = lookup.get(norm_name(candidate))
        if found is not None:
            return found
    return None


def read_csv_flexible(path: Path) -> pd.DataFrame:
    last_error = None
    for sep in (None, ",", ";", "\t"):
        try:
            return pd.read_csv(path, sep=sep, engine="python", encoding="utf-8-sig")
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Impossibile leggere {path}: {last_error}")


def numeric_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    return pd.to_numeric(
        series.astype(str).str.strip().str.replace(",", ".", regex=False),
        errors="coerce",
    )


def to_coordinate(values: pd.Series, source: str) -> pd.Series:
    x = numeric_series(values)
    if x.isna().any():
        bad = values[x.isna()].astype(str).unique()[:5]
        raise ValueError(f"Coordinate Morris non numeriche in {source}: {bad.tolist()}")
    eps = 1e-8
    if x.min() >= -eps and x.max() <= 1 + eps:
        return x.astype(float)
    rounded = np.rint(x)
    if np.allclose(x, rounded, atol=eps) and rounded.min() >= 0 and rounded.max() <= NUM_LEVELS - 1:
        return x.astype(float) / float(NUM_LEVELS - 1)
    raise ValueError(
        f"Coordinate non comprese in [0,1] e non espresse come livelli 0..{NUM_LEVELS-1} "
        f"in {source}. Range: [{x.min()}, {x.max()}]."
    )


def read_inputs(path: Path) -> pd.Series:
    df = read_csv_flexible(path)
    if df.empty:
        raise ValueError(f"File input vuoto: {path}")

    factor_col = first_existing(df.columns, FACTOR_COL_CANDIDATES)
    coord_col = first_existing(df.columns, COORD_COL_CANDIDATES)
    level_col = first_existing(df.columns, LEVEL_COL_CANDIDATES)

    if factor_col is not None and (coord_col is not None or level_col is not None):
        chosen = coord_col if coord_col is not None else level_col
        factors = df[factor_col].astype(str).str.strip()
        if factors.duplicated().any():
            dup = factors[factors.duplicated()].unique().tolist()
            raise ValueError(f"Fattori duplicati in {path}: {dup}")
        coords = to_coordinate(df[chosen], str(path))
        result = pd.Series(coords.to_numpy(), index=factors.to_list(), dtype=float)
    else:
        row = df.iloc[0]
        factor_cols = [c for c in df.columns if re.fullmatch(r"x\d+", norm_name(c))]
        if not factor_cols:
            factor_cols = [c for c in df.columns if norm_name(c) not in ID_COLS]
        usable: Dict[str, float] = {}
        rejected: List[str] = []
        for col in factor_cols:
            try:
                usable[str(col)] = float(to_coordinate(pd.Series([row[col]]), str(path)).iloc[0])
            except ValueError:
                rejected.append(str(col))
        result = pd.Series(usable, dtype=float)
        if len(result) != EXPECTED_FACTORS:
            raise ValueError(
                f"In {path} riconosciute {len(result)} coordinate Morris, attese "
                f"{EXPECTED_FACTORS}. Colonne scartate: {rejected[:10]}"
            )

    if len(result) != EXPECTED_FACTORS:
        raise ValueError(f"In {path} trovati {len(result)} fattori, attesi {EXPECTED_FACTORS}.")
    return result


def locate_indicator_file(run_dir: Path) -> Path:
    for filename in INDICATOR_FILES:
        path = run_dir / filename
        if path.is_file():
            return path
    raise FileNotFoundError(f"Nessun file indicatori trovato in {run_dir}")


def read_gas_share(run_dir: Path) -> Tuple[float, float, float, str]:
    path = locate_indicator_file(run_dir)
    df = pd.read_excel(path, sheet_name="Summary", engine="openpyxl").dropna(how="all")
    if len(df) != 1:
        raise ValueError(f"Il foglio Summary deve contenere una riga, trovate {len(df)} in {path}")

    row = df.iloc[0]
    ngt_col = first_existing(row.index, ("production_share_NGT",))
    ccs_col = first_existing(row.index, ("production_share_NGT_CCS",))
    missing = [name for name, col in (("production_share_NGT", ngt_col), ("production_share_NGT_CCS", ccs_col)) if col is None]
    if missing:
        raise ValueError(f"Colonne mancanti in {path}: {missing}")

    ngt = pd.to_numeric(pd.Series([str(row[ngt_col]).replace(",", ".")]), errors="coerce").iloc[0]
    ccs = pd.to_numeric(pd.Series([str(row[ccs_col]).replace(",", ".")]), errors="coerce").iloc[0]
    if pd.isna(ngt) or pd.isna(ccs):
        raise ValueError(f"Quote NGT/NGT_CCS non numeriche in {path}")
    ngt, ccs = float(ngt), float(ccs)

    # Le due quote devono essere nella stessa scala. Se una supera 1, entrambe
    # vengono interpretate come percentuali, purché comprese tra 0 e 100.
    if ngt > 1.0 + 1e-9 or ccs > 1.0 + 1e-9:
        if not (0.0 <= ngt <= 100.0 and 0.0 <= ccs <= 100.0):
            raise ValueError(f"Quote fuori range in {path}: NGT={ngt}, NGT_CCS={ccs}")
        ngt /= 100.0
        ccs /= 100.0

    if not (0.0 <= ngt <= 1.0 + 1e-9 and 0.0 <= ccs <= 1.0 + 1e-9):
        raise ValueError(f"Quote fuori dall'intervallo [0,1] in {path}: NGT={ngt}, NGT_CCS={ccs}")
    total = ngt + ccs
    if total > 1.0 + 1e-6:
        raise ValueError(f"Somma NGT + NGT_CCS > 1 in {path}: {total}")
    return ngt, ccs, total, path.name


def discover_runs(runs_dir: Path) -> List[Tuple[int, int, str, Path]]:
    runs = []
    for path in runs_dir.iterdir():
        if path.is_dir():
            match = RUN_RE.match(path.name)
            if match:
                runs.append((int(match.group("traj")), int(match.group("step")), path.name, path))
    return sorted(runs, key=lambda x: (x[0], x[1]))


def bootstrap_mu_star_ci(values: np.ndarray, rng: np.random.Generator) -> float:
    n = len(values)
    if n < 2:
        return np.nan
    boot = np.mean(np.abs(values[rng.integers(0, n, size=(BOOTSTRAP_RESAMPLES, n))]), axis=1)
    alpha = 1.0 - CONF_LEVEL
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float((hi - lo) / 2.0)


def make_plots(stats: pd.DataFrame, output_dir: Path) -> None:
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    ordered = stats.sort_values("mu_star", ascending=True)
    height = max(6.0, 0.30 * len(ordered))

    fig, ax = plt.subplots(figsize=(9, height))
    ax.barh(ordered["factor"], ordered["mu_star"], xerr=ordered["mu_star_conf"], alpha=0.85)
    ax.set_xlabel(r"$\mu^*$")
    ax.set_ylabel("Fattore")
    ax.set_title("Morris: share di produzione elettrica NGT + NGT_CCS")
    fig.tight_layout()
    fig.savefig(plots_dir / "NGT_plus_NGT_CCS_mu_star.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(stats["mu_star"], stats["sigma"], s=38, alpha=0.85)
    for row in stats.itertuples(index=False):
        ax.annotate(row.factor, (row.mu_star, row.sigma), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(r"$\mu^*$")
    ax.set_ylabel(r"$\sigma$")
    ax.set_title("Morris: influenza e non linearita/interazioni\nNGT + NGT_CCS")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "NGT_plus_NGT_CCS_mu_star_sigma.png", dpi=200)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analisi di Morris per production_share_NGT + production_share_NGT_CCS.")
    parser.add_argument("--plan-dir", required=True, type=Path, help="Cartella del piano contenente runs/Txx_Syy")
    parser.add_argument("--runs-subdir", default="runs")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--allow-incomplete", action="store_true", help="Usa solo traiettorie complete disponibili")
    args = parser.parse_args()

    plan_dir = args.plan_dir.resolve()
    runs_dir = plan_dir / args.runs_subdir
    output_dir = (args.output_dir or plan_dir / "morris_analysis_NGT_plus_NGT_CCS_share").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"Cartella runs non trovata: {runs_dir}")

    discovered = discover_runs(runs_dir)
    if not discovered:
        raise RuntimeError(f"Nessuna cartella Txx_Syy trovata in {runs_dir}")

    records: List[Dict[str, object]] = []
    issues: List[Dict[str, object]] = []
    factor_order: Optional[List[str]] = None

    for traj, step, run_id, run_dir in discovered:
        try:
            x = read_inputs(run_dir / INPUT_FILE)
            ngt, ccs, total, source_file = read_gas_share(run_dir)
            if factor_order is None:
                factor_order = list(x.index)
            if set(x.index) != set(factor_order):
                raise ValueError("Set dei fattori diverso dalla prima run")
            rec: Dict[str, object] = {
                "trajectory_id": traj, "step_id": step, "run_id": run_id,
                "production_share_NGT": ngt,
                "production_share_NGT_CCS": ccs,
                TARGET_INDICATOR: total,
                "indicator_source_file": source_file,
            }
            rec.update({"X::" + factor: float(x[factor]) for factor in factor_order})
            records.append(rec)
        except Exception as exc:
            issues.append({"run_id": run_id, "level": "ERROR", "message": str(exc)})

    issues_path = output_dir / "validation_issues.csv"
    pd.DataFrame(issues, columns=["run_id", "level", "message"]).to_csv(issues_path, index=False)
    if issues and not args.allow_incomplete:
        raise RuntimeError(f"Trovati {len(issues)} errori. Vedi {issues_path}")
    if not records or factor_order is None:
        raise RuntimeError("Nessuna run valida")

    data = pd.DataFrame(records).sort_values(["trajectory_id", "step_id"]).reset_index(drop=True)
    x_cols = ["X::" + factor for factor in factor_order]
    complete_trajectories: List[int] = []
    trajectory_issues = []
    for traj, group in data.groupby("trajectory_id"):
        steps = group.sort_values("step_id")["step_id"].tolist()
        if len(group) == EXPECTED_STEPS and steps == list(range(EXPECTED_STEPS)):
            complete_trajectories.append(int(traj))
        else:
            trajectory_issues.append({"run_id": f"T{int(traj):02d}", "level": "ERROR", "message": f"Traiettoria incompleta/non ordinata: {len(group)} punti; step={steps}"})

    if trajectory_issues:
        issues.extend(trajectory_issues)
        pd.DataFrame(issues).to_csv(issues_path, index=False)
        if not args.allow_incomplete:
            raise RuntimeError(f"Traiettorie incomplete. Vedi {issues_path}")

    data = data[data["trajectory_id"].isin(complete_trajectories)].copy()
    if data.empty:
        raise RuntimeError("Nessuna traiettoria Morris completa disponibile")
    if len(factor_order) != EXPECTED_FACTORS:
        raise RuntimeError(f"Fattori trovati: {len(factor_order)}, attesi {EXPECTED_FACTORS}")
    if not args.allow_incomplete and len(data) != EXPECTED_RUNS:
        raise RuntimeError(f"Run complete trovate: {len(data)}, attese {EXPECTED_RUNS}")

    delta_expected = NUM_LEVELS / (2.0 * (NUM_LEVELS - 1.0))
    tol = 1e-7
    ee_rows: List[Dict[str, object]] = []
    for traj, group in data.groupby("trajectory_id", sort=True):
        g = group.sort_values("step_id").reset_index(drop=True)
        for j in range(1, len(g)):
            dx = g.loc[j, x_cols].to_numpy(dtype=float) - g.loc[j - 1, x_cols].to_numpy(dtype=float)
            changed = np.flatnonzero(np.abs(dx) > tol)
            if len(changed) != 1:
                raise RuntimeError(f"{g.loc[j-1, 'run_id']} -> {g.loc[j, 'run_id']} modifica {len(changed)} fattori")
            idx = int(changed[0])
            factor = factor_order[idx]
            step_delta = float(dx[idx])
            if not math.isclose(abs(step_delta), delta_expected, rel_tol=0.0, abs_tol=tol):
                raise RuntimeError(f"Passo Morris inatteso per {factor}: |dx|={abs(step_delta)}, atteso {delta_expected}")
            y0 = float(g.loc[j - 1, TARGET_INDICATOR])
            y1 = float(g.loc[j, TARGET_INDICATOR])
            ee_rows.append({
                "trajectory_id": int(traj),
                "from_step": int(g.loc[j - 1, "step_id"]),
                "to_step": int(g.loc[j, "step_id"]),
                "from_run": g.loc[j - 1, "run_id"],
                "to_run": g.loc[j, "run_id"],
                "factor": factor,
                "indicator": TARGET_INDICATOR,
                "x_before": float(g.loc[j - 1, "X::" + factor]),
                "x_after": float(g.loc[j, "X::" + factor]),
                "delta_x": step_delta,
                "y_before": y0,
                "y_after": y1,
                "elementary_effect": (y1 - y0) / step_delta,
            })

    ee = pd.DataFrame(ee_rows)
    counts = ee.groupby("factor").size()
    bad_counts = counts[counts != len(complete_trajectories)]
    if not bad_counts.empty:
        raise RuntimeError(f"Numero di elementary effects incoerente:\n{bad_counts.to_string()}")

    rng = np.random.default_rng(SEED)
    stats_rows = []
    for factor, group in ee.groupby("factor", sort=False):
        values = group["elementary_effect"].to_numpy(dtype=float)
        stats_rows.append({
            "indicator": TARGET_INDICATOR,
            "factor": factor,
            "n_effects": len(values),
            "mu": float(np.mean(values)),
            "mu_star": float(np.mean(np.abs(values))),
            "variance": float(np.var(values, ddof=1)) if len(values) > 1 else np.nan,
            "sigma": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
            "mu_star_conf": bootstrap_mu_star_ci(values, rng),
            "min_ee": float(np.min(values)),
            "max_ee": float(np.max(values)),
        })

    stats = pd.DataFrame(stats_rows)
    stats["rank_mu_star"] = stats["mu_star"].rank(method="min", ascending=False).astype(int)
    stats = stats.sort_values(["rank_mu_star", "factor"]).reset_index(drop=True)

    data.to_csv(output_dir / "assembled_inputs_outputs.csv", index=False)
    ee.to_csv(output_dir / "elementary_effects.csv", index=False)
    stats.to_csv(output_dir / "morris_statistics.csv", index=False)
    stats.set_index("factor")[["mu", "mu_star", "sigma", "variance", "mu_star_conf", "rank_mu_star"]].to_csv(output_dir / "morris_summary_matrix.csv")
    make_plots(stats, output_dir)

    metadata = {
        "plan_dir": str(plan_dir),
        "indicator": TARGET_INDICATOR,
        "indicator_definition": "production_share_NGT + production_share_NGT_CCS",
        "share_denominator": "domestic electricity generation excluding imports, inherited from the operational-indicator pipeline",
        "runs_analyzed": int(len(data)),
        "trajectories_analyzed": complete_trajectories,
        "n_factors": len(factor_order),
        "num_levels": NUM_LEVELS,
        "expected_delta": delta_expected,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "confidence_level": CONF_LEVEL,
        "seed": SEED,
        "factors": factor_order,
    }
    with open(output_dir / "analysis_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print(f"Analisi completata: {output_dir}")
    print(f"Run: {len(data)} | traiettorie: {len(complete_trajectories)} | fattori: {len(factor_order)}")
    print(stats.head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERRORE: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
