#!/usr/bin/env python3
"""Analisi GSA Morris per un singolo piano Calliope (350 run).

Legge, per ogni cartella runs/Txx_Syy:
  - realized_inputs.csv
  - operational_indicators_recalculated_new.xlsx

Produce elementary effects grezzi, statistiche Morris e grafici standard.
Compatibile con Python 3.8+.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RUN_RE = re.compile(r"^T(?P<traj>\d+)_S(?P<step>\d+)$", re.IGNORECASE)

INPUT_FILE = "realized_inputs.csv"
CAPACITY_FACTORS_FILE = "dispatchable_capacity_factors.csv"
TARGET_INDICATORS = (
    "capacity_factor_dispatchable",
    "capacity_factor_dispatchable_including_import",
    "capacity_factor_NGT_NGT_CCS",
)
NUM_LEVELS = 4
EXPECTED_FACTORS = 34
EXPECTED_TRAJECTORIES = 10
EXPECTED_STEPS = 35
EXPECTED_RUNS = 350
BOOTSTRAP_RESAMPLES = 1000
CONF_LEVEL = 0.95
SEED = 20260921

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
VALUE_COL_CANDIDATES = ("realized_value", "value", "actual_value", "physical_value")


def norm_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def first_existing(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lookup = {norm_name(c): c for c in columns}
    for candidate in candidates:
        if norm_name(candidate) in lookup:
            return lookup[norm_name(candidate)]
    return None


def read_csv_flexible(path: Path) -> pd.DataFrame:
    last_error = None
    for sep in (None, ",", ";", "\t"):
        try:
            return pd.read_csv(path, sep=sep, engine="python", encoding="utf-8-sig")
        except Exception as exc:
            last_error = exc
    raise RuntimeError("Impossibile leggere {}: {}".format(path, last_error))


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
        raise ValueError("Coordinate Morris non numeriche in {}: {}".format(source, bad.tolist()))
    eps = 1e-8
    if x.min() >= -eps and x.max() <= 1 + eps:
        return x.astype(float)
    rounded = np.rint(x)
    if np.allclose(x, rounded, atol=eps) and rounded.min() >= 0 and rounded.max() <= NUM_LEVELS - 1:
        return x.astype(float) / float(NUM_LEVELS - 1)
    raise ValueError(
        "La colonna scelta in {} non contiene coordinate normalizzate [0,1] "
        "ne livelli interi 0..{}. Range trovato: [{}, {}].".format(
            source, NUM_LEVELS - 1, x.min(), x.max()
        )
    )


def read_inputs(path: Path) -> pd.Series:
    """Restituisce una Series factor -> coordinata normalizzata Morris."""
    df = read_csv_flexible(path)
    if df.empty:
        raise ValueError("File input vuoto: {}".format(path))

    factor_col = first_existing(df.columns, FACTOR_COL_CANDIDATES)
    coord_col = first_existing(df.columns, COORD_COL_CANDIDATES)
    level_col = first_existing(df.columns, LEVEL_COL_CANDIDATES)

    # Formato long: una riga per fattore.
    if factor_col is not None and (coord_col is not None or level_col is not None):
        chosen = coord_col if coord_col is not None else level_col
        coords = to_coordinate(df[chosen], str(path))
        factors = df[factor_col].astype(str).str.strip()
        if factors.duplicated().any():
            dup = factors[factors.duplicated()].unique().tolist()
            raise ValueError("Fattori duplicati in {}: {}".format(path, dup))
        return pd.Series(coords.to_numpy(), index=factors.to_list(), dtype=float)

    # Formato wide: una riga, una colonna per fattore. Prima prova colonne esplicite x1..x34.
    data = df.iloc[0]
    factor_cols = [c for c in df.columns if re.fullmatch(r"x\d+", norm_name(c))]
    if not factor_cols:
        factor_cols = [c for c in df.columns if norm_name(c) not in ID_COLS]

    usable: Dict[str, float] = {}
    rejected: List[str] = []
    for col in factor_cols:
        try:
            usable[str(col)] = float(to_coordinate(pd.Series([data[col]]), str(path)).iloc[0])
        except ValueError:
            rejected.append(str(col))

    if len(usable) != EXPECTED_FACTORS:
        raise ValueError(
            "In {} ho riconosciuto {} coordinate Morris, attese {}. "
            "Colonne non utilizzabili: {}. Il file deve conservare coordinate normalizzate "
            "o livelli, oltre ai valori fisici/nomi delle serie.".format(
                path, len(usable), EXPECTED_FACTORS, rejected[:10]
            )
        )
    return pd.Series(usable, dtype=float)


def read_capacity_factor_table(path: Path) -> pd.DataFrame:
    """Legge il CSV plan-level e valida run_id e i tre indicatori richiesti."""
    df = read_csv_flexible(path)
    if df.empty:
        raise ValueError("File capacity factor vuoto: {}".format(path))
    run_col = first_existing(df.columns, ("run_id", "run"))
    if run_col is None:
        raise ValueError("Colonna run_id non trovata in {}".format(path))
    rename = {run_col: "run_id"}
    lookup = {norm_name(c): c for c in df.columns}
    missing = []
    for indicator in TARGET_INDICATORS:
        actual = lookup.get(norm_name(indicator))
        if actual is None:
            missing.append(indicator)
        else:
            rename[actual] = indicator
    if missing:
        raise ValueError("Indicatori mancanti in {}: {}".format(path, missing))
    out = df.rename(columns=rename)[["run_id", *TARGET_INDICATORS]].copy()
    out["run_id"] = out["run_id"].astype(str).str.strip()
    if out["run_id"].duplicated().any():
        dup = out.loc[out["run_id"].duplicated(False), "run_id"].unique().tolist()
        raise ValueError("run_id duplicati in {}: {}".format(path, dup[:10]))
    for indicator in TARGET_INDICATORS:
        out[indicator] = numeric_series(out[indicator])
        if out[indicator].isna().any():
            bad = out.loc[out[indicator].isna(), "run_id"].tolist()
            raise ValueError("Valori non numerici/NaN per {} nelle run {}".format(indicator, bad[:10]))
        outside = ~out[indicator].between(0.0, 1.000001)
        if outside.any():
            bad = out.loc[outside, ["run_id", indicator]].head(10).to_dict("records")
            raise ValueError("{} fuori dall'intervallo [0,1]: {}".format(indicator, bad))
    return out.set_index("run_id")

def discover_runs(runs_dir: Path) -> List[Tuple[int, int, str, Path]]:
    runs = []
    for p in runs_dir.iterdir():
        if not p.is_dir():
            continue
        m = RUN_RE.match(p.name)
        if m:
            runs.append((int(m.group("traj")), int(m.group("step")), p.name, p))
    return sorted(runs, key=lambda x: (x[0], x[1]))


def bootstrap_mu_star_ci(values: np.ndarray, rng: np.random.Generator) -> float:
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        return np.nan
    boot = np.mean(np.abs(values[rng.integers(0, n, size=(BOOTSTRAP_RESAMPLES, n))]), axis=1)
    alpha = 1.0 - CONF_LEVEL
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float((hi - lo) / 2.0)


def safe_filename(text: str, max_len: int = 120) -> str:
    result = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    return (result or "indicator")[:max_len]


def make_plots(stats: pd.DataFrame, output_dir: Path) -> None:
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    for indicator, sub in stats.groupby("indicator", sort=False):
        sub = sub.sort_values("mu_star", ascending=True)
        height = max(6.0, 0.30 * len(sub))

        fig, ax = plt.subplots(figsize=(9, height))
        ax.barh(sub["factor"], sub["mu_star"], xerr=sub["mu_star_conf"], alpha=0.85)
        ax.set_xlabel(r"$\mu^*$")
        ax.set_ylabel("Fattore")
        ax.set_title("Morris: mean absolute elementary effect\n{}".format(indicator))
        fig.tight_layout()
        fig.savefig(plots_dir / (safe_filename(indicator) + "_mu_star.png"), dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(sub["mu_star"], sub["sigma"], s=38, alpha=0.85)
        for row in sub.itertuples(index=False):
            ax.annotate(row.factor, (row.mu_star, row.sigma), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel(r"$\mu^*$")
        ax.set_ylabel(r"$\sigma$")
        ax.set_title("Morris: influence and non-linearity/interactions\n{}".format(indicator))
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(plots_dir / (safe_filename(indicator) + "_mu_star_sigma.png"), dpi=200)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Calcola gli elementary effects e gli output Morris per un singolo piano.")
    parser.add_argument("--plan-dir", required=True, type=Path, help="Cartella del piano, es. ../Morris_results/NUC_2050")
    parser.add_argument("--runs-subdir", default="runs")
    parser.add_argument(
        "--capacity-factors-file",
        default=CAPACITY_FACTORS_FILE,
        help="CSV plan-level prodotto dal calcolo dei capacity factor; default: %(default)s",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Default: <plan-dir>/morris_analysis_capacity_factors",
    )
    parser.add_argument("--allow-incomplete", action="store_true", help="Analizza solo traiettorie interamente disponibili; sconsigliato")
    args = parser.parse_args()

    plan_dir = args.plan_dir.resolve()
    runs_dir = plan_dir / args.runs_subdir
    output_dir = (args.output_dir or (plan_dir / "morris_analysis_capacity_factors")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not runs_dir.is_dir():
        raise FileNotFoundError("Cartella runs non trovata: {}".format(runs_dir))

    capacity_factors_path = (plan_dir / args.capacity_factors_file).resolve()
    if not capacity_factors_path.is_file():
        raise FileNotFoundError(
            "File capacity factor non trovato: {}".format(capacity_factors_path)
        )
    capacity_factors = read_capacity_factor_table(capacity_factors_path)

    discovered = discover_runs(runs_dir)
    if not discovered:
        raise RuntimeError("Nessuna cartella Txx_Syy trovata in {}".format(runs_dir))

    discovered_ids = {item[2] for item in discovered}
    csv_ids = set(capacity_factors.index)
    missing_from_csv = sorted(discovered_ids - csv_ids)
    extra_in_csv = sorted(csv_ids - discovered_ids)
    if missing_from_csv:
        raise RuntimeError(
            "Run presenti nelle cartelle ma assenti da {}: {}".format(
                capacity_factors_path, missing_from_csv[:20]
            )
        )
    if extra_in_csv:
        print(
            "AVVISO: {} run nel CSV non hanno una cartella corrispondente: {}".format(
                len(extra_in_csv), extra_in_csv[:20]
            ),
            file=sys.stderr,
        )

    issues: List[Dict[str, object]] = []
    records: List[Dict[str, object]] = []
    factor_order: Optional[List[str]] = None
    indicator_order: Optional[List[str]] = None

    for traj, step, run_id, run_dir in discovered:
        input_path = run_dir / INPUT_FILE
        missing = [str(input_path.name)] if not input_path.exists() else []
        if missing:
            issues.append({"run_id": run_id, "level": "ERROR", "message": "File mancanti: {}".format(missing)})
            continue
        try:
            x = read_inputs(input_path)
            y = capacity_factors.loc[run_id, list(TARGET_INDICATORS)].astype(float)
            if factor_order is None:
                factor_order = list(x.index)
            if indicator_order is None:
                indicator_order = list(TARGET_INDICATORS)
            if set(x.index) != set(factor_order):
                raise ValueError("Set dei fattori diverso dalla prima run")
            if set(y.index) != set(indicator_order):
                missing_y = sorted(set(indicator_order) - set(y.index))
                extra_y = sorted(set(y.index) - set(indicator_order))
                raise ValueError("Indicatori incoerenti. Mancanti={}, extra={}".format(missing_y, extra_y))
            rec = {"trajectory_id": traj, "step_id": step, "run_id": run_id}
            rec.update({"X::" + k: float(x[k]) for k in factor_order})
            rec.update({"Y::" + k: float(y[k]) for k in indicator_order})
            records.append(rec)
        except Exception as exc:
            issues.append({"run_id": run_id, "level": "ERROR", "message": str(exc)})

    pd.DataFrame(issues, columns=["run_id", "level", "message"]).to_csv(output_dir / "validation_issues.csv", index=False)
    if issues and not args.allow_incomplete:
        raise RuntimeError("Trovati {} errori. Vedi {}".format(len(issues), output_dir / "validation_issues.csv"))
    if not records:
        raise RuntimeError("Nessuna run valida")

    data = pd.DataFrame(records).sort_values(["trajectory_id", "step_id"]).reset_index(drop=True)
    x_cols = ["X::" + f for f in factor_order]
    y_cols = ["Y::" + i for i in indicator_order]

    # Controlli globali.
    complete_trajectories = []
    for traj, group in data.groupby("trajectory_id"):
        group = group.sort_values("step_id")
        if len(group) != EXPECTED_STEPS or group["step_id"].tolist() != list(range(EXPECTED_STEPS)):
            issues.append({"run_id": "T{:02d}".format(traj), "level": "ERROR", "message": "Traiettoria incompleta/non ordinata: {} punti".format(len(group))})
        else:
            complete_trajectories.append(traj)
    if issues and not args.allow_incomplete:
        pd.DataFrame(issues).to_csv(output_dir / "validation_issues.csv", index=False)
        raise RuntimeError("Traiettorie incomplete. Vedi validation_issues.csv")
    data = data[data["trajectory_id"].isin(complete_trajectories)].copy()

    if len(data) != EXPECTED_RUNS:
        issues.append({"run_id": "ALL", "level": "WARNING", "message": "Run analizzate: {}, attese {}".format(len(data), EXPECTED_RUNS)})
    if len(factor_order) != EXPECTED_FACTORS:
        raise RuntimeError("Fattori trovati: {}, attesi {}".format(len(factor_order), EXPECTED_FACTORS))

    # Elementary effects: ad ogni passaggio deve cambiare un solo fattore.
    ee_rows: List[Dict[str, object]] = []
    delta_expected = NUM_LEVELS / (2.0 * (NUM_LEVELS - 1.0))  # 2/3 con p=4
    tol = 1e-7
    for traj, group in data.groupby("trajectory_id", sort=True):
        g = group.sort_values("step_id").reset_index(drop=True)
        for j in range(1, len(g)):
            dx = g.loc[j, x_cols].to_numpy(dtype=float) - g.loc[j - 1, x_cols].to_numpy(dtype=float)
            changed = np.flatnonzero(np.abs(dx) > tol)
            if len(changed) != 1:
                raise RuntimeError(
                    "{} -> {} modifica {} fattori, anziche 1: {}".format(
                        g.loc[j - 1, "run_id"], g.loc[j, "run_id"], len(changed),
                        [factor_order[k] for k in changed]
                    )
                )
            idx = int(changed[0])
            factor = factor_order[idx]
            step_delta = float(dx[idx])
            if not math.isclose(abs(step_delta), delta_expected, rel_tol=0.0, abs_tol=tol):
                raise RuntimeError(
                    "Passo Morris inatteso per {} in {} -> {}: |dx|={}, atteso {}".format(
                        factor, g.loc[j - 1, "run_id"], g.loc[j, "run_id"], abs(step_delta), delta_expected
                    )
                )
            for indicator, y_col in zip(indicator_order, y_cols):
                y0 = float(g.loc[j - 1, y_col])
                y1 = float(g.loc[j, y_col])
                ee_rows.append({
                    "trajectory_id": int(traj),
                    "from_step": int(g.loc[j - 1, "step_id"]),
                    "to_step": int(g.loc[j, "step_id"]),
                    "from_run": g.loc[j - 1, "run_id"],
                    "to_run": g.loc[j, "run_id"],
                    "factor": factor,
                    "indicator": indicator,
                    "x_before": float(g.loc[j - 1, "X::" + factor]),
                    "x_after": float(g.loc[j, "X::" + factor]),
                    "delta_x": step_delta,
                    "y_before": y0,
                    "y_after": y1,
                    "elementary_effect": (y1 - y0) / step_delta,
                })

    ee = pd.DataFrame(ee_rows)
    counts = ee.groupby(["indicator", "factor"]).size()
    bad_counts = counts[counts != len(complete_trajectories)]
    if not bad_counts.empty:
        raise RuntimeError("Numero di EE incoerente per alcune coppie indicatore-fattore:\n{}".format(bad_counts.to_string()))

    rng = np.random.default_rng(SEED)
    stats_rows = []
    for (indicator, factor), group in ee.groupby(["indicator", "factor"], sort=False):
        values = group["elementary_effect"].to_numpy(dtype=float)
        sigma = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
        stats_rows.append({
            "indicator": indicator,
            "factor": factor,
            "n_effects": len(values),
            "mu": float(np.mean(values)),
            "mu_star": float(np.mean(np.abs(values))),
            "variance": float(np.var(values, ddof=1)) if len(values) > 1 else np.nan,
            "sigma": sigma,
            "mu_star_conf": bootstrap_mu_star_ci(values, rng),
            "min_ee": float(np.min(values)),
            "max_ee": float(np.max(values)),
        })
    stats = pd.DataFrame(stats_rows)
    stats["rank_mu_star"] = stats.groupby("indicator")["mu_star"].rank(method="min", ascending=False).astype(int)
    stats = stats.sort_values(["indicator", "rank_mu_star", "factor"]).reset_index(drop=True)

    # Matrici utili per tesi/analisi successive.
    mu_star_matrix = stats.pivot(index="factor", columns="indicator", values="mu_star")
    variance_matrix = stats.pivot(index="factor", columns="indicator", values="variance")
    ranking_matrix = stats.pivot(index="factor", columns="indicator", values="rank_mu_star")

    data.to_csv(output_dir / "assembled_inputs_outputs.csv", index=False)
    ee.to_csv(output_dir / "elementary_effects.csv", index=False)
    stats.to_csv(output_dir / "morris_statistics.csv", index=False)
    mu_star_matrix.to_csv(output_dir / "mu_star_matrix.csv")
    variance_matrix.to_csv(output_dir / "variance_matrix.csv")
    ranking_matrix.to_csv(output_dir / "ranking_mu_star.csv")
    pd.DataFrame(issues, columns=["run_id", "level", "message"]).to_csv(output_dir / "validation_issues.csv", index=False)

    make_plots(stats, output_dir)

    metadata = {
        "plan_dir": str(plan_dir),
        "runs_analyzed": int(len(data)),
        "trajectories_analyzed": [int(x) for x in complete_trajectories],
        "n_factors": len(factor_order),
        "n_indicators": len(indicator_order),
        "num_levels": NUM_LEVELS,
        "expected_delta": delta_expected,
        "variance_definition": "sample variance of elementary effects (ddof=1)",
        "sigma_definition": "sample standard deviation of elementary effects (ddof=1)",
        "mu_star_conf_definition": "bootstrap symmetric half-width at 95% confidence",
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "seed": SEED,
        "input_file": INPUT_FILE,
        "capacity_factors_file": str(capacity_factors_path),
        "target_indicators": list(TARGET_INDICATORS),
        "factors": factor_order,
        "indicators": indicator_order,
    }
    with open(output_dir / "analysis_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("Analisi completata: {}".format(output_dir))
    print("Run: {} | traiettorie: {} | fattori: {} | indicatori: {}".format(
        len(data), len(complete_trajectories), len(factor_order), len(indicator_order)
    ))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("ERRORE: {}".format(exc), file=sys.stderr)
        sys.exit(1)
