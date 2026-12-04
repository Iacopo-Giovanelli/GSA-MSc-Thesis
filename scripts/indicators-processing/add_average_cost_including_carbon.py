#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

SUPPLY = "total_generation_including_import"
TOTAL_WITH_CARBON = "total_operational_cost_including_carbon"
AVG_COST = "average_operational_cost_electricity_supply"
AVG_COST_WITH_CARBON = "average_operational_cost_including_carbon_electricity_supply"
AVG_EF = "average_emission_factor_electricity_supply"


def calculate(df: pd.DataFrame, source: Path) -> pd.DataFrame:
    missing = [c for c in (SUPPLY, TOTAL_WITH_CARBON) if c not in df.columns]
    if missing:
        raise ValueError(f"{source}: missing {', '.join(missing)}")
    out = df.copy()
    supply = pd.to_numeric(out[SUPPLY], errors="coerce")
    valid = supply.where((supply > 0) & np.isfinite(supply))
    out[AVG_COST_WITH_CARBON] = pd.to_numeric(
        out[TOTAL_WITH_CARBON], errors="coerce"
    ) / valid
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.input_dir.expanduser().resolve()
    files = sorted(root.glob("*_indicators_recalculated_with_average_supply.csv"))
    files = [p for p in files if not p.name.startswith("all_plans_")]
    if not files:
        raise FileNotFoundError(f"No plan-level complete CSV files found in {root}")

    combined = []
    for path in files:
        df = calculate(pd.read_csv(path), path)
        df.to_csv(path, index=False)
        combined.append(df)

        prefix = path.name.removesuffix("_indicators_recalculated_with_average_supply.csv")
        only = root / f"{prefix}_average_supply_indicators.csv"
        cols = [c for c in ("plan", "run_id", AVG_COST, AVG_COST_WITH_CARBON, AVG_EF) if c in df.columns]
        df[cols].to_csv(only, index=False)
        print(f"Updated: {path.name}")
        print(f"Updated: {only.name}")

    all_df = pd.concat(combined, ignore_index=True, sort=False)
    full = root / "all_plans_indicators_recalculated_with_average_supply.csv"
    only = root / "all_plans_average_supply_indicators.csv"
    all_df.to_csv(full, index=False)
    cols = [c for c in ("plan", "run_id", AVG_COST, AVG_COST_WITH_CARBON, AVG_EF) if c in all_df.columns]
    all_df[cols].to_csv(only, index=False)
    print(f"Updated: {full}")
    print(f"Updated: {only}")
    print(f"Completed: {len(all_df)} rows, {len(combined)} plans.")

if __name__ == "__main__":
    main()
