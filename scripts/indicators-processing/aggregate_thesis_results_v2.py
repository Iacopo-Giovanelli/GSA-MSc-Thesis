from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

PLANS = ("DE_2040", "GA_2040", "PNIEC_2030", "NUC_2050", "RES_2050")
INDICATOR_NAME = "operational_indicators_recalculated_new.xlsx"
INPUT_NAME = "realized_inputs.csv"


def normalize_column(value: object) -> str:
    text = str(value).strip()
    text = re.sub(r"[^A-Za-z0-9]+", "_", text)
    return text.strip("_").lower()


def extract_run_id(path: Path) -> tuple[str, int, int]:
    """Extract Morris trajectory and step from a Txx_Sxx directory."""
    for part in reversed(path.parts):
        match = re.fullmatch(r"T(\d+)_S(\d+)", part, flags=re.IGNORECASE)
        if match:
            trajectory = int(match.group(1))
            step = int(match.group(2))
            run_id = f"T{trajectory:02d}_S{step:02d}"
            return run_id, trajectory, step
    raise ValueError(f"Identificativo Txx_Sxx non trovato nel percorso: {path}")


def scalarize_table(df: pd.DataFrame, prefix: str = "") -> dict[str, object]:
    if df.empty:
        return {}

    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if df.empty:
        return {}

    df.columns = [normalize_column(c) for c in df.columns]

    # Common format: one row containing all values.
    if len(df) == 1:
        return {
            f"{prefix}{col}": value
            for col, value in df.iloc[0].items()
        }

    # Common format: first column contains indicator/parameter names,
    # second column contains scalar values.
    if df.shape[1] == 2 and df.iloc[:, 0].is_unique:
        result: dict[str, object] = {}
        for key, value in zip(df.iloc[:, 0], df.iloc[:, 1]):
            result[f"{prefix}{normalize_column(key)}"] = value
        return result

    # Fallback: preserve every cell with row-indexed columns.
    result = {}
    for row_number, (_, row) in enumerate(df.iterrows(), start=1):
        for col, value in row.items():
            if pd.notna(value):
                result[f"{prefix}{col}_row_{row_number}"] = value
    return result


def read_indicator_workbook(path: Path) -> dict[str, object]:
    sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl")
    result: dict[str, object] = {}
    multiple_sheets = len(sheets) > 1

    for sheet_name, df in sheets.items():
        prefix = f"ind_{normalize_column(sheet_name)}__" if multiple_sheets else "ind_"
        values = scalarize_table(df, prefix=prefix)
        for key, value in values.items():
            if key in result:
                raise ValueError(f"Colonna duplicata nel workbook: {key}")
            result[key] = value
    return result


def read_realized_inputs(path: Path) -> dict[str, object]:
    attempts = [
        {"sep": None, "engine": "python"},
        {"sep": ","},
        {"sep": ";"},
    ]
    last_error: Exception | None = None
    for kwargs in attempts:
        try:
            df = pd.read_csv(path, **kwargs)
            return scalarize_table(df, prefix="input_")
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Impossibile leggere {path}: {last_error}")


def find_nearest_input(indicator_path: Path, plan_root: Path) -> Path | None:
    current = indicator_path.parent
    while True:
        candidate = current / INPUT_NAME
        if candidate.exists():
            return candidate
        if current == plan_root:
            return None
        if plan_root not in current.parents:
            return None
        current = current.parent


def aggregate_plan(plan_root: Path, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    indicator_files = sorted(plan_root.rglob(INDICATOR_NAME))
    if not indicator_files:
        raise FileNotFoundError(f"Nessun {INDICATOR_NAME} trovato in {plan_root}")

    rows: list[dict[str, object]] = []
    issues: list[dict[str, object]] = []

    for number, indicator_path in enumerate(indicator_files, start=1):
        relative_path = indicator_path.relative_to(plan_root)
        run_id, trajectory, step = extract_run_id(relative_path)
        row: dict[str, object] = {
            "plan": plan_root.name,
            "run_id": run_id,
            "trajectory": trajectory,
            "step": step,
            "indicator_relative_path": str(relative_path),
        }

        try:
            row.update(read_indicator_workbook(indicator_path))
        except Exception as exc:
            issues.append({
                "plan": plan_root.name,
                "run_id": run_id,
                "file": str(indicator_path),
                "issue": f"indicator_read_error: {exc}",
            })

        input_path = find_nearest_input(indicator_path, plan_root)
        if input_path is None:
            issues.append({
                "plan": plan_root.name,
                "run_id": run_id,
                "file": str(indicator_path),
                "issue": "realized_inputs.csv non trovato nella cartella della run o nei suoi parent",
            })
        else:
            row["inputs_relative_path"] = str(input_path.relative_to(plan_root))
            try:
                row.update(read_realized_inputs(input_path))
            except Exception as exc:
                issues.append({
                    "plan": plan_root.name,
                    "run_id": run_id,
                    "file": str(input_path),
                    "issue": f"inputs_read_error: {exc}",
                })

        rows.append(row)
        if number % 50 == 0 or number == len(indicator_files):
            print(f"{plan_root.name}: {number}/{len(indicator_files)} run elaborate")

    df = pd.DataFrame(rows)
    df = df.sort_values(
        ["trajectory", "step"],
        na_position="last",
    ).reset_index(drop=True)

    duplicate_mask = df.duplicated(subset=["plan", "run_id"], keep=False)
    for _, duplicate in df.loc[duplicate_mask, ["plan", "run_id", "indicator_relative_path"]].iterrows():
        issues.append({
            "plan": duplicate["plan"],
            "run_id": duplicate["run_id"],
            "file": duplicate["indicator_relative_path"],
            "issue": "run_id duplicato",
        })

    issues_df = pd.DataFrame(issues, columns=["plan", "run_id", "file", "issue"])

    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / f"{plan_root.name}_runs_aggregated.csv", index=False, encoding="utf-8-sig")
    if not issues_df.empty:
        issues_df.to_csv(output_dir / f"{plan_root.name}_aggregation_issues.csv", index=False, encoding="utf-8-sig")

    return df, issues_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggrega realized_inputs.csv e operational indicators per cinque piani della tesi."
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path.home() / "Desktop" / "Thesis_Repository_Source",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home() / "Desktop" / "Thesis_GitHub" / "data" / "aggregated",
    )
    args = parser.parse_args()

    all_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []

    for plan in PLANS:
        plan_root = args.source_root / plan
        if not plan_root.exists():
            raise FileNotFoundError(f"Cartella del piano non trovata: {plan_root}")

        df, issues = aggregate_plan(plan_root, args.output_dir)
        all_frames.append(df)
        summary_rows.append({
            "plan": plan,
            "aggregated_runs": len(df),
            "columns": len(df.columns),
            "issues": len(issues),
        })

    combined = pd.concat(all_frames, ignore_index=True, sort=False)
    combined.to_csv(
        args.output_dir / "all_plans_runs_aggregated.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output_dir / "aggregation_summary.csv", index=False, encoding="utf-8-sig")

    print("\nRiepilogo:")
    print(summary.to_string(index=False))
    print(f"\nOutput salvati in: {args.output_dir}")

    if not all(summary["aggregated_runs"] == 350):
        raise SystemExit("ATTENZIONE: almeno un piano non contiene esattamente 350 run aggregate.")


if __name__ == "__main__":
    main()
