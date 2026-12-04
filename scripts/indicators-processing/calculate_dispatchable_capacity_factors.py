#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Calculate three aggregate annual capacity-factor indicators for Morris runs.

The script is intended for one national plan at a time. It reads each run's
operational_indicators_recalculated_new.xlsx (sheet "Summary") and installed energy capacities from the plan/run-specific Calliope YAML
override(s), falling back to location_constraints.yaml whenever a location-tech
capacity is absent from the override(s).

Definitions
-----------
CF_dispatchable = G(Biomass + Biomass_CCS + SMR + NGT + NGT_CCS + Oil)
                  / [8760 * C(same technologies)]
CF_dispatchable_import = [G(dispatchable) + G(Import)]
                         / [8760 * (C(dispatchable) + C(Import))]
CF_NGT = G(NGT + NGT_CCS) / [8760 * C(NGT + NGT_CCS)]

Generation and capacity must use coherent energy/power units (e.g. MWh and MW,
or kWh and kW). Technology-specific generation is reconstructed from the
production shares, whose denominator in the existing indicator pipeline is
DOMESTIC generation excluding imports. Import generation is reconstructed from
total_generation_including_import and import_dependence.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml

DISPATCHABLE = ("Biomass", "Biomass_CCS", "SMR", "NGT", "NGT_CCS", "Oil")
DISPATCHABLE_WITH_IMPORT = DISPATCHABLE + ("Import",)
NATURAL_GAS = ("NGT", "NGT_CCS")

INDICATOR_FILES = (
    "operational_indicators_recalculated_new.xlsx",
    "operational_indicators.xlsx",
)


def norm(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def as_number(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def find_column(frame: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    by_norm = {norm(c): str(c) for c in frame.columns}
    for candidate in candidates:
        if norm(candidate) in by_norm:
            return by_norm[norm(candidate)]
    return None


def read_summary(path: Path) -> pd.Series:
    frame = pd.read_excel(path, sheet_name="Summary", engine="openpyxl")
    if frame.empty:
        raise ValueError(f"Empty Summary sheet: {path}")
    if len(frame) != 1:
        # Existing files should have one row; using the first non-empty row is
        # safer than silently aggregating rows with unknown meaning.
        frame = frame.dropna(how="all")
    if len(frame) != 1:
        raise ValueError(f"Expected one Summary row, found {len(frame)}: {path}")
    return frame.iloc[0]


def nested_get_number(mapping: dict[str, Any], keys: Iterable[str]) -> float:
    lookup = {norm(k): v for k, v in mapping.items()}
    for key in keys:
        if norm(key) in lookup:
            return as_number(lookup[norm(key)])
    return math.nan


def collect_location_capacities(
    node: Any, result: dict[tuple[str, str], tuple[str, str, float]]
) -> None:
    """Recursively collect capacities keyed by normalized (location, technology)."""
    if isinstance(node, dict):
        locations = node.get("locations")
        if isinstance(locations, dict):
            for location_name, location_data in locations.items():
                if not isinstance(location_data, dict):
                    continue
                techs = location_data.get("techs", {})
                if not isinstance(techs, dict):
                    continue
                for tech_name, tech_data in techs.items():
                    if not isinstance(tech_data, dict):
                        continue
                    constraints = tech_data.get("constraints", {})
                    if not isinstance(constraints, dict):
                        continue
                    cap = nested_get_number(
                        constraints,
                        ("energy_cap_equals", "energy_cap_max", "energy_cap"),
                    )
                    if math.isfinite(cap):
                        key = (norm(location_name), norm(tech_name))
                        result[key] = (str(location_name), str(tech_name), cap)
        for value in node.values():
            collect_location_capacities(value, result)
    elif isinstance(node, list):
        for value in node:
            collect_location_capacities(value, result)


def read_capacity_entries(yaml_paths: list[Path]) -> dict[tuple[str, str], tuple[str, str, float]]:
    entries: dict[tuple[str, str], tuple[str, str, float]] = {}
    for path in yaml_paths:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        collect_location_capacities(data, entries)
    return entries


def load_capacities(
    override_paths: list[Path], location_constraints_path: Path
) -> tuple[dict[str, float], dict[str, int]]:
    """Load location-level capacities, with overrides taking precedence.

    Precedence is applied separately to every (location, technology) pair:
    1. capacity found in an override;
    2. otherwise capacity from location_constraints.yaml.
    This avoids both double-counting and replacing an entire technology merely
    because the override changes it in one market zone.
    """
    base = read_capacity_entries([location_constraints_path])
    override = read_capacity_entries(override_paths)
    combined = dict(base)
    combined.update(override)

    canonical: dict[str, float] = {}
    source_counts: dict[str, int] = {}
    for requested in set(DISPATCHABLE_WITH_IMPORT):
        requested_norm = norm(requested)
        canonical[requested] = sum(
            value
            for (_, tech_norm), (_, _, value) in combined.items()
            if tech_norm == requested_norm
        )
        source_counts[f"{requested}_override"] = sum(
            1 for (_, tech_norm) in override if tech_norm == requested_norm
        )
        source_counts[f"{requested}_location_constraints"] = sum(
            1
            for key in base
            if key[1] == requested_norm and key not in override
        )
    return canonical, source_counts


def value_from_row(row: pd.Series, candidates: Iterable[str]) -> float:
    by_norm = {norm(c): c for c in row.index}
    for candidate in candidates:
        column = by_norm.get(norm(candidate))
        if column is not None:
            value = as_number(row[column])
            if math.isfinite(value):
                return value
    return math.nan


def share_to_fraction(value: float, name: str) -> float:
    if not math.isfinite(value):
        return math.nan
    # Existing production_share/import_dependence indicators are normally 0-1.
    # Values >1 and <=100 are interpreted as percentages, with an explicit log.
    if 1.0 < value <= 100.0:
        print(f"WARNING: {name}={value:g} interpreted as percent and divided by 100.")
        value /= 100.0
    if value < -1e-9 or value > 1.0 + 1e-9:
        raise ValueError(f"Invalid share {name}={value}; expected 0-1 or 0-100%.")
    return min(max(value, 0.0), 1.0)


def reconstruct_generation(row: pd.Series) -> tuple[dict[str, float], dict[str, float]]:
    diagnostics: dict[str, float] = {}

    total_including_import = value_from_row(
        row,
        ("total_generation_including_import", "total_electricity_supply"),
    )
    if not math.isfinite(total_including_import) or total_including_import <= 0:
        raise ValueError("Missing/non-positive total_generation_including_import.")

    import_generation = value_from_row(
        row,
        ("total_generation_Import", "generation_Import", "import_generation"),
    )
    import_dependence = value_from_row(row, ("import_dependence", "import_share"))
    if math.isfinite(import_generation):
        domestic_generation = total_including_import - import_generation
        reconstructed_import = False
    elif math.isfinite(import_dependence):
        import_dependence = share_to_fraction(import_dependence, "import_dependence")
        import_generation = total_including_import * import_dependence
        domestic_generation = total_including_import - import_generation
        reconstructed_import = True
    else:
        domestic_generation = value_from_row(
            row,
            ("total_domestic_generation", "total_generation_excluding_import"),
        )
        if not math.isfinite(domestic_generation):
            raise ValueError(
                "Cannot reconstruct domestic/import generation: neither direct import "
                "generation nor import_dependence/domestic generation is available."
            )
        import_generation = total_including_import - domestic_generation
        reconstructed_import = True

    if domestic_generation < -1e-7 or import_generation < -1e-7:
        raise ValueError("Reconstructed domestic or import generation is negative.")

    generation: dict[str, float] = {"Import": max(import_generation, 0.0)}
    missing_shares: list[str] = []
    for tech in DISPATCHABLE:
        direct = value_from_row(
            row,
            (
                f"total_generation_{tech}",
                f"generation_{tech}",
                f"electricity_generation_{tech}",
            ),
        )
        if math.isfinite(direct):
            generation[tech] = direct
            continue
        share = value_from_row(row, (f"production_share_{tech}",))
        if math.isfinite(share):
            generation[tech] = domestic_generation * share_to_fraction(
                share, f"production_share_{tech}"
            )
        else:
            generation[tech] = 0.0
            missing_shares.append(tech)

    diagnostics.update(
        total_generation_including_import=total_including_import,
        reconstructed_domestic_generation=domestic_generation,
        reconstructed_import_generation=import_generation,
        import_generation_reconstructed=float(reconstructed_import),
        missing_generation_columns_count=float(len(missing_shares)),
    )
    return generation, diagnostics


def aggregate_cf(
    generation: dict[str, float], capacities: dict[str, float], techs: Iterable[str], hours: float
) -> tuple[float, float, float]:
    tech_list = tuple(techs)
    numerator = sum(generation.get(t, 0.0) for t in tech_list)
    denominator_capacity = sum(capacities.get(t, 0.0) for t in tech_list)
    if denominator_capacity <= 0:
        if abs(numerator) <= 1e-12:
            return math.nan, numerator, denominator_capacity
        raise ValueError(
            f"Positive generation ({numerator:g}) but zero capacity for {tech_list}."
        )
    return numerator / (denominator_capacity * hours), numerator, denominator_capacity


def locate_indicator_file(run_dir: Path) -> Path | None:
    for filename in INDICATOR_FILES:
        candidate = run_dir / filename
        if candidate.is_file():
            return candidate
    return None


def run_id_sort_key(run_id: str) -> tuple[int, int, str]:
    match = re.fullmatch(r"T(\d+)_S(\d+)", run_id, flags=re.IGNORECASE)
    return (int(match.group(1)), int(match.group(2)), run_id) if match else (10**9, 10**9, run_id)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate three aggregate dispatchable capacity-factor indicators."
    )
    parser.add_argument("--plan-dir", type=Path, required=True,
                        help="Plan directory containing runs/T##_S##.")
    parser.add_argument("--override", type=Path, action="append", required=True,
                        help="Plan/run-specific YAML override. Repeat for multiple YAML files.")
    parser.add_argument(
        "--location-constraints",
        type=Path,
        required=True,
        help="Base location_constraints.yaml used only where an override has no capacity.",
    )
    parser.add_argument("--hours", type=float, default=8760.0,
                        help="Annual equivalent hours; default 8760.")
    parser.add_argument("--expected-runs", type=int, default=350)
    parser.add_argument("--output", type=Path, default=None,
                        help="Output CSV; default <plan-dir>/dispatchable_capacity_factors.csv.")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Write valid runs even if fewer than expected are found.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    plan_dir = args.plan_dir.resolve()
    runs_dir = plan_dir / "runs"
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"Runs directory not found: {runs_dir}")
    for path in args.override:
        if not path.is_file():
            raise FileNotFoundError(f"Override YAML not found: {path}")
    if not args.location_constraints.is_file():
        raise FileNotFoundError(
            f"Location constraints YAML not found: {args.location_constraints}"
        )
    if args.hours <= 0:
        raise ValueError("--hours must be positive.")

    capacities, capacity_sources = load_capacities(
        [p.resolve() for p in args.override],
        args.location_constraints.resolve(),
    )
    print("Installed capacities (override first, then location_constraints fallback):")
    for tech in DISPATCHABLE_WITH_IMPORT:
        print(
            f"  {tech:12s}: {capacities.get(tech, 0.0):g} "
            f"[override locations={capacity_sources[f'{tech}_override']}, "
            f"fallback locations={capacity_sources[f'{tech}_location_constraints']}]"
        )

    run_dirs = sorted(
        (p for p in runs_dir.iterdir() if p.is_dir() and re.fullmatch(r"T\d+_S\d+", p.name)),
        key=lambda p: run_id_sort_key(p.name),
    )
    records: list[dict[str, Any]] = []
    errors: list[str] = []

    for run_dir in run_dirs:
        indicator_path = locate_indicator_file(run_dir)
        if indicator_path is None:
            errors.append(f"{run_dir.name}: operational indicator file not found")
            continue
        try:
            row = read_summary(indicator_path)
            generation, diag = reconstruct_generation(row)
            cf_all, gen_all, cap_all = aggregate_cf(
                generation, capacities, DISPATCHABLE, args.hours
            )
            cf_import, gen_import, cap_import = aggregate_cf(
                generation, capacities, DISPATCHABLE_WITH_IMPORT, args.hours
            )
            cf_ng, gen_ng, cap_ng = aggregate_cf(
                generation, capacities, NATURAL_GAS, args.hours
            )
            record: dict[str, Any] = {
                "run_id": run_dir.name,
                "capacity_factor_dispatchable": cf_all,
                "capacity_factor_dispatchable_including_import": cf_import,
                "capacity_factor_NGT_NGT_CCS": cf_ng,
                "generation_dispatchable": gen_all,
                "capacity_dispatchable": cap_all,
                "generation_dispatchable_including_import": gen_import,
                "capacity_dispatchable_including_import": cap_import,
                "generation_NGT_NGT_CCS": gen_ng,
                "capacity_NGT_NGT_CCS": cap_ng,
                **diag,
            }
            for tech in DISPATCHABLE_WITH_IMPORT:
                record[f"generation_{tech}"] = generation.get(tech, 0.0)
                record[f"capacity_{tech}"] = capacities.get(tech, 0.0)
            records.append(record)
        except Exception as exc:
            errors.append(f"{run_dir.name}: {type(exc).__name__}: {exc}")

    if errors:
        print("\nErrors/warnings:", file=sys.stderr)
        for line in errors:
            print(f"  {line}", file=sys.stderr)

    if not records:
        raise RuntimeError("No valid run was processed.")
    if len(records) != args.expected_runs and not args.allow_incomplete:
        raise RuntimeError(
            f"Processed {len(records)} valid runs, expected {args.expected_runs}. "
            "No output written. Use --allow-incomplete only for diagnostics."
        )

    output = args.output.resolve() if args.output else plan_dir / "dispatchable_capacity_factors.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records).sort_values(
        "run_id", key=lambda s: s.map(run_id_sort_key)
    )

    # Final numerical sanity checks. Aggregate CF > 1 can occur only if energy
    # and capacity units/hours are inconsistent or capacity is incomplete.
    cf_columns = [
        "capacity_factor_dispatchable",
        "capacity_factor_dispatchable_including_import",
        "capacity_factor_NGT_NGT_CCS",
    ]
    for column in cf_columns:
        bad = frame[column].dropna() > 1.000001
        if bad.any():
            bad_runs = frame.loc[bad, "run_id"].tolist()[:10]
            raise ValueError(
                f"{column} > 1 for {bad.sum()} run(s), e.g. {bad_runs}. "
                "Check capacity completeness, units, and --hours."
            )

    frame.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"\nOutput written: {output}")

    # If the plan-level indicator summary exists, create a non-destructive copy
    # with the three new Morris outputs appended. The original is never changed.
    source_summary = plan_dir / "indicators_recalculated_new_summary.csv"
    if source_summary.is_file():
        summary = pd.read_csv(source_summary)
        run_column = find_column(summary, ("run_id", "run"))
        if run_column is None:
            print(
                f"WARNING: {source_summary.name} has no run_id column; merged summary skipped.",
                file=sys.stderr,
            )
        else:
            additions = frame[["run_id", *cf_columns]].copy()
            merged = summary.merge(
                additions,
                how="left",
                left_on=run_column,
                right_on="run_id",
                validate="one_to_one",
                suffixes=("", "_new"),
            )
            if run_column != "run_id" and "run_id" in merged.columns:
                merged = merged.drop(columns=["run_id"])
            merged_path = plan_dir / "indicators_recalculated_new_summary_with_capacity_factors.csv"
            merged.to_csv(merged_path, index=False, encoding="utf-8-sig")
            missing_merge = merged[cf_columns].isna().all(axis=1).sum()
            if missing_merge:
                raise ValueError(
                    f"Merged summary contains {missing_merge} unmatched run(s); check run_id values."
                )
            print(f"Merged Morris input written: {merged_path}")

    print(f"Valid runs: {len(frame)} | errors: {len(errors)}")
    print(frame[cf_columns].describe().to_string())
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
