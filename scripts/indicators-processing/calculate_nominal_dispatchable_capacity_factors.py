#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Calculate three annual capacity-factor indicators for one nominal plan case.

Run once per plan. The script reads:
- the nominal operational indicator workbook (sheet ``Summary``);
- installed capacities from the plan override YAML file(s);
- missing location-technology capacities from ``location_constraints.yaml``.

Definitions
-----------
CF_dispatchable = G(Biomass + Biomass_CCS + SMR + NGT + NGT_CCS + Oil)
                  / [hours * C(same technologies)]
CF_dispatchable_import = [G(dispatchable) + G(Import)]
                         / [hours * (C(dispatchable) + C(Import))]
CF_NGT = G(NGT + NGT_CCS) / [hours * C(NGT + NGT_CCS)]

The input workbook is never modified. Results are written to a new CSV.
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


def nested_get_number(mapping: dict[str, Any], keys: Iterable[str]) -> float:
    lookup = {norm(k): v for k, v in mapping.items()}
    for key in keys:
        if norm(key) in lookup:
            return as_number(lookup[norm(key)])
    return math.nan


def read_summary(path: Path) -> pd.Series:
    frame = pd.read_excel(path, sheet_name="Summary", engine="openpyxl")
    frame = frame.dropna(how="all")
    if len(frame) != 1:
        raise ValueError(
            f"Expected exactly one non-empty row in sheet Summary, found {len(frame)}: {path}"
        )
    return frame.iloc[0]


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
                        result[(norm(location_name), norm(tech_name))] = (
                            str(location_name), str(tech_name), cap
                        )
        for value in node.values():
            collect_location_capacities(value, result)
    elif isinstance(node, list):
        for value in node:
            collect_location_capacities(value, result)


def read_capacity_entries(
    yaml_paths: list[Path],
) -> dict[tuple[str, str], tuple[str, str, float]]:
    entries: dict[tuple[str, str], tuple[str, str, float]] = {}
    for path in yaml_paths:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        collect_location_capacities(data, entries)
    return entries


def load_capacities(
    override_paths: list[Path], location_constraints_path: Path
) -> tuple[dict[str, float], dict[str, int]]:
    """Override values take precedence for each (location, technology) pair."""
    base = read_capacity_entries([location_constraints_path])
    override = read_capacity_entries(override_paths)
    combined = dict(base)
    combined.update(override)

    capacities: dict[str, float] = {}
    source_counts: dict[str, int] = {}
    for requested in DISPATCHABLE_WITH_IMPORT:
        requested_norm = norm(requested)
        capacities[requested] = sum(
            value
            for (_, tech_norm), (_, _, value) in combined.items()
            if tech_norm == requested_norm
        )
        source_counts[f"{requested}_override"] = sum(
            1 for (_, tech_norm) in override if tech_norm == requested_norm
        )
        source_counts[f"{requested}_location_constraints"] = sum(
            1 for key in base if key[1] == requested_norm and key not in override
        )
    return capacities, source_counts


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
    if 1.0 < value <= 100.0:
        print(f"WARNING: {name}={value:g} interpreted as percent and divided by 100.")
        value /= 100.0
    if value < -1e-9 or value > 1.0 + 1e-9:
        raise ValueError(f"Invalid share {name}={value}; expected 0-1 or 0-100%.")
    return min(max(value, 0.0), 1.0)


def reconstruct_generation(
    row: pd.Series,
) -> tuple[dict[str, float], dict[str, float], list[str]]:
    total_including_import = value_from_row(
        row, ("total_generation_including_import", "total_electricity_supply")
    )
    if not math.isfinite(total_including_import) or total_including_import <= 0:
        raise ValueError("Missing/non-positive total_generation_including_import.")

    import_generation = value_from_row(
        row, ("total_generation_Import", "generation_Import", "import_generation")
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
            row, ("total_domestic_generation", "total_generation_excluding_import")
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

    diagnostics = {
        "total_generation_including_import": total_including_import,
        "reconstructed_domestic_generation": domestic_generation,
        "reconstructed_import_generation": import_generation,
        "import_generation_reconstructed": float(reconstructed_import),
        "missing_generation_columns_count": float(len(missing_shares)),
    }
    return generation, diagnostics, missing_shares


def aggregate_cf(
    generation: dict[str, float],
    capacities: dict[str, float],
    techs: Iterable[str],
    hours: float,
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


def locate_indicator_file(case_dir: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        path = explicit.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Operational indicator workbook not found: {path}")
        return path
    for filename in INDICATOR_FILES:
        candidate = case_dir / filename
        if candidate.is_file():
            return candidate
    expected = ", ".join(INDICATOR_FILES)
    raise FileNotFoundError(
        f"No operational indicator workbook in {case_dir}. Expected one of: {expected}. "
        "Alternatively pass --operational-indicators explicitly."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate three dispatchable capacity factors for one nominal plan case."
    )
    parser.add_argument(
        "--case-dir", type=Path, required=True,
        help="Directory of the nominal case; normally contains operational_indicators*.xlsx.",
    )
    parser.add_argument(
        "--operational-indicators", type=Path, default=None,
        help="Optional explicit operational indicator workbook path.",
    )
    parser.add_argument(
        "--override", type=Path, action="append", required=True,
        help="Plan-specific YAML override. Repeat for multiple YAML files; later files win.",
    )
    parser.add_argument(
        "--location-constraints", type=Path, required=True,
        help="Base location_constraints.yaml used where overrides contain no capacity.",
    )
    parser.add_argument("--hours", type=float, default=8760.0)
    parser.add_argument(
        "--plan-name", type=str, default=None,
        help="Plan label stored in the output; default is the case directory name.",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output CSV; default: <case-dir>/nominal_dispatchable_capacity_factors.csv.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    case_dir = args.case_dir.resolve()
    if not case_dir.is_dir():
        raise FileNotFoundError(f"Nominal case directory not found: {case_dir}")
    if args.hours <= 0:
        raise ValueError("--hours must be positive.")

    override_paths = [p.resolve() for p in args.override]
    for path in override_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Override YAML not found: {path}")
    location_constraints = args.location_constraints.resolve()
    if not location_constraints.is_file():
        raise FileNotFoundError(
            f"Location constraints YAML not found: {location_constraints}"
        )

    indicator_path = locate_indicator_file(case_dir, args.operational_indicators)
    capacities, capacity_sources = load_capacities(
        override_paths, location_constraints
    )

    print(f"Operational indicators: {indicator_path}")
    print("Installed capacities (override first, then location_constraints fallback):")
    for tech in DISPATCHABLE_WITH_IMPORT:
        print(
            f"  {tech:12s}: {capacities.get(tech, 0.0):g} "
            f"[override locations={capacity_sources[f'{tech}_override']}, "
            f"fallback locations={capacity_sources[f'{tech}_location_constraints']}]"
        )

    row = read_summary(indicator_path)
    generation, diagnostics, missing_shares = reconstruct_generation(row)
    if missing_shares:
        print(
            "WARNING: no direct generation or production share for: "
            + ", ".join(missing_shares)
            + "; generation set to zero.",
            file=sys.stderr,
        )

    cf_all, gen_all, cap_all = aggregate_cf(
        generation, capacities, DISPATCHABLE, args.hours
    )
    cf_import, gen_import, cap_import = aggregate_cf(
        generation, capacities, DISPATCHABLE_WITH_IMPORT, args.hours
    )
    cf_ng, gen_ng, cap_ng = aggregate_cf(
        generation, capacities, NATURAL_GAS, args.hours
    )

    plan_name = args.plan_name or case_dir.name
    record: dict[str, Any] = {
        "plan": plan_name,
        "capacity_factor_dispatchable": cf_all,
        "capacity_factor_dispatchable_including_import": cf_import,
        "capacity_factor_NGT_NGT_CCS": cf_ng,
        "generation_dispatchable": gen_all,
        "capacity_dispatchable": cap_all,
        "generation_dispatchable_including_import": gen_import,
        "capacity_dispatchable_including_import": cap_import,
        "generation_NGT_NGT_CCS": gen_ng,
        "capacity_NGT_NGT_CCS": cap_ng,
        **diagnostics,
    }
    for tech in DISPATCHABLE_WITH_IMPORT:
        record[f"generation_{tech}"] = generation.get(tech, 0.0)
        record[f"capacity_{tech}"] = capacities.get(tech, 0.0)

    cf_columns = (
        "capacity_factor_dispatchable",
        "capacity_factor_dispatchable_including_import",
        "capacity_factor_NGT_NGT_CCS",
    )
    for column in cf_columns:
        value = record[column]
        if math.isfinite(value) and value > 1.000001:
            raise ValueError(
                f"{column}={value:g} > 1. Check capacity completeness, units, and --hours."
            )

    output = (
        args.output.resolve()
        if args.output
        else case_dir / "nominal_dispatchable_capacity_factors.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([record]).to_csv(output, index=False, encoding="utf-8-sig")

    print(f"\nOutput written: {output}")
    print("\nCalculated indicators:")
    for column in cf_columns:
        value = record[column]
        print(f"  {column}: {value:.8f}" if math.isfinite(value) else f"  {column}: NaN")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
