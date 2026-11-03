#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recalculate two missing electricity-supply indicators from TAR archives.

Indicators:
  average_operational_cost_electricity_supply
      = total_operational_cost / total_generation_including_import
  average_emission_factor_electricity_supply
      = total_co2_emissions / total_generation_including_import

The script reads archives directly, without unpacking them. It prefers a plan-level
`indicators_recalculated_new_summary.csv`; if absent, it reads each run-level
`operational_indicators_recalculated_new.xlsx` (sheet `Summary`).
"""
from __future__ import annotations

import argparse
import io
import re
import tarfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

COST = "total_operational_cost"
EMISSIONS = "total_co2_emissions"
SUPPLY = "total_generation_including_import"
AVG_COST = "average_operational_cost_electricity_supply"
AVG_EF = "average_emission_factor_electricity_supply"
REQUIRED = (COST, EMISSIONS, SUPPLY)
SUMMARY_NAME = "indicators_recalculated_new_summary.csv"
RUN_XLSX_NAME = "operational_indicators_recalculated_new.xlsx"
RUN_RE = re.compile(r"(?:^|/)(T\d+_S\d+)(?:/|$)", re.IGNORECASE)
ARCHIVE_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")


def archive_stem(path: Path) -> str:
    name = path.name
    for suffix in sorted(ARCHIVE_SUFFIXES, key=len, reverse=True):
        if name.lower().endswith(suffix):
            return name[:-len(suffix)]
    return path.stem


def find_archives(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    archives = [p for p in root.rglob("*") if p.is_file() and any(
        p.name.lower().endswith(s) for s in ARCHIVE_SUFFIXES
    )]
    return sorted(archives)


def member_bytes(tf: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    stream = tf.extractfile(member)
    if stream is None:
        raise OSError(f"Cannot read archive member: {member.name}")
    return stream.read()


def normalise_frame(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"{source}: missing columns: {', '.join(missing)}")

    for column in REQUIRED:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    valid_supply = frame[SUPPLY].where(frame[SUPPLY] > 0)
    frame[AVG_COST] = frame[COST] / valid_supply
    frame[AVG_EF] = frame[EMISSIONS] / valid_supply

    invalid = valid_supply.isna() | ~np.isfinite(valid_supply)
    if invalid.any():
        print(f"WARNING: {source}: {int(invalid.sum())} rows have invalid/non-positive supply; ratios set to NaN.")
    return frame


def read_plan_summary(tf: tarfile.TarFile, members: list[tarfile.TarInfo]) -> tuple[pd.DataFrame, str] | None:
    candidates = [m for m in members if PurePosixPath(m.name).name.casefold() == SUMMARY_NAME.casefold()]
    if not candidates:
        return None
    # Prefer the shallowest path, normally the plan-level summary.
    member = min(candidates, key=lambda m: len(PurePosixPath(m.name).parts))
    frame = pd.read_csv(io.BytesIO(member_bytes(tf, member)))
    return normalise_frame(frame, member.name), member.name


def read_run_workbooks(tf: tarfile.TarFile, members: list[tarfile.TarInfo]) -> tuple[pd.DataFrame, str]:
    candidates = [m for m in members if PurePosixPath(m.name).name.casefold() == RUN_XLSX_NAME.casefold()]
    if not candidates:
        raise FileNotFoundError(
            f"Archive contains neither {SUMMARY_NAME} nor {RUN_XLSX_NAME}."
        )

    rows: list[dict] = []
    errors: list[str] = []
    for number, member in enumerate(sorted(candidates, key=lambda m: m.name), start=1):
        match = RUN_RE.search(member.name.replace("\\", "/"))
        run_id = match.group(1).upper() if match else PurePosixPath(member.name).parent.name
        try:
            summary = pd.read_excel(
                io.BytesIO(member_bytes(tf, member)), sheet_name="Summary", engine="openpyxl"
            )
            if summary.empty:
                raise ValueError("empty Summary sheet")
            row = summary.iloc[[0]].copy()
            row.insert(0, "run_id", run_id)
            calculated = normalise_frame(row, member.name)
            rows.append(calculated.iloc[0].to_dict())
        except Exception as exc:  # continue, then fail with a complete report
            errors.append(f"{member.name}: {exc}")
        if number % 50 == 0 or number == len(candidates):
            print(f"  workbooks read: {number}/{len(candidates)}")

    if errors:
        preview = "\n".join(f"  - {e}" for e in errors[:20])
        more = "" if len(errors) <= 20 else f"\n  ... and {len(errors)-20} more"
        raise RuntimeError(f"Failed to read {len(errors)} workbooks:\n{preview}{more}")
    return pd.DataFrame(rows), f"{len(candidates)} run-level workbooks"


def process_archive(path: Path, output_dir: Path) -> pd.DataFrame:
    plan = archive_stem(path)
    print(f"\n=== {plan} ===\nArchive: {path}")
    with tarfile.open(path, mode="r:*") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
        found = read_plan_summary(tf, members)
        if found is None:
            frame, source = read_run_workbooks(tf, members)
        else:
            frame, source = found
    if "run_id" not in frame.columns:
        frame.insert(0, "run_id", [f"row_{i:03d}" for i in range(len(frame))])
    frame.insert(0, "plan", plan)

    output_dir.mkdir(parents=True, exist_ok=True)
    full_path = output_dir / f"{plan}_indicators_recalculated_with_average_supply.csv"
    only_path = output_dir / f"{plan}_average_supply_indicators.csv"
    frame.to_csv(full_path, index=False)
    frame[["plan", "run_id", AVG_COST, AVG_EF]].to_csv(only_path, index=False)
    print(f"Source: {source}\nRows: {len(frame)}\nSaved: {full_path}\nSaved: {only_path}")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate average cost and emission factor of electricity supply from TAR archives."
    )
    parser.add_argument(
        "--input", type=Path, required=True, nargs="+",
        help=("One or more TAR archives or directories recursively containing "
              "TAR archives. Example: --input C:\\Morris_results "
              "C:\\Morris_results_remaining")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("average_supply_indicators"),
                        help="Output directory (default: ./average_supply_indicators).")
    parser.add_argument("--expected-runs", type=int, default=350,
                        help="Expected rows per plan; use 0 to disable the check (default: 350).")
    args = parser.parse_args()

    input_paths = [path.expanduser().resolve() for path in args.input]
    output_dir = args.output_dir.expanduser().resolve()

    missing_inputs = [path for path in input_paths if not path.exists()]
    if missing_inputs:
        formatted = "\n  - ".join(str(path) for path in missing_inputs)
        raise FileNotFoundError(f"Input path(s) not found:\n  - {formatted}")

    # Collect archives from every input location in one execution. Resolve and
    # de-duplicate paths in case directories overlap or the same archive is
    # supplied both directly and through a parent directory.
    archive_map: dict[Path, Path] = {}
    for input_path in input_paths:
        for archive in find_archives(input_path):
            archive_map[archive.resolve()] = archive.resolve()
    archives = sorted(archive_map.values(), key=lambda path: str(path).casefold())
    if not archives:
        formatted = "\n  - ".join(str(path) for path in input_paths)
        raise FileNotFoundError(
            f"No supported TAR archives found in the supplied input path(s):\n  - {formatted}"
        )

    print("Input locations:")
    for input_path in input_paths:
        print(f"  - {input_path}")
    print(f"Unique archives found: {len(archives)}")

    all_frames: list[pd.DataFrame] = []
    failures: list[str] = []
    for archive in archives:
        try:
            frame = process_archive(archive, output_dir)
            if args.expected_runs > 0 and len(frame) != args.expected_runs:
                print(f"WARNING: {archive.name}: {len(frame)} rows, expected {args.expected_runs}.")
            all_frames.append(frame)
        except Exception as exc:
            failures.append(f"{archive}: {exc}")
            print(f"ERROR: {archive}: {exc}")

    if all_frames:
        combined = pd.concat(all_frames, ignore_index=True, sort=False)
        combined_path = output_dir / "all_plans_indicators_recalculated_with_average_supply.csv"
        combined_only_path = output_dir / "all_plans_average_supply_indicators.csv"
        combined.to_csv(combined_path, index=False)
        combined[["plan", "run_id", AVG_COST, AVG_EF]].to_csv(combined_only_path, index=False)
        print(f"\nCombined outputs:\n  {combined_path}\n  {combined_only_path}")

    if failures:
        report = output_dir / "recalculation_errors.txt"
        output_dir.mkdir(parents=True, exist_ok=True)
        report.write_text("\n\n".join(failures), encoding="utf-8")
        raise SystemExit(f"Completed with {len(failures)} failed archive(s). See: {report}")

    print(f"\nCompleted successfully: {len(all_frames)} archive(s), {sum(map(len, all_frames))} rows.")


if __name__ == "__main__":
    main()

