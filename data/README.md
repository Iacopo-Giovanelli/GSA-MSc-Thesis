# Aggregated analysis data

This directory contains aggregated data for five national electricity
capacity plans.

## Files

- `DE_2040_runs_aggregated.csv`
- `GA_2040_runs_aggregated.csv`
- `PNIEC_2030_runs_aggregated.csv`
- `NUC_2050_runs_aggregated.csv`
- `RES_2050_runs_aggregated.csv`
- `all_plans_runs_aggregated.csv`
- `aggregation_summary.csv`

Each plan-specific dataset contains 350 Morris runs.

The combined dataset contains 1,750 rows. Each row represents a unique
combination of capacity plan, Morris trajectory and Morris step.

## Main identifier fields

- `plan`: capacity-plan identifier;
- `run_id`: Morris run identifier in `Txx_Sxx` format;
- `trajectory`: Morris trajectory number;
- `step`: position within the Morris trajectory;
- `indicator_relative_path`: original relative path of the indicator file;
- `inputs_relative_path`: original relative path of the realised-input file.

Input columns use the prefix `input_`.

Operational-indicator columns use the prefix `ind_`.

## Generation

The datasets were generated with:

`scripts/postprocessing/aggregate_thesis_results_v2.py`

Individual Excel and CSV files for the 1,750 runs are excluded from the
repository.
