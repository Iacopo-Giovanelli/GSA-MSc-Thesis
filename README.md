# Global sensitivity and vulnerability analysis of the Italian Power-System
This repository contains the modelling, post-processing and uncertainty
analysis workflow developed for a Master's thesis in Energy Engineering at
Politecnico di Milano.

The study evaluates the operational robustness of five alternative national
electricity capacity plans using a seven-region Calliope model representing
the Italian electricity market zones.

## Methodology

The analysis includes:

- operation of 5 alternative national capacity plans;
- selection of 10 morris trajectories out of 1000 generated;
- simulation of 350 uncertainty scenarios per plan;
- calculation and validation of operational indicators;
- global sensitivity analysis using the Morris method;
- vulnerability assessment under deep uncertainty;
- scenario discovery using the Patient Rule Induction Method;
- comparison of operational costs, carbon dioxide emissions and natural gas
  dependence.

A total of 1,750 model runs are analysed.

## Repository structure

- `model/`: Calliope model configuration and input definitions;
- `scenarios/`: capacity plans and uncertainty definitions;
- `scripts/`: model execution, post-processing and analysis code;
- `data/aggregated/`: aggregated uncertain inputs and operational indicators;
- `data/nominal/`: selected nominal-plan results;
- `results/`: Morris, PRIM, DMDU and graphical outputs;
- `docs/`: methodology and reproducibility documentation;
- `tests/`: validation tests for the post-processing workflow.

## Data organisation

Complete Calliope outputs and individual per-run files are not stored in this
repository because of their size.

The repository provides aggregated datasets containing:

- 350 runs for each capacity plan;
- 1,750 runs in total;
- Morris trajectory and step identifiers;
- realised uncertain inputs;
- recalculated operational indicators.

## Reproducibility

Detailed environment and execution instructions will be added in
`docs/reproducibility.md`.

## Citation

Citation metadata will be provided in `CITATION.cff`.

## Licence

Software and data licences will be assigned after verification of the
licensing conditions of all external datasets.
