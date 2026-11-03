# Model validation status

## Environment

- Python: 3.9.23
- Calliope: 0.6.10
- Conda environment: `calliope`

## Scenario-loading test

The following scenarios were successfully processed by Calliope without
running the optimisation:

- `DDS_DE_IT_2040`
- `DDS_GA_IT_2040`
- `PNIEC_2030`
- `PNIEC_NUC_2050`
- `PNIEC_RES_2050`

The test instantiates each model with `calliope.Model(...)` but does not call
`model.run()`.

## Model warnings

Calliope raised non-fatal warnings during preprocessing:

- `timeseries_datetime_format` is not recognised as a model setting;
- `flow_in_eff` and `flow_out_eff` are reported as unrecognised constraints
  for BESS and PHS;
- `demand_share_max` is reported as an unrecognised constraint for imports;
- the Import technology has a zero monetary interest rate;
- the monetary cost class remains included in the objective;
- Calliope 0.6.10 raises pandas-related future warnings.

These warnings reproduce the behaviour of the original modelling environment.
They have not been silently corrected in the repository.
