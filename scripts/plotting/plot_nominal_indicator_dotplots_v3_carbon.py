from pathlib import Path
import argparse
import math
import re

import matplotlib.pyplot as plt
import pandas as pd

# ============================================================
# SCENARI NOMINALI
# ============================================================

CASE_LABELS = {
    "results_PNIEC_nom": "PNIEC 2030",
    "results_DE_nom": "DDS-DE 2040",
    "results_GA_nom": "DDS-GA 2040",
    "results_NUC_nom": "PNIEC-NUC 2050",
    "results_RES_nom": "PNIEC-RES 2050",
}


# ============================================================
# COLORI DEGLI SCENARI
# ============================================================

CASE_COLORS = {
    "PNIEC 2030": "#4472C4",
    "DDS-DE 2040": "#70AD47",
    "DDS-GA 2040": "#ED7D31",
    "PNIEC-NUC 2050": "#7030A0",
    "PNIEC-RES 2050": "#00A6A6",
}


# ============================================================
# INDICATORI DA RAPPRESENTARE
# ============================================================
#
# Struttura:
#
# "nome_indicatore": (
#     "Titolo del grafico",
#     "Etichetta dell'asse x",
#     fattore_di_scala,
# )
#
# Il fattore di scala viene applicato soltanto nel grafico.
#
# I due indicatori aggiunti sono:
#
# average_emission_factor_electricity_supply
#     = total_co2_emissions
#       / total_generation_including_import
#
# average_operational_cost_electricity_supply
#     = total_operational_cost
#       / total_generation_including_import
#
# Ãˆ utilizzata la denominazione "Electricity Supply" perchÃ© il
# denominatore include sia la generazione nazionale sia le
# importazioni.
# ============================================================

INDICATORS = {
    "total_operational_cost": (
        "Total Operational Cost Excluding Carbon",
        "Total operational cost excluding carbon (EUR)",
        1.0,
    ),
    "total_carbon_cost": (
        "Total Carbon Cost",
        "Total carbon cost (EUR)",
        1.0,
    ),
    "total_operational_cost_including_carbon": (
        "Total Operational Cost Including Carbon",
        "Total operational cost including carbon (EUR)",
        1.0,
    ),
    "total_co2_emissions": (
        "Total CO2 Emissions",
        "Total CO2 emissions",
        1.0,
    ),
    "average_emission_factor_electricity_supply": (
        "Average Emission Factor of Electricity Supply",
        "Average emission factor (kgCO2/MWh)",
        1.0,
    ),
    "average_operational_cost_electricity_supply": (
        "Average Operational Cost of Electricity Supply Excluding Carbon",
        "Average operational cost excluding carbon (EUR/MWh)",
        1.0,
    ),
    "average_operational_cost_including_carbon_electricity_supply": (
        "Average Operational Cost of Electricity Supply Including Carbon",
        "Average operational cost including carbon (EUR/MWh)",
        1.0,
    ),
    "import_dependence": (
        "Import Dependence",
        "Import dependence (%)",
        100.0,
    ),
    "transmission_use_aggregate": (
        "Aggregate Transmission Use",
        "Aggregate transmission use (%)",
        100.0,
    ),
    "storage_use_BESS": (
        "BESS Storage Use",
        "Equivalent full discharge cycles",
        1.0,
    ),
    "storage_use_PHS": (
        "PHS Storage Use",
        "Equivalent full discharge cycles",
        1.0,
    ),
    "production_share_NGT": (
        "Natural Gas Production Share",
        "Share of electricity production (%)",
        100.0,
    ),
    "production_share_NGT_CCS": (
        "Natural Gas with CCS Production Share",
        "Share of electricity production (%)",
        100.0,
    ),
    "natural_gas_generation_traditional_ccs": (
        "Natural Gas Generation (Traditional + CCS)",
        "Share of electricity production (%)",
        100.0,
    ),
    "curtailment_Wind_onshore": (
        "Onshore Wind Curtailment",
        "Curtailment (%)",
        100.0,
    ),
    "curtailment_PV_utility": (
        "Utility-scale PV Curtailment",
        "Curtailment (%)",
        100.0,
    ),
}


# ============================================================
# INDICATORI CALCOLATI DALLO SCRIPT
# ============================================================

DERIVED_INDICATORS = {
    "natural_gas_generation_traditional_ccs",
    "average_emission_factor_electricity_supply",
    "average_operational_cost_electricity_supply",
    "average_operational_cost_including_carbon_electricity_supply",
}


# ============================================================
# COLONNE DA LEGGERE DAL FOGLIO SUMMARY
# ============================================================

SOURCE_INDICATORS = [
    indicator for indicator in INDICATORS if indicator not in DERIVED_INDICATORS
]

# Denominatore dei due nuovi indicatori.
if "total_generation_including_import" not in SOURCE_INDICATORS:
    SOURCE_INDICATORS.append("total_generation_including_import")


# ============================================================
# RICERCA DEL FILE EXCEL
# ============================================================


def find_indicator_workbook(results_dir: Path) -> Path:
    """
    Cerca il file Excel degli indicatori operativi nella
    cartella dello scenario nominale.

    Assegna prioritÃ  al file:
    operational_indicators_recalculated_new.xlsx
    """

    preferred = results_dir / "operational_indicators_recalculated_new.xlsx"

    if preferred.is_file():
        return preferred

    candidates = sorted(
        path
        for path in results_dir.glob("operational_indicators*.xlsx")
        if not path.name.startswith("~$") and ".tmp" not in path.name.casefold()
    )

    if not candidates:
        raise FileNotFoundError(
            "No operational-indicator workbook found in: " f"{results_dir}"
        )

    if len(candidates) > 1:
        names = ", ".join(path.name for path in candidates)

        raise RuntimeError(
            "Multiple operational-indicator workbooks found "
            f"in {results_dir}: {names}. "
            "Keep only the intended workbook or rename it to "
            "'operational_indicators_recalculated_new.xlsx'."
        )

    return candidates[0]


# ============================================================
# NORMALIZZAZIONE DEI NOMI DELLE COLONNE
# ============================================================


def normalise_column_name(value: object) -> str:
    """
    Normalizza maiuscole, minuscole e spazi nei nomi delle
    colonne del foglio Summary.
    """

    return re.sub(
        r"\s+",
        "_",
        str(value).strip(),
    ).casefold()


# ============================================================
# LETTURA DEL FOGLIO SUMMARY
# ============================================================


def read_summary(
    results_dir: Path,
    scenario: str,
) -> dict[str, object]:
    """
    Legge la prima riga del foglio Summary relativo allo
    scenario nominale.
    """

    workbook = find_indicator_workbook(results_dir)

    summary = pd.read_excel(
        workbook,
        sheet_name="Summary",
        engine="openpyxl",
    )

    if summary.empty:
        raise ValueError(f"The Summary sheet is empty in: {workbook}")

    if len(summary) > 1:
        print(
            f"WARNING: {workbook} contains "
            f"{len(summary)} Summary rows; "
            "only the first row will be used."
        )

    row = summary.iloc[0]

    column_lookup = {
        normalise_column_name(column): column for column in summary.columns
    }

    record: dict[str, object] = {
        "Scenario": scenario,
        "Source workbook": str(workbook),
    }

    for indicator in SOURCE_INDICATORS:
        normalised_indicator = normalise_column_name(indicator)

        source_column = column_lookup.get(normalised_indicator)

        if source_column is None:
            record[indicator] = math.nan

            print(
                f"WARNING: column '{indicator}' not found "
                f"in {workbook.name} for scenario "
                f"{scenario}."
            )

        else:
            record[indicator] = pd.to_numeric(
                row[source_column],
                errors="coerce",
            )

    return record


# ============================================================
# FORMATTAZIONE DEI VALORI
# ============================================================


def format_value(value: float) -> str:
    """
    Formatta il valore riportato accanto a ciascun punto.
    """

    magnitude = abs(value)

    if magnitude >= 1e9:
        return f"{value / 1e9:.3g}B"

    if magnitude >= 1e6:
        return f"{value / 1e6:.3g}M"

    if magnitude >= 1e3:
        return f"{value / 1e3:.3g}k"

    if magnitude >= 100:
        return f"{value:.1f}"

    if magnitude >= 1:
        return f"{value:.2f}"

    return f"{value:.3g}"


# ============================================================
# CREAZIONE DI UN NOME FILE SICURO
# ============================================================


def safe_filename(indicator: str) -> str:
    """
    Rimuove eventuali caratteri non validi dal nome del file.
    """

    return re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        indicator,
    ).strip("_")


# ============================================================
# CREAZIONE DEL SINGOLO DOT PLOT
# ============================================================


def create_dot_plot(
    data: pd.DataFrame,
    indicator: str,
    title: str,
    x_label: str,
    scale: float,
    output_dir: Path,
    dpi: int,
) -> Path | None:
    """
    Crea un dot plot separato per l'indicatore richiesto.
    """

    available = data[["Scenario", indicator]].dropna().copy()

    if available.empty:
        print(
            f"WARNING: {indicator} is missing in all "
            "nominal scenarios; plot skipped."
        )
        return None

    available["Display value"] = available[indicator] * scale

    scenarios = available["Scenario"].tolist()

    values = available["Display value"].astype(float).tolist()

    y_positions = list(range(len(available)))

    colors = [CASE_COLORS.get(scenario, "#4472C4") for scenario in scenarios]

    fig_height = max(
        3.8,
        0.62 * len(available) + 1.6,
    )

    fig, ax = plt.subplots(figsize=(9.2, fig_height))

    ax.scatter(
        values,
        y_positions,
        s=95,
        c=colors,
        edgecolors="black",
        linewidths=0.45,
        zorder=3,
    )

    ax.set_yticks(
        y_positions,
        labels=scenarios,
    )

    ax.invert_yaxis()

    ax.set_title(
        title,
        pad=13,
    )

    ax.set_xlabel(x_label)
    ax.set_ylabel("Nominal scenario")

    ax.grid(
        axis="x",
        alpha=0.3,
    )

    ax.set_axisbelow(True)

    minimum = min(values)
    maximum = max(values)
    span = maximum - minimum

    if span > 0:
        padding = span * 0.12
    else:
        padding = max(
            abs(maximum) * 0.12,
            1.0,
        )

    left = minimum - padding
    right = maximum + padding

    if minimum >= 0:
        left = min(
            0.0,
            minimum - padding,
        )

    ax.set_xlim(left, right)

    label_offset = (right - left) * 0.015

    for y_position, value in zip(
        y_positions,
        values,
    ):
        ax.text(
            value + label_offset,
            y_position,
            format_value(value),
            va="center",
            ha="left",
            fontsize=9,
        )

    fig.tight_layout()

    output = output_dir / f"dotplot_{safe_filename(indicator)}.png"

    fig.savefig(
        output,
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output


# ============================================================
# CALCOLO DEGLI INDICATORI DERIVATI
# ============================================================


def calculate_derived_indicators(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calcola:

    1. Quota complessiva della produzione da gas naturale:
       production_share_NGT + production_share_NGT_CCS.

    2. Fattore medio di emissione dell'offerta elettrica:
       total_co2_emissions
       / total_generation_including_import.

    3. Costo operativo medio dell'offerta elettrica:
       total_operational_cost
       / total_generation_including_import.
    """

    data = data.copy()

    # --------------------------------------------------------
    # Produzione complessiva da gas naturale
    # --------------------------------------------------------

    gas_columns = [
        "production_share_NGT",
        "production_share_NGT_CCS",
    ]

    for column in gas_columns:
        if column not in data.columns:
            data[column] = math.nan

    data["natural_gas_generation_traditional_ccs"] = data[gas_columns].sum(
        axis=1,
        min_count=1,
    )

    # --------------------------------------------------------
    # Controllo delle colonne necessarie ai nuovi indicatori
    # --------------------------------------------------------

    required_columns = [
        "total_co2_emissions",
        "total_operational_cost",
        "total_operational_cost_including_carbon",
        "total_generation_including_import",
    ]

    for column in required_columns:
        if column not in data.columns:
            data[column] = math.nan

    # Il denominatore deve essere strettamente positivo.
    # I valori nulli, negativi o mancanti sono sostituiti
    # con NaN per evitare rapporti infiniti o non validi.
    valid_electricity_supply = data["total_generation_including_import"].where(
        data["total_generation_including_import"] > 0
    )

    # --------------------------------------------------------
    # Fattore medio di emissione dell'offerta elettrica
    # --------------------------------------------------------

    data["average_emission_factor_electricity_supply"] = (
        data["total_co2_emissions"] / valid_electricity_supply
    )

    # --------------------------------------------------------
    # Costo operativo medio dell'offerta elettrica
    # --------------------------------------------------------

    data["average_operational_cost_electricity_supply"] = (
        data["total_operational_cost"] / valid_electricity_supply
    )

    # Costo operativo medio comprensivo del carbonio
    data["average_operational_cost_including_carbon_electricity_supply"] = (
        data["total_operational_cost_including_carbon"]
        / valid_electricity_supply
    )

    return data


# ============================================================
# FUNZIONE PRINCIPALE
# ============================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description=("Create separate dot plots for nominal " "operational indicators.")
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help=("Model_Thesis directory. " "Default: directory containing this script."),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory. Default: " "nominal_indicator_dotplots inside --root."
        ),
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
    )

    args = parser.parse_args()

    root = args.root.expanduser().resolve()

    if not root.is_dir():
        raise NotADirectoryError(f"Model_Thesis directory not found: {root}")

    records = []
    missing_folders = []

    # --------------------------------------------------------
    # Lettura degli scenari nominali
    # --------------------------------------------------------

    for folder, scenario in CASE_LABELS.items():
        results_dir = root / folder

        if not results_dir.is_dir():
            missing_folders.append(folder)
            continue

        records.append(
            read_summary(
                results_dir=results_dir,
                scenario=scenario,
            )
        )

    if not records:
        raise RuntimeError(
            "No nominal result folders were found. " f"Root directory: {root}"
        )

    data = pd.DataFrame(records)

    # --------------------------------------------------------
    # Ordinamento degli scenari
    # --------------------------------------------------------

    scenario_order = list(CASE_LABELS.values())

    data["Scenario"] = pd.Categorical(
        data["Scenario"],
        categories=scenario_order,
        ordered=True,
    )

    data = data.sort_values("Scenario").reset_index(drop=True)

    data["Scenario"] = data["Scenario"].astype(str)

    # --------------------------------------------------------
    # Calcolo degli indicatori derivati
    # --------------------------------------------------------

    data = calculate_derived_indicators(data)

    # --------------------------------------------------------
    # Definizione della cartella di output
    # --------------------------------------------------------

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else root / "nominal_indicator_dotplots"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Esportazione di tutti i valori nel CSV
    # --------------------------------------------------------

    csv_output = output_dir / "nominal_indicator_values.csv"

    data.to_csv(
        csv_output,
        index=False,
    )

    print(f"Indicator data saved to: {csv_output}")

    # --------------------------------------------------------
    # Creazione dei grafici
    # --------------------------------------------------------

    created = []

    for indicator, configuration in INDICATORS.items():
        title, x_label, scale = configuration

        output = create_dot_plot(
            data=data,
            indicator=indicator,
            title=title,
            x_label=x_label,
            scale=scale,
            output_dir=output_dir,
            dpi=args.dpi,
        )

        if output is not None:
            created.append(output)

            print(f"Dot plot saved to: {output}")

    # --------------------------------------------------------
    # Segnalazione dei valori mancanti
    # --------------------------------------------------------

    missing_by_indicator = {
        indicator: data.loc[
            data[indicator].isna(),
            "Scenario",
        ].tolist()
        for indicator in INDICATORS
        if (indicator in data.columns and data[indicator].isna().any())
    }

    if missing_by_indicator:
        print("Missing indicator values:")

        for indicator, scenarios in missing_by_indicator.items():
            print(f"  - {indicator}: " f"{', '.join(scenarios)}")

    # --------------------------------------------------------
    # Segnalazione delle cartelle mancanti
    # --------------------------------------------------------

    if missing_folders:
        print("Skipped missing result folders: " + ", ".join(missing_folders))

    print(f"Completed: {len(created)} " "separate dot plots created.")


# ============================================================
# AVVIO DELLO SCRIPT
# ============================================================

if __name__ == "__main__":
    main()
