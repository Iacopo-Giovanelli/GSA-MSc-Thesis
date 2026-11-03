from PIL import Image, ImageOps, ImageDraw
from pathlib import Path

# ============================================================
# CONFIGURAZIONE
# ============================================================

from pathlib import Path

# Cartella in cui si trova combine_plots.py:
# Path to the directory containing the plots
cartella_script = Path(__file__).resolve().parent

# Cartella contenente i grafici
cartella_input = cartella_script / "nominal" / "nominal_indicator_dotplots"

# Output salvato nella cartella plots
file_output = cartella_script / "grafici_combinati.png"

# Struttura finale:
# ogni lista interna rappresenta una riga.
#
# Usa None se vuoi lasciare uno spazio vuoto.
layout = [
    [
        "dotplot_total_operational_cost.png",
        "dotplot_total_operational_cost_including_carbon.png",
    ],
    [
        "dotplot_total_co2_emissions.png",
        "dotplot_average_emission_factor_electricity_supply.png",
    ],
    [
        "dotplot_average_operational_cost_electricity_supply.png",
        "dotplot_average_operational_cost_including_carbon_electricity_supply.png",
    ],
    [
        "dotplot_natural_gas_generation_traditional_ccs.png",
        "dotplot_import_dependence.png",
    ],
    ["dotplot_storage_use_BESS.png", "dotplot_transmission_use_aggregate.png"],
    ["dotplot_curtailment_PV_utility.png", "dotplot_curtailment_PV_utility.png"],
]

# Dimensione assegnata a ogni pannello
larghezza_pannello = 1600
altezza_pannello = 800

# Spazi
margine_esterno = 50
spazio_orizzontale = 40
spazio_verticale = 40

# Aspetto generale
colore_sfondo = "white"

# Se True, aggiunge le lettere (a), (b), (c)...
aggiungi_lettere = True

# Posizione indicativa della lettera rispetto al pannello
offset_lettera_x = 25
offset_lettera_y = 20


# ============================================================
# FUNZIONE PER ADATTARE L'IMMAGINE AL PANNELLO
# ============================================================


def adatta_immagine(immagine, larghezza, altezza):
    """
    Ridimensiona l'immagine mantenendo le proporzioni.
    Non taglia il grafico e lo centra nel pannello.
    """

    immagine = immagine.convert("RGB")

    immagine.thumbnail((larghezza, altezza), Image.Resampling.LANCZOS)

    pannello = Image.new("RGB", (larghezza, altezza), colore_sfondo)

    x = (larghezza - immagine.width) // 2
    y = (altezza - immagine.height) // 2

    pannello.paste(immagine, (x, y))

    return pannello


# ============================================================
# CALCOLO DELLA DIMENSIONE FINALE
# ============================================================

numero_righe = len(layout)
numero_colonne = max(len(riga) for riga in layout)

larghezza_totale = (
    2 * margine_esterno
    + numero_colonne * larghezza_pannello
    + (numero_colonne - 1) * spazio_orizzontale
)

altezza_totale = (
    2 * margine_esterno
    + numero_righe * altezza_pannello
    + (numero_righe - 1) * spazio_verticale
)


# ============================================================
# CREAZIONE DELL'IMMAGINE FINALE
# ============================================================

immagine_finale = Image.new("RGB", (larghezza_totale, altezza_totale), colore_sfondo)

disegno = ImageDraw.Draw(immagine_finale)

indice_grafico = 0

for riga_idx, riga in enumerate(layout):

    for colonna_idx, nome_file in enumerate(riga):

        if nome_file is None:
            continue

        percorso = cartella_input / nome_file

        if not percorso.exists():
            print(f"ATTENZIONE: file non trovato: {percorso}")
            continue

        with Image.open(percorso) as immagine:

            pannello = adatta_immagine(immagine, larghezza_pannello, altezza_pannello)

        x = margine_esterno + colonna_idx * (larghezza_pannello + spazio_orizzontale)

        y = margine_esterno + riga_idx * (altezza_pannello + spazio_verticale)

        immagine_finale.paste(pannello, (x, y))

        # Aggiunge (a), (b), (c), ...
        if aggiungi_lettere:
            lettera = chr(ord("a") + indice_grafico)

            disegno.text(
                (x + offset_lettera_x, y + offset_lettera_y),
                f"({lettera})",
                fill="black",
                stroke_width=1,
                stroke_fill="white",
            )

        indice_grafico += 1


# ============================================================
# SALVATAGGIO
# ============================================================

immagine_finale.save(file_output, dpi=(300, 300), quality=100)

print(f"Immagine salvata in: {file_output.resolve()}")
print(f"Dimensione finale: " f"{larghezza_totale} Ã— {altezza_totale} pixel")

