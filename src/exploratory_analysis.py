"""
Explorative Analyse der gemeldeten Arbeitsstellen (Berufshauptgruppe 43)

Vorgehen:
1. Daten laden
2. Zeitreihenplots
3. Deskriptive Kennzahlen
4. Jahresmittelwerte
5. Saisonalität
6. STL-Zerlegung

Darstellungen:
-Grafiken nach output/figures
-Tabellen nach output/tables
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from pathlib import Path

# einheiltiche Größe für Darstellungen
FIGSIZE = (10, 5)
DPI = 300

# Dateipfade
DATA_PATH = Path("data/processed/it_vacancies_monthly.csv")
FIGURE_PATH = Path("output/figures")
TABLE_PATH = Path("output/tables")

# Monatsbezeichnungen für Grafiken
MONTH_LABELS = [
    "Jan",
    "Feb",
    "Mär",
    "Apr",
    "Mai",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Okt",
    "Nov",
    "Dez",
]

# additive/multiplikativ (noch bestimmen)
SEASONALITY_MODE = None


def load_data(filepath):
    """Lädt aufbereitete monatliche Zeitreihe"""

    # Einlesen der Zeitreihe, date/Spalte automatisch als Datumswert
    data = pd.read_csv(filepath, parse_dates=["date"])

    # Datumsvariable = Index der Zeitreihe
    data = data.set_index("date").asfreq("MS")

    return data


def plot_time_series(data):
    """Erstellt einen Zeitreihenplot für den gesamten Zeitreihenzeitraum 2016-2025"""

    # Abbildung mit einheitlicher Größe
    (
        fig,
        ax,
    ) = plt.subplots(figsize=FIGSIZE)

    # Darstellung Stellenbestand
    ax.plot(data.index, data["vacancies"])

    # Titel und Achenbeschriftungen
    ax.set_title("Gemeldete IT-Arbeitsstellen 2016-2025")
    ax.set_xlabel("Monat")
    ax.set_ylabel("Gemeldete Arbeitsstellen")

    # Gitternetz und automatische Abstände
    ax.grid(alpha=0.3)
    fig.tight_layout()

    # Abbildung speichern
    fig.savefig(
        FIGURE_PATH / "fig_01_time_series.png",
        dpi=DPI,
        bbox_inches="tight",
    )

    # Abbildung nach speichern schließen
    plt.close(fig)
