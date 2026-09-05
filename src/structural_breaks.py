"""
Analyse struktureller Brüche der offenen gemeldeten Arbeitsstellen der Berufshauptgruppe 43

Vorgehen:
1. Daten laden
2. Regressionsvariablen
3. Chow-Test für vorgegebenen Bruchzeitpunkt
4. Bai-Perron-Analyse für unbekannte Bruchzeitpunkte
5. Ergebnisse speichern/darstellen

Darstellungen:
-Grafiken nach output/figures
-Tabellen nach output/tables
"""

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import f

# einheitliche Größe für Darstellungen
FIGSIZE = (10, 5)
DPI = 300

# Dateipfade
DATA_PATH = Path("data/processed/it_vacancies_monthly.csv")
FIGURE_PATH = Path("output/figures")
TABLE_PATH = Path("output/tables")

# vorgegebener Strukturbruch für Chow-Test
# April 2020 als erster vollständiger Monat (nach Beginn COVID-19-Maßnahmen)
CHOW_BREAK_DATE = pd.Timestamp("2020-04-01")

# Mindestabschnitt 24 Monate (2 Jahreszyklen)
MIN_SEGMENT_LENGTH = 24

# Maximum unbekannter Strukturbrüche
MAX_BREAKS = 3


def load_data(filepath):
    """Lädt aufbereitete monatliche Zeitreihe"""

    # Einlesen der Zeitreihe, date/Spalte automatisch als Datumswert
    data = pd.read_csv(filepath, parse_dates=["date"])

    # Datumsvariable = Index der Zeitreihe
    data = data.set_index("date").asfreq("MS")

    return data


def create_regression_matrix(data):
    """Erstellt Regressionsvariablen für Strukturbruchtests"""

    # fortlaufender Zeittrend
    regression_data = pd.DataFrame({"time": np.arange(len(data))}, index=data.index)

    # Monatsdummies mit Januar als Referenzmonat
    month_dummies = pd.get_dummies(
        data.index.month, prefix="month", drop_first=True, dtype=float
    )

    # gleichen Datumsindex benutzen
    month_dummies.index = data.index

    # Regressionsdaten und Monatsdummies spaltenweise verbinden
    regression_data = pd.concat([regression_data, month_dummies], axis=1)

    # Konstante für Grundniveau der Regression
    regression_data = sm.add_constant(regression_data)

    return regression_data

 