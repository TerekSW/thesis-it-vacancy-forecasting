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


def calculate_rss(y, x):
    """Berechnet Residuenquadratsumme einer Regression"""

    # lineare Regression schätzen
    model = sm.OLS(y, x).fit()

    # Summe quadrierter Residuen zurückgeben
    return model.ssr


def chow_test(data, regression_data, break_date):
    """Führt Chow-Test durch. Vorgegebenen Zeitpunkt auf Strukturbruch prüfen"""

    y = data["vacancies"]

    # Position vorgegebenen Strukturbruch bestimmen
    break_position = data.index.get_loc(break_date)

    # Regression für gesamte Zeitreihe
    rss_total = calculate_rss(y, regression_data)

    # Zeitreihe am vorgegebenen Zeitpunkt teilen
    # Stellenwerte/Variablen vor Bruch
    y_before = y.iloc[:break_position]
    x_before = regression_data.iloc[:break_position]

    # Stellenwerte/Variablen ab Bruch
    y_after = y.iloc[break_position:]
    x_after = regression_data.iloc[break_position:]

    # Regression beider Zeiträume getrennt schätzen
    rss_before = calculate_rss(y_before, x_before)
    rss_after = calculate_rss(y_after, x_after)

    # Anzahl Regressionsparameter
    parameter_count = regression_data.shape[1]

    # Anzahl Beobachtungen vor/nach Bruch
    n_before = len(y_before)
    n_after = len(y_after)

    # Zähler Chow-F-Statistik
    numerator = (rss_total - (rss_before + rss_after)) / parameter_count

    # Nenner Chow-F-Statistik
    denominator = (rss_before + rss_after) / (n_before + n_after - 2 * parameter_count)

    # Chow-F-Statisik
    f_statistic = numerator / denominator

    # Freiheitsgrade
    dfn = parameter_count
    dfd = n_before + n_after - 2 * parameter_count

    # p-Wert der f-Verteilung
    p_value = f.sf(f_statistic, dfn, dfd)

    result = {"break_date": break_date, "f_statistic": f_statistic, "p_value": p_value}

    return result
