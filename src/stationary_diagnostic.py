"""Stationaritätsdiagnostik der offenen gemeldeten Arbeitsstellen der Berufshauptgruppe 43

Vorgehen:
1. Daten laden
2. ADF-Test
3. KPSS-Test
4. Erste Differenzierung
5. saisonale Differenzierung
6. Kombination erste und saisonale Differenzierung untersuchen
7. ACF und PACF darstellen

Darstellungen:
-Grafiken nach output/figures
-Tabellen nach output/tables
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller, kpss

# einheitliche Größe für Darstellungen
FIGSIZE = (10, 5)
DPI = 300

# Dateipfade
DATA_PATH = Path("data/processed/it_vacancies_monthly.csv")
FIGURE_PATH = Path("output/figures")
TABLE_PATH = Path("output/tables")

# Anzahl betrachteter Verzögerungen bei ACF und PACF
LAG = 36

# Signifikanzniveau Stationaritätstests
SIGNIFICANCE_LEVEL = 0.05

# Saisonlänge
SEASONAL_PERIOD = 12


def load_data(filepath):
    """Lädt aufbereitete monatliche Zeitreihe"""

    # Einlesen der Zeitreihe, date/Spalte automatisch als Datumswert
    data = pd.read_csv(filepath, parse_dates=["date"])

    # Datumsvariable = Index der Zeitreihe
    data = data.set_index("date").asfreq("MS")

    return data


def adf_test(series):
    """Führt Augmented-Dickey-Fuller-Test durch"""

    # ADF-Test durchführen
    # AIC = Anzahl Verzögerungen automatisch auswählen
    test_result = adfuller(series, regression="c", autolag="AIC")

    # Ergebnisse ADF-Test
    result = {
        "statistic": test_result[0],
        "p_value": test_result[1],
        "lags": test_result[2],
    }

    return result


def kpss_test(series):
    """Führt KPSS-Test durch"""

    # KPSS-Test durchführen
    # auto = Anzahl Verzögerungen automatisch bestimmt
    test_result = kpss(series, regression="c", nlags="auto")

    # Ergebnisse KPSS-Test
    result = {
        "statistic": test_result[0],
        "p_value": test_result[1],
        "lags": test_result[2],
    }
    
    return result



