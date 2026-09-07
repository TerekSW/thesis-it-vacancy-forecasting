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

# Mindestabschnitt 24 Monate (2 Jahreszyklen), da jeder Kalendermonat mind. 2x
# und verhindert sehr kurze Ausschläge als Strukturbrüche zu interpretieren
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
    # Januar 2016 = 0, Februar 2016 = 1, ..., Dezember 2025 = 119
    regression_data = pd.DataFrame({"time": np.arange(len(data))}, index=data.index)

    # Monatsdummies mit Januar als Referenzmonat (month_1, month_2, usw.)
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

    # lineare Regression schätzen (kleinste Quadrate)
    model = sm.OLS(y, x).fit()

    # Summe quadrierten Abweichung zwischen beobachteten und durch Regression geschätzten Werten
    return model.ssr


def chow_test(data, regression_data, break_date):
    """Führt Chow-Test durch. Vorgegebenen Zeitpunkt auf Strukturbruch prüfen"""

    # Stellebestand als abhängige Variable
    y = data["vacancies"]

    # Position vorgegebenen Strukturbruch bestimmen
    break_position = data.index.get_loc(break_date)

    # Regression für gesamte Zeitreihe schätzen
    total_rss = calculate_rss(y, regression_data)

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

    # Anzahl Regressionsparameter (Konstante + Zeittrend + Monatsdummies)
    parameter_count = regression_data.shape[1]

    # Anzahl Beobachtungen vor/nach Bruchzeitpunkt
    n_before = len(y_before)
    n_after = len(y_after)

    # Zähler Chow-F-Statistik
    numerator = (total_rss - (rss_before + rss_after)) / parameter_count

    # Nenner Chow-F-Statistik
    denominator = (rss_before + rss_after) / (n_before + n_after - 2 * parameter_count)

    # Chow-F-Statisik
    # Vergleich gemeinsame Regression mit beiden getrennten Regressionen
    f_statistic = numerator / denominator

    # Freiheitsgrade
    dfn = parameter_count
    dfd = n_before + n_after - 2 * parameter_count

    # p-Wert der f-Verteilung
    p_value = f.sf(f_statistic, dfn, dfd)

    result = {"break_date": break_date, "f_statistic": f_statistic, "p_value": p_value}

    return result


def bai_perron_analysis(data, regression_data):
    """Schätzt mehrere unbekannte Strukturbrüche nach Bai-Perron-Prinzip
    und wählt Bruchanzahl nach BIC aus"""

    # Stellenbestand als abhängige Variable
    y = data["vacancies"]

    # Anzahl Beobachtungen
    n = len(data) 

    # Anzahl Regressionsparameter (Konstante + Zeittrend + Monatsdummies)
    parameter_count = regression_data.shape[1]

    # Ergebnisse für (0-3) Strukturbrüche
    results = []

    # unterschiedliche Anzahl von Strukturbrüchen (0-3) untersuchen
    for break_count in range(MAX_BREAKS + 1):
        # Zu Beginn keine optimale Aufteilung, daher Vergleichswert unendlich
        best_rss = np.inf
        # Positionen für beste Brüche
        best_breaks = ()

        # Mögliche Bruchzeitpunkte erzeugen
        # mind. 24 Monate und mind. 24 Monate am Ende übrig
        possible_breaks = combinations(
            range(MIN_SEGMENT_LENGTH, n - MIN_SEGMENT_LENGTH + 1), break_count
        )

        # Jede mögliche Kombination von Bruchzeitpunkten prüfen
        for break_positions in possible_breaks:
            # Start + mögliche Brüche + Ende zusammenfassen
            boundaries = (0, *break_positions, n)

            # Länge einzelnen Zeitabschnitte berechnen
            segment_lengths = np.diff(boundaries)

            # Mindestlänge Abschnitt überpüfen, wenn zu kurz Kombination nicht untersuchen
            if np.any(segment_lengths < MIN_SEGMENT_LENGTH):
                continue

            # Gesamte Residuenquadratsumme aller Abschnitte
            total_rss = 0

            # Aus 2 aufeinanderfolgenden Grenzen einen Abschnitt bilden
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                # Regression für jeweiligen Abschnitt berechnen
                segment_rss = calculate_rss(
                    y.iloc[start:end], regression_data.iloc[start:end]
                )
                # RSS des Abschnitts zu gesamten RSS addieren
                total_rss += segment_rss

            # Prüfen, ob Aufteilung besser (kleinere RSS) als bisher untersuchte Kombinationen
            if total_rss < best_rss:
                best_rss = total_rss
                best_breaks = break_positions

        # Anzahl aller geschätzten Parameter des segmentierten Modells
        total_parameters = ((break_count + 1) * parameter_count) + break_count

        # Bayesian Information Criterion
        bic = n * np.log(best_rss / n) + total_parameters * np.log(n)

        # Positionen der ermittelten Brüche
        break_dates = [data.index[position] for position in best_breaks]

        # Ergebnis aktueller Anzahl Brüchen speichern
        results.append(
            {
                "break_count": break_count,
                "break_dates": break_dates,
                "rss": best_rss,
                "bic": bic,
            }
        )
    # bestes Modell = niedrigste BIC auswählen
    best_result = min(results, key=lambda result: result["bic"])

    return results, best_result
