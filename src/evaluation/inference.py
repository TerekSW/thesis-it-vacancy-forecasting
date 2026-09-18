"""Statistische Vergleich der Prognosegenauigkeit der Prognosemodelle

Vorgehen:
1. Rolling-Origin-Ergebnisse der Prognosemodelle laden
2. Prognosefehler anhand gleicher Prognoseziele ausrichten
3. Verlustdifferenzen auf Basis quadrierter Prognosefehler berechnen
4. Langfristige Varianz mit Bartlett-gewichteten Autokovarianzen schätzen
5. Modifizierten Diebold-Mariano-Test mit Harvey-Korrektur durchführen
6. p-Werte je Prognosehorizont mit dem Holm-Verfahren korrigieren
7. Testergebnisse als Tabelle speichern

Vergleiche:
- SARIMA gegen saisonales Naive-Modell
- Prophet gegen saisonales Naive-Modell
- XGBoost gegen saisonales Naive-Modell

Darstellungen:
-Tabellen nach output/tables/inference
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

# Dateipfade
DATA_PATH = Path("data/processed/it_vacancies_monthly.csv")
TABLE_PATH = Path("output/tables")
INFERENCE_PATH = Path("output/tables/inference")

# Prognosehorizonte
HORIZONS = [1, 3, 12]

# Referenzmodell für Diebold-Mariano-Test
REFERENCE_MODEL = "seasonal_naive"

# Modelle für Vergleich mit saisonalen Naive-Modell
COMPARISON_MODEL = ["sarima", "prophet", "xgboost"]

# Ergebnistabelle
MODEL_NAMES = {
    "seasonal_naive": "Saisonales Naive-Modell",
    "sarima": "SARIMA",
    "prophet": "Prophet",
    "xgboost": "XGBoost",
}

# Signifikanzniveau
SIGNIFICANCE_LEVEL = 0.05


def load_forcecast(model, horizon):
    """Lädt Prognosefehler eines Modells für einen Prognosehorizont"""

    # Pfad zu Rolling-Origin-Ergebnissen
    filepath = TABLE_PATH / model / f"rolling_origin{horizon}.csv"

    # Prüfen, ob Ergebnisdatei vorhanden
    if not filepath.exists():
        raise FileNotFoundError(f"Ergebnisdatei nicht gefunden: {filepath}")

    # Rolling-Origin-Ergebnisse laden
    results = pd.read_csv(filepath)

    # benötigte Spalten prüfen
    required_columns = {"Prognoseziel", "Prognosefehler"}

    # Prüfen ob alle benötigten Spalten vohanden
    missing_columns = required_columns - set(results.columns)

    if missing_columns:
        raise ValueError(f"Fehlende Spalten in {filepath}: {sorted(missing_columns)}")

    # Prognoseziel nach erfolgreicher Spaltenprüfung
    # in Datumswert umwandeln
    results["Prognoseziel"] = pd.to_datetime(results["Prognoseziel"])

    # nur benötigte Spalten zurückgeben
    return results["Prognoseziel", "Prognosefehler"]


def align_forcecast_errors(reference_results, model_results):
    """Stellt sicher, dass Prognosefehler derselben Zielmonate verglichen werden"""

    # Ergebnisse von Referenz- und Vergleichsmodell über gemeinsames Prognoseziel zusammenführen
    aligned_results = reference_results.merge(
        model_results, on="Prognoseziel", how="inner", suffixes=("_reference", "_model")
    )

    # Prüfen, ob beide Modelle dieselben Prognosen haben
    if len(
        aligned_results != len(reference_results)
        or len(aligned_results) != model_results
    ):
        raise ValueError("Die modelle besitzen nicht dieselben Prognoseziele")

    return aligned_results


def calculate_autocovariance(values, lag):
    """Berechnet die Autokovarianz für einen vorgegebenen Lag"""

    # Verlustdifferenzen um Mittelwert zentrieren
    centered_values = values - np.mean(values)

    # Anzahl Beobachtungen
    n = len(values)

    # Lag = 0 --> Autokovarianz gleich Varianz zentrierter Verlustdifferenzen
    # Jeder zentrierte Wert mit sich selbst multipliziert
    if lag == 0:
        return np.sum(centered_values**2) / n

    # Lag > 0 --> zeitlich verschobene Verlustdifferenzen miteinander vergleichen
    return np.sum(centered_values[lag:] * centered_values[:-lag]) / n


def diebold_mariano_test(reference_errors, model_errors, horizon):
    """Führt einen modifizierten Diebold-Mariano-Test mit Harvey-Korrektur durch"""

    # Prognosefehler Referenzmodells in Array umwandeln
    reference_errors = np.asarray(reference_errors, dtype=float)

    # Prognosefehler Vergleichsmodells in Array umwandeln
    model_errors = np.asarray(model_errors, dtype=float)

    if len(reference_errors) != len(model_errors):
        raise ValueError("Die Anzahl der Prognosefehler stimmt nicht überein")

    # Anzahl der miteinander verglichenen Prognosen
    n = len(reference_errors)

    # Für die Berechnung werden mindestens zwei Beobachtungen benötigt
    if n < 2:
        raise ValueError(
            "Für den Diebold-Mariano-Test werden mindestens zwei Prognosen benötigt"
        )

    # Verlustfunktion
    # quadrierter Prognosefehler Vergleichsmodell - quadrierter Prognosefehler Referenzmodell
    loss_differential = model_errors**2 - reference_errors**2

    # Durchschnittliche Verlustdifferenz
    mean_loss_differential = np.mean(loss_differential)

    # Langfristige Varianz beginnen bei Autokovarianz Lag = 0
    long_run_variance = calculate_autocovariance(loss_differential, lag=0)

    # Bei Mehrschrittprognosen können die Verlustdifferenzen bis zu h - 1 Perioden zeitlich voneinander abhängig sein
    for lag in range(1, horizon):

        # Bartlett-Gewichtung
        # Je weiter zwei Verlustdifferenzen zeitlich auseinanderliegen,
        # desto geringer wird ihre Autokovarianz gewichtet
        weight = 1 - lag / horizon

        # Autokovarianz für den aktuellen zeitlichen Abstand berechnen
        autocovariance = calculate_autocovariance(loss_differential, lag)

        # Gewichtete Autokovarianz zur langfristigen Varianz addieren
        long_run_variance += 2 * weight * autocovariance

    # Durch Bartlett-Gewichtung sollte keine negativeVarianzschätzung auftreten
    # als Absicherung
    if long_run_variance <= 0:
        raise ValueError("Langfristige Varianz der Verlustdifferenz ist nicht positiv")

    # Standardfehler der mittleren Verlustdifferenz
    standard_error = np.sqrt(long_run_variance / n)

    # Diebold-Mariano-Teststatistik
    dm_statistic = mean_loss_differential / standard_error

    # Harvey-Korrektur für kleine Stichproben
    # berücksichtigt  die Anzahl verfügbarer Prognosefehler und Prognosehorizont
    correction_term = (n + 1 - 2 * horizon + (horizon * (horizon - 1)) / n) / n

    # Prüfen, ob Korrekturterm gültig
    if correction_term <= 0:
        raise ValueError("Harvey-Korrekturfaktor ist nicht positiv")

    # Korrekturfaktor berechnen
    correction_factor = np.sqrt(correction_term)

    # Ursprüngliche DM-Statistik mit Harvey-Korrekturfaktor anpassen
    modified_dm_statistic = dm_statistic * correction_factor

    # Zweiseitigen p-Wert anhand der t-Verteilung
    # mit n - 1 Freiheitsgraden berechnen
    p_value = 2 * t.sf(
        np.abs(modified_dm_statistic),
        df=n - 1,
    )

    # relevante Testergebnisse zurückgeben
    return {
        "n": n,
        "mean_loss_differential": mean_loss_differential,
        "dm_statistic": modified_dm_statistic,
        "p_value": p_value,
    }


