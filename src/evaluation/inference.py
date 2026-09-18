"""Statistische Vergleich der Prognosegenauigkeit der Prognosemodelle

Vorgehen:
1. Rolling-Origin-Ergebnisse laden
2. Prognosefehler anhand gleicher Prognoseziele ausrichten
3. Modifizierten Diebold-Mariano-Test mit Harvey-Korrektur durchführen
4. p-Wert je Prognosehorizont mit Holm-Verfahren korrigieren
5. Ergebnisse speichern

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
    # Prognoseziel als Datumswert
    results = pd.read_csv(filepath, parse_dates=["Prognoseziel"])

    # benötigte Spalten prüfen
    required_columns = {"Prognoseziel", "Prognosefehler"}

    # Prüfen ob alle benötigten Spalten vohanden
    missing_columns = required_columns - set(results.columns)

    if missing_columns:
        raise ValueError(f"Fehlende Spalten in {filepath}: {sorted(missing_columns)}")

    # nur benötigte Spalten zurückgeben
    return results["Prognoseziel", "Prognosefehler"]


def align_forcecast_errors(reference_results, model_results):
    """Ordnet Prognosefehler beider Modelle nach demselben Prognoseziel zu"""

    # Ergebnisse von Referenz- und Vergleichsmodell über jeweiliges Prognoseziel zusammenführen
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
