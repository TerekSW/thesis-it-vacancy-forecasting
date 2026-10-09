"""Statistischer Vergleich der Prognosegenauigkeit der Prognosemodelle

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
TABLE_PATH = Path("output/tables")
INFERENCE_PATH = TABLE_PATH / "inference"
ROBUSTNESS_PATH = TABLE_PATH / "robustness"


# Prognosehorizonte
HORIZONS = [1, 3, 12]

# Referenzmodell für Diebold-Mariano-Test
REFERENCE_MODEL = "seasonal_naive"

# Modelle für Vergleich mit saisonalen Naive-Modell
COMPARISON_MODELS = ["sarima", "prophet", "xgboost"]

# Ergebnistabelle
MODEL_NAMES = {
    "seasonal_naive": "Saisonales Naiv-Modell",
    "naive": "Einfaches Naiv-Modell",
    "sarima": "SARIMA",
    "prophet": "Prophet",
    "xgboost": "XGBoost",
}

# Signifikanzniveau
SIGNIFICANCE_LEVEL = 0.05


def load_forecast_errors(results_path, model, horizon):
    """Lädt Prognosefehler eines Modells für einen Prognosehorizont"""

    # Pfad zu Rolling-Origin-Ergebnissen
    filepath = results_path / model / f"rolling_origin_h{horizon}.csv"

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
    return results[["Prognoseziel", "Prognosefehler"]]


def align_forecast_errors(reference_results, model_results):
    """Stellt sicher, dass Prognosefehler derselben Zielmonate verglichen werden"""

    # Ergebnisse von Referenz- und Vergleichsmodell über gemeinsames Prognoseziel zusammenführen
    aligned_results = reference_results.merge(
        model_results, on="Prognoseziel", how="inner", suffixes=("_reference", "_model")
    )

    # Prognoseziele chronologisch sortieren
    aligned_results = aligned_results.sort_values("Prognoseziel").reset_index(drop=True)

    # Prüfen, ob beide Modelle dieselben Prognosen haben
    if len(aligned_results) != len(reference_results) or len(aligned_results) != len(
        model_results
    ):
        raise ValueError("Die Modelle besitzen nicht dieselben Prognoseziele")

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


def run_dm_tests(results_path, reference_model=REFERENCE_MODEL):
    """Führt Diebold-Mariano-Tests für alle Prognosehorizonte durch"""

    results = []

    # Prognosehorizonte getrennt untersuchen
    for horizon in HORIZONS:

        # Prognosefehler des gewählten Referenzmodells laden
        reference_results = load_forecast_errors(results_path, reference_model, horizon)
        horizon_results = []

        # SARIMA, Prophet und XGBoost mit dem gewählten Referenzmodell vergleichen
        for model in COMPARISON_MODELS:

            # Prognosefehler des Vergleichsmodells laden
            model_results = load_forecast_errors(results_path, model, horizon)

            # Nur Prognosefehler gleicher Zielmonate vergleichen
            aligned_results = align_forecast_errors(reference_results, model_results)

            # Diebold-Mariano-Test durchführen
            dm_result = diebold_mariano_test(
                reference_errors=aligned_results["Prognosefehler_reference"],
                model_errors=aligned_results["Prognosefehler_model"],
                horizon=horizon,
            )

            # Ergebnis des Modellvergleichs speichern
            horizon_results.append(
                {
                    "Prognosehorizont": horizon,
                    "Referenzmodell": MODEL_NAMES[reference_model],
                    "Vergleichsmodell": MODEL_NAMES[model],
                    "Anzahl Prognosen": dm_result["n"],
                    "Mittlere Verlustdifferenz": dm_result["mean_loss_differential"],
                    "DM-Statistik": dm_result["dm_statistic"],
                    "p-Wert": dm_result["p_value"],
                }
            )

        # # p-Werte der drei Vergleiche innerhalb  Horizonts mit Holm-Verfahren korrigieren
        p_values = [result["p-Wert"] for result in horizon_results]

        # reject = Nullhypothese nach Korrektur verworfen/behalten
        # adjusted_p_value = Holm-korrigierten p-Werte
        # 2 weitere Rückgabewerte von multipletests nicht benötigt
        reject, adjusted_p_values, _, _ = multipletests(
            p_values, alpha=SIGNIFICANCE_LEVEL, method="holm"
        )

        # Korrigierte p-Werte und Signifikanz ergänzen
        for result, adjusted_p_value, significant in zip(
            horizon_results, adjusted_p_values, reject
        ):
            result["Holm-korrigierter p-Wert"] = adjusted_p_value
            result["Signifikant (Holm)"] = "Ja" if significant else "Nein"

        results.extend(horizon_results)

    return pd.DataFrame(results)


def save_dm_results(results, output_path, filename):
    """Speichert Ergebnisse des Diebold-Mariano-Tests als Tabelle."""

    # Ausgabeordner anlegen, falls noch nicht vorhanden
    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Testergebnisse als CSV-Datei speichern
    results.to_csv(
        output_path / filename,
        index=False,
        float_format="%.6f",
    )


def run_naive_dm_tests():
    """Vergleicht die Prognosemodelle mit dem einfachen Naiv-Modell."""

    # Hauptanalyse mit einfachem Naiv-Modell als Referenz
    main_results = run_dm_tests(
        results_path=TABLE_PATH,
        reference_model="naive",
    )

    save_dm_results(
        main_results,
        INFERENCE_PATH,
        "diebold_mariano_holm_naive.csv",
    )

    # Robustheitsanalyse mit einfachem Naiv-Modell als Referenz
    robustness_results = run_dm_tests(
        results_path=ROBUSTNESS_PATH,
        reference_model="naive",
    )

    save_dm_results(
        robustness_results,
        INFERENCE_PATH,
        "diebold_mariano_holm_naive_robustness.csv",
    )


def main():

    main_results = run_dm_tests(results_path=TABLE_PATH)

    # Testergebnisse speichern
    save_dm_results(
        main_results,
        INFERENCE_PATH,
        "diebold_mariano_holm.csv",
    )

    # Diebold-Mariano-Tests der Robustheitsanalyse
    robustness_results = run_dm_tests(results_path=ROBUSTNESS_PATH)

    save_dm_results(
        robustness_results,
        INFERENCE_PATH,
        "diebold_mariano_holm_robustness.csv",
    )


if __name__ == "__main__":
    run_naive_dm_tests()
