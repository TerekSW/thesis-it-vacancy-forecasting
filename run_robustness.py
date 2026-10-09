"""Führt die Prognose-Robustheitsanalyse für Januar 2021 bis Dezember 2025 aus

Vorgehen:
1. Monatliche Zeitreihe laden
2. Robustheitszeitraum Januar 2021 bis Dezember 2025 abgrenzen
3. Zusätzliche XGBoost-Historie für die Lag-Merkmale bereitstellen
4. SARIMA auf dem initialen Trainingsfenster konfigurieren
5. Alle Modelle mit Rolling-Origin-Validierung für h = 1, 3 und 12 evaluieren
6. Fehlermaße berechnen
7. Rolling-Origin-Ergebnisse und Modellkonfigurationen speichern

Ausgaben:
- Tabellen nach output/tables/robustness
- Zwischenstände nach output/checkpoints
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.evaluation.metrics import calculate_metrics
from src.evaluation.rolling_origin import rolling_origin
from src.models.naive_model import forecast_naive
from src.models.prophet_model import (
    DAILY_SEASONALITY,
    GROWTH,
    SEASONALITY_MODE,
    WEEKLY_SEASONALITY,
    YEARLY_SEASONALITY,
    forecast_prophet,
)
from src.models.sarima_model import (
    forecast_sarima,
    ljung_box_test,
    select_sarima_specification,
)
from src.models.seasonal_naive_model import (
    SEASONAL_PERIOD,
    forecast_seasonal_naive,
)
from src.models.xgboost_model import (
    LAGS,
    N_ITER_SEARCH,
    N_SPLITS,
    PARAMETER_DISTRIBUTIONS,
    RANDOM_STATE,
    ROLLING_WINDOW,
    VALIDATION_SIZE,
    forecast_xgboost,
)

# Dateipfade
DATA_PATH = Path("data/processed/it_vacancies_monthly.csv")
TABLE_PATH = Path("output/tables/robustness")
CHECKPOINT_PATH = Path("output/checkpoints")

# Einstellungen der Robustheitsanalyse
ROBUSTNESS_START = "2021-01-01"
ROBUSTNESS_END = "2025-12-01"

XGBOOST_HISTORY_START = "2020-01-01"
XGBOOST_HISTORY_END = "2020-12-01"

HORIZONS = [1, 3, 12]
INITIAL_TRAINING_SIZE = 36

# Erwartete Anzahl der Rolling-Origin-Iterationen
EXPECTED_ITERATIONS = {
    1: 24,
    3: 22,
    12: 13,
}

# Zu evaluierende Prognosemodelle
MODELS = {
    "seasonal_naive": {
        "name": "Saisonales Naiv-Modell",
        "forecast_function": forecast_seasonal_naive,
    }
}


def load_series(filepath):
    """Lädt die aufbereitete monatliche Zeitreihe."""

    data = pd.read_csv(filepath, parse_dates=["date"])

    data = data.set_index("date").asfreq("MS")

    return data["vacancies"]


def prepare_robustness_data(vacancies):
    """Grenzt Robustheitszeitraum und XGBoost-Historie ab"""

    # Robustheitszeitraum alle Modelle
    robustness_vacancies = vacancies.loc[ROBUSTNESS_START:ROBUSTNESS_END]

    # Zusätzliche Historie nur für XGBoost-Lag-Merkmale
    xgboost_history = vacancies.loc[XGBOOST_HISTORY_START:XGBOOST_HISTORY_END]

    # Erwartete Anzahl der Beobachtungen prüfen
    if len(robustness_vacancies) != 60:
        raise ValueError("Der Robustheitszeitraum muss 60 Beobachtungen enthalten")

    if len(xgboost_history) != 12:
        raise ValueError("Die XGBoost-Historie muss 12 Beobachtungen enthalten")

    # Fehlende Werte in Robustheitszeitraum und XGBoost-Historie prüfen
    if robustness_vacancies.isna().any() or xgboost_history.isna().any():
        raise ValueError("Die Daten der Robustheitsanalyse enthalten fehlende Werte")

    return robustness_vacancies, xgboost_history


def create_checkpoint_name(model_key, horizon):
    """Erzeugt Dateinamen für einen Modelllauf"""

    return CHECKPOINT_PATH / f"robustness_{model_key}_h{horizon}.csv"


def save_model_configuration(model_key, model_name, configuration):
    """Speichert die Konfiguration des Prognosemodells"""

    # Unterordner für Modell erstellen
    model_path = TABLE_PATH / model_key
    model_path.mkdir(parents=True, exist_ok=True)

    rows = []

    # Modell, Parameter und Werte hinzufügen
    for parameter, value in configuration.items():
        rows.append({"Modell": model_name, "Parameter": parameter, "Wert": value})

    # Konfiguration speichern
    pd.DataFrame(rows).to_csv(model_path / "configuration.csv", index=False)


def configure_sarima(vacancies):
    """Konfiguriert das SARIMA-Modell für die Robustheitsanalyse"""

    # Initiales Trainingsfenster mit 36 Beobachtungen
    initial_train = vacancies.iloc[:INITIAL_TRAINING_SIZE]

    # Dauer der SARIMA-Spezifikationssuche messen
    search_start = perf_counter()

    # SARIMA-Spezifikation mit niedrigstem AIC
    fitted_model, order, seasonal_order = select_sarima_specification(initial_train)

    specification_search_time = perf_counter() - search_start

    # Residuen des ausgewählten Modells untersuchen
    ljung_box_result = ljung_box_test(fitted_model, order, seasonal_order)

    # SARIMA-Konfiguration speichern
    save_model_configuration(
        model_key="sarima",
        model_name="SARIMA",
        configuration={
            "p": order[0],
            "d": order[1],
            "q": order[2],
            "P": seasonal_order[0],
            "D": seasonal_order[1],
            "Q": seasonal_order[2],
            "Saisonlänge": seasonal_order[3],
            "Konstantenterm": "Ja",
            "Optimierungsverfahren": "Nelder-Mead",
            "Maximale Iterationen": 10000,
            "AIC": fitted_model.aic,
            "Dauer Spezifikationssuche (s)": round(specification_search_time, 3),
            "Ljung-Box-Statistik": ljung_box_result["statistic"],
            "Ljung-Box-p-Wert": ljung_box_result["p_value"],
            "Bewertung": ljung_box_result["evaluation"],
        },
    )

    # Wrapper-Funktion
    # rolling_origin muss nur train und horizon übergeben
    def sarima_forecast_function(train, horizon):
        return forecast_sarima(
            train=train, horizon=horizon, order=order, seasonal_order=seasonal_order
        )

    return sarima_forecast_function


def create_xgboost_forecast_function(xgboost_history):
    """Ergänzt für XGBoost Historie zur Bildung der Lag-Merkmale"""

    def xgboost_forecast_function(train, horizon):

        # Zwölf Monate vor dem Robustheitszeitraum voranstellen
        extended_train = pd.concat([xgboost_history, train]).asfreq("MS")

        return forecast_xgboost(train=extended_train, horizon=horizon)

    return xgboost_forecast_function


def evaluate_model(vacancies, model_key, model_name, forecast_function):
    """Evaluiert ein Prognosemodell über alle Prognosehorizonte"""

    model_path = TABLE_PATH / model_key
    model_path.mkdir(parents=True, exist_ok=True)

    metrics = []

    # Modell für jeden Prognosehorizont evaluieren
    for horizon in HORIZONS:

        results = rolling_origin(
            vacancies=vacancies,
            forecast_function=forecast_function,
            model_name=model_name,
            initial_train_size=INITIAL_TRAINING_SIZE,
            horizon=horizon,
            checkpoint_path=create_checkpoint_name(model_key, horizon),
        )

        # Prognosen auf ungültige Werte prüfen
        if not np.isfinite(results["forecast"]).all():
            raise ValueError(
                f"{model_name}, h={horizon}: Prognosen enthalten ungültige Werte"
            )

        if (results["forecast"] == 0).any():
            raise ValueError(
                f"{model_name}, h={horizon}: Prognosen enthalten Nullwerte"
            )

        # Anzahl der erwarteten Rolling-Origin-Iterationen prüfen
        if len(results) != EXPECTED_ITERATIONS[horizon]:
            raise ValueError(
                f"{model_name}, h={horizon}: "
                f"{len(results)} statt "
                f"{EXPECTED_ITERATIONS[horizon]} Iterationen erzeugt"
            )

        # Spalten für gespeicherte Auswertung auf Deutsch benennen
        results_output = results.rename(
            columns={
                "model": "Modell",
                "horizon": "Prognosehorizont",
                "iteration": "Iteration",
                "forecast_origin": "Prognoseursprung",
                "target_date": "Prognoseziel",
                "train_size": "Trainingsumfang",
                "actual": "Tatsächlicher Wert",
                "forecast": "Prognose",
                "error": "Prognosefehler",
                "total_runtime_seconds": "Gesamtlaufzeit (Sekunden)",
            }
        )

        # Rolling-Origin-Ergebnisse speichern
        results_output.to_csv(
            model_path / f"rolling_origin_h{horizon}.csv",
            index=False,
        )

        # Fehlermaße berechnen und sammeln
        metrics.append(calculate_metrics(results))

        # Fortschritt des Modelllaufs ausgeben
        print(f"{model_name}, h={horizon}: {len(results)} Iterationen abgeschlossen")

    # Fehlermaße aller Prognosehorizonte speichern
    metrics_table = pd.concat(metrics, ignore_index=True)

    metrics_table.to_csv(
        model_path / "metrics.csv",
        index=False,
        float_format="%.4f",
    )


def run_naive_only():
    """Führt ausschließlich die Robustheitsanalyse des einfachen Naiv-Modells aus."""

    # Vollständige Zeitreihe laden
    vacancies = load_series(DATA_PATH)

    # Robustheitszeitraum Januar 2021 bis Dezember 2025 auswählen
    robustness_vacancies, _ = prepare_robustness_data(vacancies)

    # Konfiguration des einfachen Naiv-Modells speichern
    save_model_configuration(
        model_key="naive",
        model_name="Einfaches Naiv-Modell",
        configuration={"Prognoseverfahren": "Letzter bekannter Wert"},
    )

    # Einfaches Naiv-Modell für alle drei Horizonte evaluieren
    evaluate_model(
        vacancies=robustness_vacancies,
        model_key="naive",
        model_name="Einfaches Naiv-Modell",
        forecast_function=forecast_naive,
    )


def main():

    # Zeitreihe laden
    vacancies = load_series(DATA_PATH)

    # Robustheitsdaten vorbereiten
    robustness_vacancies, xgboost_history = prepare_robustness_data(vacancies)

    # SARIMA und XGBoost für Robustheitsanalyse konfigurieren
    sarima_forecast_function = configure_sarima(robustness_vacancies)
    xgboost_forecast_function = create_xgboost_forecast_function(xgboost_history)

    # Konfigurationen der Prognosemodelle
    configurations = {
        "seasonal_naive": (
            "Saisonales Naiv-Modell",
            {
                "Saisonlänge": SEASONAL_PERIOD,
            },
        ),
        "prophet": (
            "Prophet",
            {
                "Trend": GROWTH,
                "Jährliche Saisonalität": YEARLY_SEASONALITY,
                "Wöchentliche Saisonalität": WEEKLY_SEASONALITY,
                "Tägliche Saisonalität": DAILY_SEASONALITY,
                "Saisonalitätsmodus": SEASONALITY_MODE,
                "Changepoints": "Automatisch",
                "Feiertage": "Nein",
                "Exogene Variablen": "Nein",
            },
        ),
        "xgboost": (
            "XGBoost",
            {
                "Lags": str(LAGS),
                "Gleitender Mittelwert": f"{ROLLING_WINDOW} Monate",
                "Monatsdummies": 11,
                "Suchverfahren": "Random Search",
                "Random-Search-Iterationen": N_ITER_SEARCH,
                "Time-Series-Splits": N_SPLITS,
                "Validierungsgröße": VALIDATION_SIZE,
                "Auswahlkriterium": "MSE",
                "Random State": RANDOM_STATE,
                "Mehrschrittstrategie": "Rekursiv",
                "Zusätzliche Lag-Historie": "Januar bis Dezember 2020",
                **{
                    parameter: str(values)
                    for parameter, values in PARAMETER_DISTRIBUTIONS.items()
                },
            },
        ),
    }

    # Modellkonfigurationen speichern
    for model_key, (model_name, configuration) in configurations.items():
        save_model_configuration(
            model_key=model_key, model_name=model_name, configuration=configuration
        )

    # Prognosemodelle ergänzen
    MODELS.update(
        {
            "sarima": {"name": "SARIMA", "forecast_function": sarima_forecast_function},
            "prophet": {"name": "Prophet", "forecast_function": forecast_prophet},
            "xgboost": {
                "name": "XGBoost",
                "forecast_function": xgboost_forecast_function,
            },
        }
    )

    # Alle Prognosemodelle evaluieren
    for model_key, model in MODELS.items():
        evaluate_model(
            vacancies=robustness_vacancies,
            model_key=model_key,
            model_name=model["name"],
            forecast_function=model["forecast_function"],
        )


if __name__ == "__main__":
    run_naive_only()
