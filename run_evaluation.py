"""Führt die Hauptanalyse der Prognosemodelle aus"""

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
from src.models.seasonal_naive_model import SEASONAL_PERIOD, forecast_seasonal_naive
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
TABLE_PATH = Path("output/tables")
CHECKPOINT_PATH = Path("output/checkpoints")

# Einstellungen der Hauptanalyse
HORIZONS = [1, 3, 12]
INITIAL_TRAINING_SIZE = 60

# Erwartete Anzahl der Rolling-Origin-Iterationen
EXPECTED_ITERATIONS = {1: 60, 3: 58, 12: 49}

# Zu evaluierende Prognosemodelle
MODELS = {
    "seasonal_naive": {
        "name": "Saisonales Naiv-Modell",
        "forecast_function": forecast_seasonal_naive,
    },
    "naive": {
        "name": "Einfaches Naiv-Modell",
        "forecast_function": forecast_naive,
    },
}


def load_series(filepath):
    """Lädt aufbereitete monatliche Zeitreihe"""

    # Einlesen der Zeitreihe, date/Spalte automatisch als Datumswert
    data = pd.read_csv(filepath, parse_dates=["date"])

    # Datumsvariable = Index der Zeitreihe
    data = data.set_index("date").asfreq("MS")

    return data["vacancies"]


def create_checkpoint_name(model_key, horizon):
    """Erzeugt Dateinamen für einen Modelllauf"""
    return CHECKPOINT_PATH / f"main_{model_key}_h{horizon}.csv"


def save_model_configuration(model_key, model_name, configuration):
    """Speichert die Konfiguration des Prognosemodells"""

    # Unterordner für Modell erstellen
    model_path = TABLE_PATH / model_key

    model_path.mkdir(parents=True, exist_ok=True)

    rows = []

    # Modell, Werte und Parameter hinzufügen
    for parameter, value in configuration.items():
        rows.append({"Modell": model_name, "Parameter": parameter, "Wert": value})

    # Konfiguration in Tabelle umwandeln
    configuration_table = pd.DataFrame(rows)

    # Konfiguration speichern
    configuration_table.to_csv(model_path / "configuration.csv", index=False)


def verify_seasonal_naive(vacancies):
    """Überprüft das Rolling-Origin-Verfahren am saisonalen Naiv-Modell"""

    for horizon in HORIZONS:

        results = rolling_origin(
            vacancies=vacancies,
            forecast_function=forecast_seasonal_naive,
            model_name="Verifikation",
            initial_train_size=INITIAL_TRAINING_SIZE,
            horizon=horizon,
            max_iterations=1,
        )

        # Position des ersten Prognoseziels
        target_position = INITIAL_TRAINING_SIZE + horizon - 1

        # Erwarete Prognose entspricht Vorjahresmonat
        expected_forecast = vacancies.iloc[target_position - 12]

        if results["forecast"].iloc[0] != expected_forecast:
            raise ValueError(
                f"Verifikation fehlgeschlagen für h={horizon}: {results['forecast'].iloc[0]} statt {expected_forecast}"
            )

    print("Verifikation des Rolling-Origin-Verfahrens erfolgreich")


def configure_sarima(vacancies):
    """Konfiguriert das SARIMA-Modell für die Hauptanalyse"""

    # Initiales Trainingsfenster (60 Beobachtungen)
    initial_train = vacancies.iloc[:INITIAL_TRAINING_SIZE]

    # Dauer der SARIMA-Spezifikationssuche messen
    search_start = perf_counter()

    # SARIMA-Spezifikation mit niedrigstem AIC
    fitted_model, order, seasonal_order = select_sarima_specification(initial_train)

    specification_search_time = perf_counter() - search_start

    # Residuen des ausgewählten Modells untersuchen
    ljung_box_result = ljung_box_test(fitted_model, order, seasonal_order)

    # SARIMA-Konfiguration über die allgemeine Speicherfunktion speichern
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


def evaluate_model(vacancies, model_key, model_name, forecast_function):
    """Evaluiert ein Prognosemodell über alle Prognosehorizonte"""

    # Unterordner für Modell
    model_path = TABLE_PATH / model_key
    model_path.mkdir(parents=True, exist_ok=True)

    metrics = []
    runtime_rows = []

    # Modell für jeden Prognosehorizont evaluieren
    for horizon in HORIZONS:

        start_time = perf_counter()

        results = rolling_origin(
            vacancies=vacancies,
            forecast_function=forecast_function,
            model_name=model_name,
            initial_train_size=INITIAL_TRAINING_SIZE,
            horizon=horizon,
            checkpoint_path=create_checkpoint_name(model_key, horizon),
        )

        total_runtime = perf_counter() - start_time

        runtime_rows.append(
            {
                "Modell": model_name,
                "Prognosehorizont": horizon,
                "Gesamtlaufzeit (Sekunden)": total_runtime,
            }
        )

        # Prognosen auf ungültige Werte prüfen
        print(f"\nPrüfung {model_name}, h={horizon}:")
        print("Nullprognosen:", (results["forecast"] == 0).sum())
        print("Fehlende Prognosen:", results["forecast"].isna().sum())
        print("Alle Prognosen endlich:", np.isfinite(results["forecast"]).all())

        # Anzahl der erwartete Rolling-Origin-Iterationen überprüfen
        if len(results) != EXPECTED_ITERATIONS[horizon]:
            raise ValueError(
                f"{model_name}, h={horizon}: {len(results)} statt {EXPECTED_ITERATIONS[horizon]} Iterationen erzeugt"
            )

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
            model_path / f"rolling_origin_h{horizon}.csv", index=False
        )

        # Fehlermaße berechnen und sammeln
        metrics.append(calculate_metrics(results))

        print(f"h={horizon}: {len(results)} Iterationen abgeschlossen")

    # Fehlermaße aller Prognosehorizonte zusammenführen
    metrics_table = pd.concat(metrics, ignore_index=True)

    # Fehlermaße speichern
    metrics_table.to_csv(model_path / "metrics.csv", index=False, float_format="%.4f")

    # Gesamtlaufzeiten der einzelnen Prognosehorizonte speichern

    runtime_table = pd.DataFrame(runtime_rows)

    # Gesamtlaufzeit über alle drei Prognosehorizonte ergänzen
    model_total_runtime = runtime_table["Gesamtlaufzeit (Sekunden)"].sum()

    runtime_table.loc[len(runtime_table)] = {
        "Modell": model_name,
        "Prognosehorizont": "Gesamt",
        "Gesamtlaufzeit (Sekunden)": model_total_runtime,
    }

    runtime_table.to_csv(
        model_path / "runtime.csv",
        index=False,
        float_format="%.4f",
    )


def run_naive_only():
    """Führt ausschließlich die Hauptanalyse des einfachen Naiv-Modells aus."""

    vacancies = load_series(DATA_PATH)

    save_model_configuration(
        model_key="naive",
        model_name="Einfaches Naiv-Modell",
        configuration={"Prognoseverfahren": "Letzter bekannter Wert"},
    )

    evaluate_model(
        vacancies=vacancies,
        model_key="naive",
        model_name="Einfaches Naiv-Modell",
        forecast_function=forecast_naive,
    )


def main():

    # Zeitreihe laden
    vacancies = load_series(DATA_PATH)

    # Rolling-Origin-Verfahren überprüfen
    verify_seasonal_naive(vacancies)

    # Für saisonales Naive-Modell configuration.csv speichern
    save_model_configuration(
        model_key="seasonal_naive",
        model_name="Saisonales Naiv-Modell",
        configuration={"Saisonlänge": SEASONAL_PERIOD},
    )

    # SARIMA konfigurieren
    sarima_forecast_function = configure_sarima(vacancies)

    # SARIMA zu Prognosemodellen hinzufügen
    MODELS["sarima"] = {"name": "SARIMA", "forecast_function": sarima_forecast_function}

    # Prophet-Konfiguration speichern
    save_model_configuration(
        model_key="prophet",
        model_name="Prophet",
        configuration={
            "Trend": GROWTH,
            "Jährliche Saisonalität": YEARLY_SEASONALITY,
            "Wöchentliche Saisonalität": WEEKLY_SEASONALITY,
            "Tägliche Saisonalität": DAILY_SEASONALITY,
            "Saisonalitätsmodus": SEASONALITY_MODE,
            "Changepoints": "Automatisch",
            "Feiertage": "Nein",
            "Exogene Variablen": "Nein",
        },
    )

    # Prophet zu Prognosemodellen hinzufügen
    MODELS["prophet"] = {
        "name": "Prophet",
        "forecast_function": forecast_prophet,
    }

    # XGBoost-Konfiguration speichern
    save_model_configuration(
        model_key="xgboost",
        model_name="XGBoost",
        configuration={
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
            "n_estimators": str(PARAMETER_DISTRIBUTIONS["n_estimators"]),
            "max_depth": str(PARAMETER_DISTRIBUTIONS["max_depth"]),
            "learning_rate": str(PARAMETER_DISTRIBUTIONS["learning_rate"]),
            "subsample": str(PARAMETER_DISTRIBUTIONS["subsample"]),
            "colsample_bytree": str(PARAMETER_DISTRIBUTIONS["colsample_bytree"]),
            "min_child_weight": str(PARAMETER_DISTRIBUTIONS["min_child_weight"]),
        },
    )

    # XGBoost zu Prognosemodellen hinzufügen
    MODELS["xgboost"] = {
        "name": "XGBoost",
        "forecast_function": forecast_xgboost,
    }

    # Vorläufig ausschließlich das einfache Naiv-Modell evaluieren
    model_key = "naive"
    model = MODELS[model_key]

    save_model_configuration(
        model_key=model_key,
        model_name=model["name"],
        configuration={"Prognoseverfahren": "Letzter bekannter Wert"},
    )

    evaluate_model(
        vacancies=vacancies,
        model_key=model_key,
        model_name=model["name"],
        forecast_function=model["forecast_function"],
    )


if __name__ == "__main__":
    run_naive_only()
