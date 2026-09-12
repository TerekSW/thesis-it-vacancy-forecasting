"""Führt die Hauptanalyse der Prognosemodelle aus"""

from pathlib import Path

import pandas as pd

from src.evaluation.metrics import calculate_metrics
from src.evaluation.rolling_origin import rolling_origin
from src.models.seasonal_naive import forecast_seasonal_naive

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
        "name": "Saisonales Naive-Modell",
        "forecast_function": forecast_seasonal_naive,
    }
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


def evaluate_model(vacancies, model_key, model_name, forecast_function):
    """Evaluiert ein Prognosemodell über alle Prognosehorizonte"""

    # Unterordner für Modell
    model_path = TABLE_PATH / model_key
    model_path.mkdir(exist_ok=True)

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


def verify_seasonal_naive(vacancies):
    """Überprüft das Rolling-Origin-Verfahren am saisonalen Naive-Modell"""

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

    print("Verfikation des Rolling-Origin-Verfahrens erfolgreich")


def main():

    vacancies = load_series(DATA_PATH)

    verify_seasonal_naive(vacancies)

    for model_key, model in MODELS.items():

        print(f"{model['name']}:")

        evaluate_model(
            vacancies=vacancies,
            model_key=model_key,
            model_name=model["name"],
            forecast_function=model["forecast_function"],
        )


if __name__ == "__main__":
    main()
