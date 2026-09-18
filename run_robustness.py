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

import numpy as np
import pandas as pd

from src.evaluation.metrics import calculate_metrics
from src.evaluation.rolling_origin import rolling_origin
from src.models.prophet import (
    DAILY_SEASONALITY,
    GROWTH,
    SEASONALITY_MODE,
    WEEKLY_SEASONALITY,
    YEARLY_SEASONALITY,
    forecast_prophet,
)
from src.models.sarima import (
    forecast_sarima,
    ljung_box_test,
    select_sarima_specification,
)
from src.models.seasonal_naive import (
    SEASONAL_PERIOD,
    forecast_seasonal_naive,
)
from src.models.xgboost import (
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
        "name": "Saisonales Naive-Modell",
        "forecast_function": forecast_seasonal_naive,
    }
}


def load_series(filepath):
    """Lädt die aufbereitete monatliche Zeitreihe."""

    data = pd.read_csv(
        filepath,
        parse_dates=["date"]
    )

    data = data.set_index("date").asfreq("MS")

    return data["vacancies"]
