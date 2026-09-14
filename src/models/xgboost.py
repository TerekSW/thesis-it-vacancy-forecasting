"""Erstellt und konfiguriert XGBoost-Modelle für monatliche Zeitreihen"""

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor

# Verzögerungen der Zielvariable
LAGS = [1, 2, 3, 6, 12]

# Fenstergröße für gleitenden Mittelwert
ROLLING_WINDOW = 3

# Parameter für Hyperparameteroptimierung
N_ITER_SEARCH = 50
N_SPLITS = 3
RANDOM_STATE = 42

# Suchraum für Hyperparameter
PARAMETER_DISTRIBUTIONS = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [2, 3, 4, 5],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5],
}


def create_xgboost_features(series):
    """Erstellt Merkmale für die Prognose mit XGBoost"""

    # Zielvariable in DataFrame übernehmen
    data = pd.DataFrame({"target": series})

    # Lag-Variablen aus vergangenen Werten erzeugen
    for lag in LAGS:
        data[f"lag_{lag}"] = series.shift(lag)

    # Gleitende Mittelwerte aus vergangenen 3 Monaten berechnen
    # shift(1) verhindert, dass aktueller Zielwert in Merkmal eingeht (verhindert Data Leakage)
    data["rolling_mean_3"] = series.shift(1).rolling(window=ROLLING_WINDOW).mean()

    # Monatliche Saisonalität über Dummy-Variablen abbilden
    # Januar bleibt als Referenzkategorie ohne eigene Dummy-Variable
    for month in range(2, 13):
        data[f"month_{month}"] = (data.index.month == month).astype(int)

    return data


def prepare_xgboost_data(train):
    """Bereitet Merkmale und Zielvariable für das XGBoost-Training auf"""

    # Lag-, Rolling- und Kalendermerkmale aus dem aktuellen Trainingsfenster der Zeitreihe erzeugen
    data = create_xgboost_features(train)

    # Ersten Beobachtungen enthalten aufgrund der Lag-Merkmale fehlende Werte
    # werden nicht zum Training verwendet
    data = data.dropna()

    # Eingabemerkmale X von der vorherzusagenden Zielvariable y trennen
    X = data.drop(columns="target")
    y = data["target"]

    return X, y


def tune_xgboost(train):
    """Bestimmt geeignete Hyperparameter für XGBoost"""

    # Trainingsdaten mit Lag-, Rolling- und Kalendermerkmalen erstellen
    X, y = prepare_xgboost_data(train)

    # Zeitliche Reihenfolge bei der Kreuzvalidierung
    # Jeder Validierungschritt zeitlich nach zugehörigen Trainingsdaten
    time_series_split = TimeSeriesSplit(n_splits=N_SPLITS)

    # Ausgangsmodell für die Hyperparameteroptimierung
    model = XGBRegressor(
        objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=1
    )

    # Zufällige Auswahl von 50 Parameterkombinationen aus dem Suchraum
    # Bewertung anhand des mittleren quadratischen Fehlers
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=PARAMETER_DISTRIBUTIONS,
        n_iter=N_ITER_SEARCH,
        scoring="neg_mean_squared_error",
        cv=time_series_split,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # Hyperparameter auf dem aktuellen Trainingsfenster optimieren
    search.fit(X, y)

    # Beste Parameterkombination zurückgeben
    return search.best_params_
