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
VALIDATION_SIZE = 6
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

    # Eingangsemerkmale X von der vorherzusagenden Zielvariable y trennen
    X = data.drop(columns="target")
    y = data["target"]

    return X, y


def tune_xgboost(train):
    """Bestimmt geeignete Hyperparameter für XGBoost"""

    # Trainingsdaten mit Lag-, Rolling- und Kalendermerkmalen erstellen
    X, y = prepare_xgboost_data(train)

    # Zeitliche Reihenfolge bei der Kreuzvalidierung
    # Jeder Validierungschritt zeitlich nach zugehörigen Trainingsdaten
    time_series_split = TimeSeriesSplit(n_splits=N_SPLITS, test_size=VALIDATION_SIZE)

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
        n_jobs=1,
    )

    # Hyperparameter auf dem aktuellen Trainingsfenster optimieren
    search.fit(X, y)

    # Beste Parameterkombination zurückgeben
    return search.best_params_


def forecast_xgboost(train, horizon):
    """Erstellt eine rekursive XGBoost-Prognose für den vorgegebenen Horizont"""

    # Prognosehorizont muss mindestens einen Monat umfassen
    if horizon < 1:
        raise ValueError("Der Prognosehorizont muss mindestens 1 betragen")

    # Hyperparameter auf dem aktuellen Trainingsfenster neu optimieren
    best_params = tune_xgboost(train)

    # Trainingsdaten mit Lag-, Rolling- und Kalendermerkmalen erstellen
    X, y = prepare_xgboost_data(train)

    # XGBoost-Modell mit den besten Hyperparametern erstellen
    model = XGBRegressor(
        objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=1, **best_params
    )

    # Modell auf dem aktuellen Trainingsfenster trainieren
    model.fit(X, y)

    # Kopie bisheriger Zeitreihe für rekursive Prognose
    history = train.copy()

    # Liste für einzelne Prognoseschritte
    forecasts = []

    # Prognosen schrittweise bis gewünschten Horizont erzeugen
    for step in range(horizon):

        # Nächsten monatlichen Zeitpunkt bestimmen
        next_date = history.index[-1] + pd.offsets.MonthBegin(1)

        # Leeren zukünftigen Wert an die bisherige Zeitreihe anhängen
        # Ermöglicht Merkmale für den nächsten Monat zu erzeugen
        extended_series = pd.concat([history, pd.Series([np.nan], index=[next_date])])

        # Merkmale einschließlich nächsten Monat erzeugen
        feature_data = create_xgboost_features(extended_series)

        # Nur Merkmale des nächsten zu prognostizierenden Monats verwenden
        X_next = feature_data.drop(columns="target").iloc[[-1]]

        # Prüfen, ob alle benötigten Lag-, Rolling- und Kalendermerkmale vorliegen
        # 1. any(): prüft jede Spalte auf mind. einen fehlenden Wert
        # 2. any(): prüft, ob mind. eine dieser Spalten betroffen ist
        if X_next.isna().any().any():
            raise ValueError(
                f"XGBoost konnte für {next_date.date()} "
                "keine vollständigen Merkmale erzeugen"
            )

        # Nächsten Monatswert prognostizieren
        prediction = float(model.predict(X_next)[0])

        # Nicht-endliche Werte --> numerisch ungültige Modellschätzung
        if not np.isfinite(prediction):
            raise ValueError("XGBoost erzeugte nicht-endliche Prognosewerte")

        # Prognose speichern
        forecasts.append(prediction)

        # Prognostizierten Wert an die Historie anhängen
        history.loc[next_date] = prediction

    # Prognosen als eindimensionales NumPy-Array zurückgeben
    return np.asarray(forecasts, dtype=float)
