"""Erstellt und konfiguriert XGBoost-Modelle für monatliche Zeitreihen"""

import pandas as pd

# Verzögerungen der Zielvariable
LAGS = [1, 2, 3, 6, 12]

# Fenstergröße für gleitenden Mittelwert
ROLLING_WINDOW = 3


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
    # nicht zum Training genutzt
    data = data.dropna()

    # Eingabemerkmale X von der vorherzusagenden Zielvariable y trennen
    x = data.drop(columns="target")
    y = data["target"]

    return x, y
