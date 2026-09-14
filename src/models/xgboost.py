"""Erstellt und konfiguriert XGBoost-Modelle für monatliche Zeitreihen"""

import pandas as pd 

# Verzögerungen der Zielvariable
LAGS = [1,2,3,6,12]

# Fenstergröße für gleitenden Mittelwert
ROLLING_WINDOW = 3


def create_xgboost_features(series):
    """Erstellt Merkmale für die Prognose mit XGBoost"""