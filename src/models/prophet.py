"""Erstellt und konfiguriert Prophet-Modelle für monatliche Zeitreihen"""

import numpy as np
import pandas as pd
from prophet import Prophet

# Prophet Konfiguration
GROWTH = "linear"
YEARLY_SEASONALITY = True
WEEKLY_SEASONALITY = False
DAILY_SEASONALITY = False
SEASONALITY_MODE = "additive"

def prepare_prophet_data(train):
    """Aufbereitung der Trainingsdaten für Prophet"""
    
    # Prophet erwartet Spalten ds = Zeitpunkt und y = Wert
    data = pd.DataFrame({
        "ds": train.index,
        "y": train.value
    })
    
    return data

