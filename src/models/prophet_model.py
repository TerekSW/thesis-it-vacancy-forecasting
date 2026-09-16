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
    data = pd.DataFrame({"ds": train.index, "y": train.values})

    return data


def forecast_prophet(train, horizon):
    """Erstellt eine Prophet-Prognose für den vorgegebenen Prognosehorizont"""

    # Prognosehorizont muss mindestens einen Monat umfassen
    if horizon < 1:
        raise ValueError("Der Prognosehorizont muss mindestens 1 betragen")

    # Trainingsdaten in Prophet-Format umwandeln
    train_data = prepare_prophet_data(train)

    # Prophet-Modell mit festgelegter Konfiguration erstellen
    model = Prophet(
        growth=GROWTH,
        yearly_seasonality=YEARLY_SEASONALITY,
        weekly_seasonality=WEEKLY_SEASONALITY,
        daily_seasonality=DAILY_SEASONALITY,
        seasonality_mode=SEASONALITY_MODE
    )

    # Modell auf aktuellem Trainingsfenster schätzen
    model.fit(train_data)

    # Monatliche Zeitpunkte für vollständigen Prognosehorizont erzeugen
    future = model.make_future_dataframe(
        periods=horizon, freq="MS", include_history=False
    )

    # Prognose erzeugen
    forecast = model.predict(future)

    # Prognosen aus Prophet-Ausgabe übernehmen
    forecast_values = forecast["yhat"].to_numpy()

    # Nicht-endliche Werte --> numerisch ungültige Modellschätzung
    if not np.all(np.isfinite(forecast_values)):
        raise ValueError("Prophet erzeugte nicht-endliche Prognosewerte")

    return forecast_values
