"""Berechnet die Fehlermaße zur Bewertung der Prognosegenauigkeit"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)


def calculate_metrics(results):
    """Berechnet MAE, RMSE, MAPE und Mean Error für einen Modelllauf"""

    # Prüfen, ob Ergebnisse zur Berechnung vorhanden sind
    if results.empty:
        raise ValueError("Es leigen keine Prognoseergebnisse zur Auswertung vor")

    # tatsächliche Werte, Prognosen und Prognosefehler übernehmen
    actual = results["actual"].to_numpy(dtype=float)
    forecast = results["forecast"].to_numpy(dtype=float)

    # MAPE bei tasächlichen WErten von 0 nicht definiert
    if np.any(actual == 0):
        raise ValueError(
            "MAPE kann bei tatsächlichen Werten von 0 nicht berechnet werden"
        )

    # Mittlerer absoluter Prognosefehler (MAE)
    mae = mean_absolute_error(actual, forecast)

    # Wurzel des mittleren absoluten Prognosefehles (RMSE)
    rmse = root_mean_squared_error(actual, forecast)

    # Mittlerer absoluter prozentualer Prognosefehler (MAPE)
    mape = mean_absolute_percentage_error(actual, forecast) * 100

    # Mittlerer Prognosefehler zur Untersuchung systematischer Über-/Unterschätzung (Mean Error)
    mean_error = np.mean(actual - forecast)

    # Ergebnisse des Modelllaufs als Tabelle
    metrics = pd.DataFrame(
        [
            {
                "Modell": results["model"].iloc[0],
                "Prognosehorizont": results["horizon"].iloc[0],
                "Beobachtungen": len(results),
                "MAE": mae,
                "RMSE": rmse,
                "MAPE (in %)": mape,
                "Mean Error": mean_error,
            }
        ]
    )

    return metrics