
"""Erstellt Prognosen mit dem einfachen Naiv-Modell."""

import numpy as np


def forecast_naive(train, horizon):
    """Verwendet den letzten bekannten Wert für alle Prognosemonate."""

    if len(train) == 0:
        raise ValueError("Es sind keine Trainingsdaten vorhanden.")

    if horizon < 1:
        raise ValueError("Der Prognosehorizont muss mindestens 1 sein.")

    last_value = float(train.iloc[-1])

    return np.full(horizon, last_value)


