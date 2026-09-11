"""Erstellt ein saisonales Naive-Modell als Referenzmodell"""

import numpy as np

# Saisonlänge
SEASONAL_PERIOD = 12


def forecast_seasonal_naive(train, horizon):
    """Erstellt eine saisonale naive Prognose für monatliche Daten"""

    # Prognosehorizont überprüfen
    if horizon < 1:
        raise ValueError("Der Prognosehorizont muss mindestens 1 betragen")

    # mindestens eine vollständige Saisonperiode erforderlich
    if len(train) < SEASONAL_PERIOD:
        raise ValueError(
            f"für das saisonale Naive-Modell werden mindestens {SEASONAL_PERIOD} Beobachtungen benötigt"
        )

    # Werte der letzten 12 Monate (eine Saisonperiode) als Array
    last_season = train.iloc[-SEASONAL_PERIOD:].to_numpy()

    # Bei Horizonten über 12 saisonales Muster wiederholen
    repetitions = int(np.ceil(horizon / SEASONAL_PERIOD))
    forecast = np.tile(last_season, repetitions)
    
    # nur benötigten Prognosehorizont zurückgeben
    return forecast[:horizon]


