"""Führt Rolling-Origin-Validierung der Prognosemodelle durch"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


def rolling_origin(
    vacancies,
    forecast_function,
    model_name,
    initial_train_size,
    horizon,
    max_iterations=None,
    checkpoint_path=None,
):
    """Führt Rolling-Origin-Validierung mit wachsenden Trainingsfenster durch"""

    # initiale Trainingsfenster muss mindestens eine Beobachtung umfassen
    if initial_train_size < 1:
        raise ValueError("Das initiale Trainingsfenster muss mindestens 1 betragen")

    # Prognosehorizont mindestens ein Monat
    if horizon < 1:
        raise ValueError("Der Prognosehorizont muss mindestens 1 betragen")

    # Werte kleiner 1 führen zu leeren Evaluationszeitraum
    if max_iterations is not None and max_iterations < 1:
        raise ValueError(
            "Die maximale Anzahl der Iterationen muss mindestens 1 betragen"
        )

    # Bestimmen, wie viele Rolling-Origin-Iterationen mit Beobachtungen, initialen Trainingsfenster und Prognosehorizont möglich
    possible_iterations = len(vacancies) - initial_train_size - horizon + 1

    # Prüfen, ob nach Trainingsfenster und Prognosehorizont noch mindestens eine Prognose übrig bleibt
    if possible_iterations < 1:
        raise ValueError(
            "Es stehen keine Evaluationsbeobachtungen für das Trainingsfenster und Prognosehorizont zur Verfügung"
        )

    # Für endgültigen Lauf alle möglichen Iterationen verwenden
    # Höchstens so viele wie möglich und vorgegeben
    if max_iterations is None:
        n_iterations = possible_iterations
    else:
        n_iterations = min(possible_iterations, max_iterations)

    # Zwischenergebnisse speichern
    # angegebener Pfad vorbereiten, Zielordner erstellen
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    # Liste zur Speicherung der Ergebnisse aller Rolling-Origin-Iterationen
    results = []

    # Jede Iteration = neuer Prognosesprung
    for iteration in range(n_iterations):

        # Ende aktuellen Trainingsfensters bestimmen
        # Iteration = 0 entspricht train_end initalen Trainingsfenster
        # Anschließend wächst Trainingsfenster je Iteration um einen Monat
        train_end = initial_train_size + iteration

        # Alle bis aktuellen Prognosezeitpunkt verfügbaren Beobachtungen für Trainingsdaten
        train = vacancies.iloc[:train_end]

        # Position tatsächlicher Zielwert bestimmen
        target_position = train_end + horizon - 1

        # Zeitpunkt und tatsächlich beobachteten Wert des Prognoseziels speichern
        target_date = vacancies.index[target_position]
        actual = float(vacancies.iloc[target_position])

        # Laufzeit vollständigen Modellfunktion messen
        # enthalten alle Schritte innerhaln jeweiligen Prognosefunktion
        start_time = perf_counter()

        # Modell mit aktuellen Trainingsfenster ausführen und Prognose für vollständigen Prognosehorizont erstellen
        forecast = forecast_function(train, horizon)

        # Gesamtlaufzeit der Modellfunktion
        total_runtime = perf_counter() - start_time

        # Ausgabe Prognosemodelle in eindimensionalen numpy Array
        forecast = np.asarray(forecast, dtype=float).reshape(-1)

        # Prüfen, ob alle Prognosewerte numerisch gültig sind
        if not np.all(np.isfinite(forecast)):
            raise ValueError(
                f"{model_name} erzeugte nicht-endliche Prognosewerte "
                f"bei Prognoseursprung {train.index[-1]}"
            )

        # Modell erzeugt tatsächlich so viele Prognosewerte, wie durch Prognosehorizonte vorgegeben
        if len(forecast) != horizon:
            raise ValueError(
                f"{model_name} erzeugte {len(forecast)} statt {horizon} Prognosewerte"
            )

        # Für Evaluation ausschließlich h-Schritt-Prognose
        forecast_value = float(forecast[-1])

        # Prognosefehler als tatsächlicher Wert - Prognosewert
        # positiv --> zu niedrige Prognose
        # negativ --> zu hohe Prognose
        error = actual - forecast_value

        # Ergebnisse der Iterationen speichern
        results.append(
            {
                "model": model_name,
                "horizon": horizon,
                "iteration": iteration + 1,
                "forecast_origin": train.index[-1],
                "target_date": target_date,
                "train_size": len(train),
                "actual": actual,
                "forecast": forecast_value,
                "error": error,
                "total_runtime_seconds": total_runtime,
            }
        )

        # nach jeder Iteration aktuellen Stand speichern
        if checkpoint_path is not None:
            pd.DataFrame(results).to_csv(checkpoint_path, index=False, encoding="utf-8")

    # Ergebnisse aller Iterationen als DataFrame zurückgeben
    return pd.DataFrame(results)
