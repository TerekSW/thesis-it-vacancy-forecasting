"""Führt Rolling-Origin-Validierung der Prognosemodell durch"""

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

    # initiale Trainingsfenster mindestens eine Beobachtung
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