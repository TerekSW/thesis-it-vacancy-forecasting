
"""Prüft die Prognosen des einfachen Naiv-Modells."""

import pandas as pd

from src.models.naive_model import forecast_naive

train = pd.Series([14000, 13500, 13000])

print(forecast_naive(train, 1))
print(forecast_naive(train, 3))
print(forecast_naive(train, 12))
