"""
Explorative Analyse der gemeldeten Arbeitsstellen (Berufshauptgruppe 43)

Vorgehen:
1. Daten laden
2. Zeitreihenplots
3. Deskriptive Kennzahlen
4. Jahresmittelwerte
5. Saisonalität
6. STL-Zerlegung

Darstellungen:
-Grafiken nach output/figures
-Tabellen nach output/tables
"""

import matplotlib as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

# einheiltiche Größe für Darstellungen
FIGSIZE = (10, 5)
DPI = 150

# Speicherorte Abbildungen/Tabellen
FIGURE_PATH = "output/figures"
TABLE_PATH = "output/tables"

MONTH_LABELS = [
    "Jan",
    "Feb",
    "Mär",
    "Apr",
    "Mai",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Okt",
    "Nov",
    "Dez",
]
