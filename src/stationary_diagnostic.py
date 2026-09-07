"""Stationaritätsdiagnostik der offenen gemeldeten Arbeitsstellen der Berufshauptgruppe 43

Vorgehen:
1. Daten laden
2. ADF-Test
3. KPSS-Test
4. Differenzierung
5. ACF und PACF darstellen

Darstellungen:
-Grafiken nach output/figures
-Tabellen nach output/tables
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller, kpss

