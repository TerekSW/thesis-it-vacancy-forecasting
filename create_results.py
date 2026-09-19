"""Erstellt Abbildungen und Tabellen für das Ergebniskapitel 5 der Bachelorarbeit

Das Skript verwendet ausschließlich bereits erzeugte Ergebnisdateien der
Haupt- und Robustheitsanalyse. Prognosemodelle werden nicht erneut geschätzt.

Ausgaben:
- kompakte Tabellen nach output/tables/chapter5
- Abbildungen nach output/figures/chapter5
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Dateipfade
TABLE_PATH = Path("output/tables")
ROBUSTNESS_PATH = TABLE_PATH / "robustness"
INFERENCE_PATH = TABLE_PATH / "inference"

OUTPUT_TABLE_PATH = TABLE_PATH / "chapter5"
OUTPUT_FIGURE_PATH = Path("output/figures/chapter5")

DM_FILE = INFERENCE_PATH / "diebold_mariano_holm.csv"
DM_ROBUSTNESS_FILE = INFERENCE_PATH / "diebold_mariano_holm_robustheit.csv"

# Modelle und Prognosehorizonte
MODELS = ["seasonal_naive", "sarima", "prophet", "xgboost"]
HORIZONS = [1, 3, 12]

MODEL_NAMES = {
    "seasonal_naive": "Saisonales Naive-Modell",
    "sarima": "SARIMA",
    "prophet": "Prophet",
    "xgboost": "XGBoost",
}

MODEL_SHORT_NAMES = {
    "seasonal_naive": "Naiv",
    "sarima": "SARIMA",
    "prophet": "Prophet",
    "xgboost": "XGBoost",
}

FIGSIZE = (10, 5)
DPI = 300


def save_table(table, filename):
    """Speichert eine Tabelle"""

    OUTPUT_TABLE_PATH.mkdir(parents=True, exist_ok=True)

    table.to_csv(OUTPUT_TABLE_PATH / filename, index=False, sep=";", decimal=",")


def save_figure(fig, filename):
    """Speichert eine Abbildung"""

    OUTPUT_FIGURE_PATH.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(OUTPUT_FIGURE_PATH / filename, dpi=DPI, bbox_inches="tight")

    plt.close(fig)


def load_metrics(path):
    """Lädt Fehlermaße aller Modelle"""

    tables = []

    for model_key in MODELS:

        # metrics.csv des jeweiligen Modells einlesen
        table = pd.read_csv(path / model_key / "metrics.csv")

        # Sicherstellen, dass alle vorgesehenen Horizonte enthalten sind
        horizons = set(table["Prognosehorizont"].astype(int))

        if horizons != set(HORIZONS):
            raise ValueError(f"Fehlende Prognosehorizonte {MODEL_NAMES[model_key]}")

        # Technischen Modellschlüssel und lesbaren Namen ergänzen
        table["model_key"] = model_key
        table["Modell"] = MODEL_NAMES[model_key]

        tables.append(table)

    # Ergebnisse aller Modelle zu einer Tabelle zusammenführen
    return pd.concat(tables, ignore_index=True)
