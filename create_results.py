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


def format_p_value(value):
    """Formatiert p-Werte mit drei Nachkommastellen"""

    value = float(value)

    if value < 0.001:
        return "< 0,001"

    return f"{value:.3f}".replace(".", ",")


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


def load_rolling_origin_results(path, model_key, horizon):
    """Lädt die Rolling-Origin-Ergebnisse eines Modelllaufs"""

    # Ergebnisdatei des Modells und Horizonts laden
    results = pd.read_csv(path / model_key / f"rolling_origin_h{horizon}.csv")

    # Prognoseziel für Zeitreihengrafiken als Datum einlesen
    results["Prognoseziel"] = pd.to_datetime(results["Prognoseziel"])

    return results


def create_accuracy_table(metrics):
    """Erstellt eine zentrale Ergebnistabelle der Hauptanalyse"""

    rows = []

    # Pro Modell eine Tabellenzeile erstellen
    for model_key in MODELS:

        model_metrics = metrics[metrics["model_key"] == model_key]

        row = {"Modell": MODEL_NAMES[model_key]}

        # Kennzahlen für Prognosehorizonte ergänzen
        for horizon in HORIZONS:

            values = model_metrics[model_metrics["Prognosehorizont"] == horizon].iloc[0]

            # Für die Darstellung auf eine Nachkommastelle runden
            row[f"MAE h={horizon}"] = round(
                values["MAE"],
                1,
            )

            row[f"RMSE h={horizon}"] = round(
                values["RMSE"],
                1,
            )

            row[f"MAPE h={horizon} (%)"] = round(
                values["MAPE (in %)"],
                1,
            )

            row[f"Mean Error h={horizon}"] = round(
                values["Mean Error"],
                1,
            )

        rows.append(row)

    # Tabelle speichern
    save_table(
        pd.DataFrame(rows),
        "table_5_1_forecast_accuracy.csv",
    )


def create_mae_figure(metrics):
    """Erstellt en gruppiertes Balkendiagramm des MAE"""

    fig, ax = plt.subplots(figsize=FIGSIZE)

    # Positionen der drei Prognosehorizonte auf x-Achse
    positions = np.arange(len(HORIZONS))

    width = 0.19

    # Für jedes Modell eine eigene Balkenreihe erzeugen
    for index, model_key in enumerate(MODELS):

        # Kennzahlen des aktuellen Modells nach Horizont indexieren
        model_metrics = metrics[metrics["model_key"] == model_key].set_index(
            "Prognosehorizont"
        )

        # MAE-Werte in der Reihenfolge h=1, h=3 und h=12 übernehmen
        values = [model_metrics.loc[horizon, "MAE"] for horizon in HORIZONS]

        # Balken der vier Modelle innerhalb eines Horizonts nebeneinander setzen
        offset = index - (len(MODELS) - 1 / 2) * width

        ax.bar(
            positions + offset, values, width=width, label=MODEL_SHORT_NAMES[model_key]
        )

        # Achsen beschriften
        ax.set_xlabel("Prognosehorizont")
        ax.set_ylabel("MAE")

        # Horizontbezeichnungen auf der x-Achse setzen
        ax.set_xticks(positions)
        ax.set_xticklabels([f"h = {horizon}" for horizon in HORIZONS])

        # Gitternetz
        ax.grid(axis="y", alpha=0.3)

        # Gitternetz hinter die Balken legen
        ax.set_axisbelow(True)

        # Legende der vier Modelle 
        ax.legend()

        # Abbildung speichern
        save_figure(
            fig,
            "figure_5_1_mae_by_horizon.png",
        )
