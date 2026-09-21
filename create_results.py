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
DM_ROBUSTNESS_FILE = INFERENCE_PATH / "diebold_mariano_holm_robustness.csv"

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


def format_runtime(value):
    """Formatiert Laufzeiten mit deutschem Dezimaltrennzeichen."""

    # Drei Nachkommastellen, da Laufzeiten teilweise sehr klein sind
    return f"{value:.3f}".replace(".", ",")


def load_metrics(path):
    """Lädt Fehlermaße aller Modelle"""

    tables = []

    for model_key in MODELS:

        # metrics.csv des jeweiligen Modells einlesen
        table = pd.read_csv(path / model_key / "metrics.csv")

        # Sicherstellen, dass alle vorgesehenen Horizonte enthalten sind
        horizons = set(table["Prognosehorizont"].astype(int))

        if horizons != set(HORIZONS) or len(table) != len(HORIZONS):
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
            row[f"MAE h={horizon}"] = round(values["MAE"], 1)

            row[f"RMSE h={horizon}"] = round(values["RMSE"], 1)

            row[f"MAPE h={horizon} (%)"] = round(values["MAPE (in %)"], 1)

            row[f"Mean Error h={horizon}"] = round(values["Mean Error"], 1)

        rows.append(row)

    # Tabelle speichern
    save_table(pd.DataFrame(rows), "table_5_1_forecast_accuracy.csv")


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
        offset = (index - (len(MODELS) - 1) / 2) * width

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
    save_figure(fig, "figure_5_1_mae_by_horizon.png")


def create_dm_table():
    """Erstellt Tabelle für Ergebnisse des Diebold-Mariano-Tests"""

    # berechnete Testergebnisse laden
    results = pd.read_csv(DM_FILE)

    # relevanten Spalten auswählen
    table = results[
        [
            "Prognosehorizont",
            "Referenzmodell",
            "Vergleichsmodell",
            "DM-Statistik",
            "p-Wert",
            "Holm-korrigierter p-Wert",
            "Signifikant (Holm)",
        ]
    ].copy()

    # Referenz- und Vergleichsmodell in einer Spalte zusammenfassen
    table["Vergleich"] = table["Vergleichsmodell"] + " vs. " + table["Referenzmodell"]

    # DM-Statistik auf drei Nachkommastellen runden
    table["DM-Statistik"] = table["DM-Statistik"].round(3)

    # p-Werte für die Darstellung formatieren
    table["p-Wert"] = table["p-Wert"].map(format_p_value)

    table["Holm-korrigierter p-Wert"] = table["Holm-korrigierter p-Wert"].map(
        format_p_value
    )

    # endgültig benötigten Tabellenspalten behalten
    table = table[
        [
            "Prognosehorizont",
            "Vergleich",
            "DM-Statistik",
            "p-Wert",
            "Holm-korrigierter p-Wert",
            "Signifikant (Holm)",
        ]
    ]

    save_table(table, "table_5_2_diebold_mariano.csv")


def create_forecast_figure(horizon):
    """Vergleicht tatsächliche Werte und Prognose aller Modelle"""

    # Tatsächliche Werte einmalig aus ersten Modelllauf übernehmen
    first_results = load_rolling_origin_results(TABLE_PATH, MODELS[0], horizon)

    data = first_results[["Prognoseziel", "Tatsächlicher Wert"]].copy()

    # Prognosen aller Modelle anhand des Prognoseziels zusammenführen
    for model_key in MODELS:
        results = load_rolling_origin_results(TABLE_PATH, model_key, horizon)

        # Nur Prognoseziel und Prognosewert übernehmen
        forecasts = results[["Prognoseziel", "Prognose"]].rename(
            columns={"Prognose": MODEL_SHORT_NAMES[model_key]}
        )

        # Prognosen über das Prognoseziel mit den tatsächlichen Werten verbinden
        data = data.merge(forecasts, on="Prognoseziel")

    fig, ax = plt.subplots(figsize=FIGSIZE)

    # Tatsächlichen Verlauf stärker hervorheben
    ax.plot(
        data["Prognoseziel"],
        data["Tatsächlicher Wert"],
        label="Tatsächlicher Wert",
        linewidth=2,
    )

    # Prognoseverläufe der vier Modelle ergänzen
    for model_key in MODELS:

        ax.plot(
            data["Prognoseziel"],
            data[MODEL_SHORT_NAMES[model_key]],
            label=MODEL_SHORT_NAMES[model_key],
        )

    # Achsen beschriften
    ax.set_xlabel("Prognoseziel")
    ax.set_ylabel("Bestand gemeldeter Arbeitsstellen")

    # Auf x-Achse nur Jahreszahlen anzeigen
    ax.xaxis.set_major_locator(mdates.YearLocator())

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Gitternetz und Legende ergänzen
    ax.grid(alpha=0.3)
    ax.legend()

    save_figure(fig, f"figure_5_2_forecasts_h{horizon}.png")


def get_errors(horizon):
    """Lädt Prognosefehler aller Modelle für einen Horizont"""

    errors = []

    for model_key in MODELS:

        # Rolling-Origin-Ergebnisse des jeweiligen Modells laden
        results = load_rolling_origin_results(TABLE_PATH, model_key, horizon)

        # Nur Prognosefehler als NumPy-Array übernehmen
        errors.append(results["Prognosefehler"].to_numpy())

    return errors


def create_error_figure():
    """Erstellt Boxplots der Prognosefehler für h=1 und h=12"""

    # Kurz- und Langfristhorizont in einer gemeinsamen Abbildung darstellen
    # Unterschiedliche y-Achsen verwenden, da sich die Fehlergrößen stark unterscheiden
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=False)

    # h=1 und h=12 jeweils in eigenen Panel darstellen
    for ax, horizon in zip(axes, [1, 12]):

        # Fehlerverteilungen vier Modelle darstellen
        ax.boxplot(get_errors(horizon), showmeans=True)

        # Positionen der vier Modelle auf der x-Achse setzen
        ax.set_xticks(range(1, len(MODELS) + 1))

        # Kurze Modellnamen als Beschriftung verwenden
        ax.set_xticklabels([MODEL_SHORT_NAMES[model_key] for model_key in MODELS])

        # Nulllinie:
        # positive Fehler = Unterschätzung
        # negative Fehler = Überschätzung
        ax.axhline(0, linestyle="--", linewidth=1)

        # Nur Panelbezeichnung, kein allgemeiner Abbildungstitel
        ax.set_title(f"h = {horizon}")

        # Achsen beschriften
        ax.set_xlabel("Modell")
        ax.set_ylabel("Prognosefehler")

        # Gitternetz
        ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "figure_5_3_error_distribution.png")


def create_error_h3_appendix():
    """Erstellt den Boxplot für h=3 für den Anhang"""

    fig, ax = plt.subplots(figsize=FIGSIZE)

    # Fehlerverteilungen aller Modelle für h=3 darstellen
    ax.boxplot(get_errors(3), showmeans=True)

    # Modellpositionen auf der x-Achse
    ax.set_xticks(range(1, len(MODELS) + 1))

    ax.set_xticklabels([MODEL_SHORT_NAMES[model_key] for model_key in MODELS])

    # Nulllinie zur Unterscheidung von Über- und Unterschätzung
    ax.axhline(0, linestyle="--", linewidth=1)

    # Achsen beschriften
    ax.set_xlabel("Modell")
    ax.set_ylabel("Prognosefehler")

    # Gitternetz
    ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "appendix_error_distribution_h3.png")


def get_ranking(metrics, horizon, metric):
    """Ermittelt die Modellrangfolge für ein Fehlerkennzahl"""

    # Nur Ergebnisse des gewünschten Horizonts auswählen
    data = metrics[metrics["Prognosehorizont"] == horizon]

    # Kleine Fehlerwerte entsprechen besseren Rangposition
    data = data.sort_values(metric)

    # Kurze Modellnamen in Rangfolge zurückgeben
    return [MODEL_SHORT_NAMES[model_key] for model_key in data["model_key"]]


def create_robustness_ranking(main_metrics, robustness_metrics):
    """Vergleicht die Rangfolgen von Haupt- und Robustheitsanalyse."""

    rows = []

    # MAE, RMSE und MAPE gemeinsam betrachten,
    ranking_metrics = {"MAE": "MAE", "RMSE": "RMSE", "MAPE": "MAPE (in %)"}

    # Für jede Kennzahl und jeden Horizont eine Tabellenzeile erzeugen
    for (
        metric_name,
        metric_column,
    ) in ranking_metrics.items():

        for horizon in HORIZONS:

            # Rangfolge der Hauptanalyse
            main_ranking = get_ranking(main_metrics, horizon, metric_column)

            # Rangfolge der Robustheitsanalyse
            robustness_ranking = get_ranking(robustness_metrics, horizon, metric_column)

            # Rangfolge als kompakte Zeichenfolge darstellen
            rows.append(
                {
                    "Kennzahl": metric_name,
                    "Horizont": f"h={horizon}",
                    "Rangfolge Hauptanalyse": " - ".join(main_ranking),
                    "Rangfolge Robustheitsanalyse": " - ".join(robustness_ranking),
                }
            )

    save_table(pd.DataFrame(rows), "table_5_3_robustness_ranking.csv")


def create_robustness_appendix(robustness_metrics):
    """Speichert vollständigen Robustheitskennzahlen"""

    # Für Anhang die absoluten Fehlerwerte beibehalten
    table = robustness_metrics[
        ["Modell", "Prognosehorizont", "MAE", "RMSE", "MAPE (in %)", "Mean Error"]
    ].copy()

    # MAE, RMSE und Mean Error auf ganze Stellen runden
    for column in ["MAE", "RMSE", "Mean Error"]:
        table[column] = table[column].round().astype(int)

    # MAPE mit einer Nachkommastelle darstellen
    table["MAPE (in %)"] = table["MAPE (in %)"].round(1)

    save_table(table, "appendix_robustness_metrics.csv")


def create_robustness_dm_appendix():
    """Speichert die DM-Ergebnisse der Robustheitsanalyse"""

    results = pd.read_csv(DM_ROBUSTNESS_FILE)

    # Relevante Testergebnisse auswählen
    table = results[
        [
            "Prognosehorizont",
            "Referenzmodell",
            "Vergleichsmodell",
            "DM-Statistik",
            "p-Wert",
            "Holm-korrigierter p-Wert",
            "Signifikant (Holm)",
        ]
    ].copy()

    # Modellvergleich zusammenfassen
    table["Vergleich"] = table["Vergleichsmodell"] + " vs. " + table["Referenzmodell"]

    # Teststatistik und p-Werte formatieren
    table["DM-Statistik"] = table["DM-Statistik"].round(3)

    table["p-Wert"] = table["p-Wert"].map(format_p_value)

    table["Holm-korrigierter p-Wert"] = table["Holm-korrigierter p-Wert"].map(
        format_p_value
    )

    # endgültig benötigten Tabellenspalten behalten
    table = table[
        [
            "Prognosehorizont",
            "Vergleich",
            "DM-Statistik",
            "p-Wert",
            "Holm-korrigierter p-Wert",
            "Signifikant (Holm)",
        ]
    ]

    save_table(
        table,
        "appendix_diebold_mariano_robustness.csv",
    )


def mean_runtime(model_key, horizon):
    """Berechnet die mittlere Laufzeit je Rolling-Origin-Iteration"""

    results = load_rolling_origin_results(TABLE_PATH, model_key, horizon)

    # Durchschnitt über alle Rolling-Origin-Iterationen
    return results["Gesamtlaufzeit (Sekunden)"].mean()


def get_sarima_search_time():
    """Liest die Dauer der SARIMA-Spezifikationssuche"""

    # Gespeicherte SARIMA-Konfiguration der Hauptanalyse einlesen
    configuration = pd.read_csv(TABLE_PATH / "sarima" / "configuration.csv")

    # Dauer der einmaligen Rastersuche auswählen
    value = configuration.loc[
        configuration["Parameter"] == "Dauer Spezifikationssuche (s)", "Wert"
    ]

    # Fehlende Laufzeitmessung abfangen
    if value.empty:
        raise ValueError("Dauer der SARIMA-Spezifikationssuche fehlt")

    # Wert in numerischen Datentyp umwandeln
    return float(str(value.iloc[0]).replace(",", "."))


def create_effort_table():
    """Erstellt den Vergleich des Modellierungsaufwands"""

    # Mittlere Rolling-Origin-Laufzeiten aller Modelle berechnen
    runtimes = {}

    # Alle Prognosemodelle durchlaufen
    for model_key in MODELS:

        # Für jedes Modell ein eigenes Dictionary anlegen
        runtimes[model_key] = {}

        # Alle Prognosehorizonte durchlaufen
        for horizon in HORIZONS:

            # Mittlere Laufzeit des Modells für den jeweiligen Horizont berechnen
            runtimes[model_key][horizon] = mean_runtime(model_key, horizon)
    # Kriterien als Zeilen und Modelle als Spalten darstellen.
    # Dadurch bleibt die Tabelle im Hochformat besser lesbar.
    table = pd.DataFrame(
        {
            "Kriterium": [
                "Mittlere Laufzeit h=1 (s)",
                "Mittlere Laufzeit h=3 (s)",
                "Mittlere Laufzeit h=12 (s)",
                "Spezifikationssuche (s)",
                "Modellsuche / Optimierung",
                "Optimierungshäufigkeit",
                "Modellstruktur / Merkmale",
                "Nachvollziehbarkeit",
            ],
            "Naiv": [
                format_runtime(runtimes["seasonal_naive"][1]),
                format_runtime(runtimes["seasonal_naive"][3]),
                format_runtime(runtimes["seasonal_naive"][12]),
                "-",
                "Keine",
                "Keine",
                "Vorjahreswert",
                "Direkt aus Vorjahreswert ableitbar",
            ],
            "SARIMA": [
                format_runtime(runtimes["sarima"][1]),
                format_runtime(runtimes["sarima"][3]),
                format_runtime(runtimes["sarima"][12]),
                # Einmalige Rastersuche über 64 SARIMA-Spezifikationen
                format_runtime(get_sarima_search_time()),
                "64 Spezifikationen nach AIC",
                "Auswahl einmalig, Schätzung je Iteration",
                "AR-, MA- und saisonale Komponenten",
                "Modellparameter explizit definiert",
            ],
            "Prophet": [
                format_runtime(runtimes["prophet"][1]),
                format_runtime(runtimes["prophet"][3]),
                format_runtime(runtimes["prophet"][12]),
                "-",
                "Keine separate Hyperparametersuche",
                "Schätzung je Iteration",
                "Trend, Changepoints und Saisonalität",
                "Trend- und Saisonkomponenten getrennt",
            ],
            "XGBoost": [
                format_runtime(runtimes["xgboost"][1]),
                format_runtime(runtimes["xgboost"][3]),
                format_runtime(runtimes["xgboost"][12]),
                "-",
                "50 Hyperparameterkombinationen",
                "Random Search je Iteration",
                "17 Merkmale",
                "Vorhersage durch Baumensemble",
            ],
        }
    )

    save_table(table, "table_5_4_model_effort.csv")


def create_configuration_appendix():
    """Führt die Modellkonfigurationen der Hauptanalyse zusammen."""

    tables = []

    # configuration.csv jedes Modells laden
    for model_key in MODELS:

        table = pd.read_csv(TABLE_PATH / model_key / "configuration.csv")

        tables.append(table)

    # Alle Modellkonfigurationen in gemeinsamer Tabelle speichern
    save_table(
        pd.concat(
            tables,
            ignore_index=True,
        ),
        "appendix_model_configurations.csv",
    )


def main():

    # Fehlermaße der Hauptanalyse laden
    main_metrics = load_metrics(TABLE_PATH)

    # Fehlermaße der Robustheitsanalyse laden
    robustness_metrics = load_metrics(ROBUSTNESS_PATH)

    # Ergebnisse zur Prognosegüte erstellen
    create_accuracy_table(main_metrics)
    create_mae_figure(main_metrics)
    create_dm_table()

    # Prognoseverläufe für h=1 und h=12 erstellen
    create_forecast_figure(1)
    create_forecast_figure(12)

    # Fehlerverteilungen für h=1 und h=12 erstellen
    create_error_figure()

    # Rangfolgen von Haupt- und Robustheitsanalyse vergleichen
    create_robustness_ranking(
        main_metrics,
        robustness_metrics,
    )

    # Modellierungsaufwand vergleichen
    create_effort_table()

    # Ergänzende Ergebnisse für den Anhang erstellen
    create_error_h3_appendix()
    create_robustness_appendix(robustness_metrics)
    create_robustness_dm_appendix()
    create_configuration_appendix()


if __name__ == "__main__":
    main()
