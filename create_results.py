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
import pandas as pd
from PIL import Image

# Dateipfade
TABLE_PATH = Path("output/tables")
ROBUSTNESS_PATH = TABLE_PATH / "robustness"
INFERENCE_PATH = TABLE_PATH / "inference"

OUTPUT_TABLE_PATH = TABLE_PATH / "chapter5"
OUTPUT_FIGURE_PATH = Path("output/figures/chapter5")

DM_FILE = INFERENCE_PATH / "diebold_mariano_holm.csv"
DM_ROBUSTNESS_FILE = INFERENCE_PATH / "diebold_mariano_holm_robustness.csv"

DM_NAIVE_FILE = INFERENCE_PATH / "diebold_mariano_holm_naive.csv"
DM_NAIVE_ROBUSTNESS_FILE = INFERENCE_PATH / "diebold_mariano_holm_naive_robustness.csv"

# Modelle und Prognosehorizonte
MODELS = ["naive", "seasonal_naive", "sarima", "prophet", "xgboost"]
HORIZONS = [1, 3, 12]

MODEL_NAMES = {
    "naive": "Einfaches Naiv-Modell",
    "seasonal_naive": "Saisonales Naiv-Modell",
    "sarima": "SARIMA",
    "prophet": "Prophet",
    "xgboost": "XGBoost",
}

MODEL_SHORT_NAMES = {
    "naive": "Naiv",
    "seasonal_naive": "Saisonal naiv",
    "sarima": "SARIMA",
    "prophet": "Prophet",
    "xgboost": "XGBoost",
}


FIGSIZE = (10, 5)
DPI = 600

# Einheitliche Modellfarben
MODEL_COLORS = {
    "naive": "tab:purple",
    "seasonal_naive": "tab:gray",
    "sarima": "tab:blue",
    "prophet": "tab:orange",
    "xgboost": "tab:green",
}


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


def combine_images(image_paths, output_path):
    """Fügt mehrere Abbildungen horizontal zusammen"""

    # Abbildungen laden und einheitlich in RGB umwandeln
    images = [Image.open(path).convert("RGB") for path in image_paths]

    # Gesamtbreite als Summe aller Einzelbreiten
    width = sum(image.width for image in images)
    height = max(image.height for image in images)

    # Leere weiße Fläche für die zusammengeführte Abbildung erzeugen
    combined = Image.new("RGB", (width, height), "white")

    x = 0

    # Abbildungen nacheinander von links nach rechts einfügen
    for image in images:
        combined.paste(image, (x, 0))

        # Startposition um Breite der eingefügten Abbildung verschieben
        x += image.width

    # Zusammengeführte Abbildung mit einheitlicher Auflösung speichern
    combined.save(
        output_path,
        dpi=(DPI, DPI),
    )

    for image in images:
        image.close()


def format_p_value(value):
    """Formatiert p-Werte mit drei Nachkommastellen"""

    value = float(value)

    if value < 0.001:
        return "< 0,001"

    return f"{value:.3f}".replace(".", ",")


def format_runtime(value):
    """Formatiert Laufzeiten mit deutschem Dezimaltrennzeichen."""

    value = float(value)

    if 0 < value < 0.001:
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
    """Erstellt die zentrale Ergebnistabelle zur Prognosegüte"""

    rows = []

    # Für jedes Modell und jeden Prognosehorizont eine Zeile erstellen
    for horizon in HORIZONS:

        for model_key in MODELS:

            values = metrics[
                (metrics["model_key"] == model_key)
                & (metrics["Prognosehorizont"] == horizon)
            ].iloc[0]

            rows.append(
                {
                    "Prognosehorizont": horizon,
                    "Modell": MODEL_NAMES[model_key],
                    "MAE": round(values["MAE"]),
                    "RMSE": round(values["RMSE"]),
                    "MAPE (%)": round(values["MAPE (in %)"], 1),
                }
            )

    # Tabelle speichern
    save_table(
        pd.DataFrame(rows),
        "table_5_1_forecast_accuracy.csv",
    )


def create_forecast_metrics_appendix(metrics, filename):
    """Speichert die vollständigen Fehlermaße der Hauptanalyse/Robustheitsanalyse"""

    rows = []

    # Nach Prognosehorizont gruppieren
    for horizon in HORIZONS:

        for model_key in MODELS:

            values = metrics[
                (metrics["model_key"] == model_key)
                & (metrics["Prognosehorizont"] == horizon)
            ].iloc[0]

            rows.append(
                {
                    "Prognosehorizont": horizon,
                    "Modell": MODEL_NAMES[model_key],
                    "MAE": round(values["MAE"]),
                    "RMSE": round(values["RMSE"]),
                    "MAPE (%)": round(values["MAPE (in %)"], 1),
                    "Mean Error": round(values["Mean Error"]),
                }
            )

    save_table(pd.DataFrame(rows), filename)


def create_mae_figure(metrics):
    """Erstellt ein Liniendiagramm des MAE über die Prognosehorizonte"""

    fig, ax = plt.subplots(figsize=FIGSIZE)

    # Für jedes Modell eine eigene Linie erzeugen
    for model_key in MODELS:

        # Kennzahlen des aktuellen Modells nach Horizont indexieren
        model_metrics = metrics[metrics["model_key"] == model_key].set_index(
            "Prognosehorizont"
        )

        # MAE-Werte für h=1, h=3 und h=12
        values = [model_metrics.loc[horizon, "MAE"] for horizon in HORIZONS]

        # Linie des Modells darstellen
        ax.plot(
            HORIZONS,
            values,
            marker="o",
            linewidth=2,
            label=MODEL_SHORT_NAMES[model_key],
            color=MODEL_COLORS[model_key],
            linestyle="--" if model_key == "naive" else "-",
            zorder=4 if model_key == "naive" else 2,
        )

    # Achsen beschriften
    ax.set_xlabel("Prognosehorizont")
    ax.set_ylabel("MAE")

    # Tatsächliche Prognosehorizonte darstellen
    ax.set_xticks(HORIZONS)

    # Gitternetz
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)

    # Legende
    ax.legend()

    # Abbildung speichern
    save_figure(fig, "figure_5_1_mae_by_horizon.png")


def create_dm_table():
    """Erstellt die DM-Tabelle für beide Referenzmodelle."""

    # Ergebnisse gegen beide Referenzmodelle laden
    seasonal_results = pd.read_csv(DM_FILE)
    naive_results = pd.read_csv(DM_NAIVE_FILE)

    # Ergebnisse zusammenführen
    results = pd.concat(
        [seasonal_results, naive_results],
        ignore_index=True,
    )

    # Tabelle formatieren und speichern
    table = format_dm_table(results)

    save_table(table, "table_5_2_diebold_mariano.csv")


def format_dm_table(results):
    """Formatiert die DM-Ergebnisse für beide Referenzmodelle."""

    # Benötigte Spalten übernehmen
    columns = [
        "Prognosehorizont",
        "Referenzmodell",
        "Vergleichsmodell",
        "DM-Statistik",
        "p-Wert",
        "Holm-korrigierter p-Wert",
        "Signifikant (Holm)",
    ]

    table = results[columns].copy()

    # Teststatistik und p-Werte formatieren
    table["DM-Statistik"] = table["DM-Statistik"].round(3)
    table["p-Wert"] = table["p-Wert"].map(format_p_value)
    table["Holm-korrigierter p-Wert"] = table["Holm-korrigierter p-Wert"].map(
        format_p_value
    )

    return table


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
        color="black",
    )

    # Prognoseverläufe aller Modelle darstellen
    for model_key in MODELS:
        ax.plot(
            data["Prognoseziel"],
            data[MODEL_SHORT_NAMES[model_key]],
            label=MODEL_SHORT_NAMES[model_key],
            color=MODEL_COLORS[model_key],
            linestyle="--" if model_key == "naive" else "-",
            linewidth=2 if model_key == "naive" else 1.5,
            zorder=4 if model_key == "naive" else 2,
        )

    # Achsen beschriften
    ax.set_xlabel("Prognoseziel")
    ax.set_ylabel("Bestand gemeldeter Arbeitsstellen")

    # Prognosehorizont in der Abbildung kennzeichnen
    ax.text(
        0.02,
        0.96,
        f"h = {horizon}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
    )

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

        # Fehlerverteilungen der Modelle darstellen
        boxplot = ax.boxplot(
            get_errors(horizon),
            showmeans=True,
            patch_artist=True,
            medianprops={
                "color": "black",
                "linewidth": 1.5,
            },
            meanprops={
                "marker": "D",
                "markerfacecolor": "black",
                "markeredgecolor": "black",
                "markersize": 5,
            },
        )

        # Boxen entsprechend der Modellfarben einfärben
        for box, model_key in zip(boxplot["boxes"], MODELS):
            box.set_facecolor(MODEL_COLORS[model_key])

            box.set_alpha(0.55)

        # Positionen der Modelle auf der x-Achse setzen
        ax.set_xticks(range(1, len(MODELS) + 1))

        # Kurze Modellnamen als Beschriftung verwenden
        ax.set_xticklabels([MODEL_SHORT_NAMES[model_key] for model_key in MODELS])

        # Nulllinie:
        # positive Fehler = Unterschätzung
        # negative Fehler = Überschätzung
        ax.axhline(0, linestyle="--", linewidth=1, color="black")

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
    boxplot = ax.boxplot(
        get_errors(3),
        showmeans=True,
        patch_artist=True,
        medianprops={
            "color": "black",
            "linewidth": 1.5,
        },
        meanprops={
            "marker": "D",
            "markerfacecolor": "black",
            "markeredgecolor": "black",
            "markersize": 5,
        },
    )
    # Einheitliche Modellfarben verwenden
    for box, model_key in zip(boxplot["boxes"], MODELS):
        box.set_facecolor(MODEL_COLORS[model_key])

        box.set_alpha(0.55)

    # Modellpositionen auf der x-Achse
    ax.set_xticks(range(1, len(MODELS) + 1))

    ax.set_xticklabels([MODEL_SHORT_NAMES[model_key] for model_key in MODELS])

    # Nulllinie zur Unterscheidung von Über- und Unterschätzung
    ax.axhline(0, linestyle="--", linewidth=1, color="black")

    # Achsen beschriften
    ax.set_xlabel("Modell")
    ax.set_ylabel("Prognosefehler")

    # Gitternetz
    ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "appendix_error_distribution_h3.png")


def create_error_origin_figure(horizon):
    """Stellt die Prognosefehler über die Rolling-Origin-Iterationen dar"""

    # Erwartete Anzahl der Iterationen je Prognosehorizont
    expected_iterations = {
        1: 60,
        3: 58,
        12: 49,
    }

    # Nur die vorgesehenen Prognosehorizonte zulassen
    if horizon not in expected_iterations:
        raise ValueError(f"Ungültiger Prognosehorizont: h={horizon}")

    fig, ax = plt.subplots(figsize=FIGSIZE)

    # Fehlerverlauf jedes Modells darstellen
    for model_key in MODELS:

        # Rolling-Origin-Ergebnisse laden
        results = load_rolling_origin_results(
            TABLE_PATH,
            model_key,
            horizon,
        )

        # Erwartete Anzahl der Iterationen prüfen
        if len(results) != expected_iterations[horizon]:
            raise ValueError(
                f"{MODEL_NAMES[model_key]}, h={horizon}: "
                f"{len(results)} statt "
                f"{expected_iterations[horizon]} Iterationen"
            )

        # Prognosefehler über Prognoseziele darstellen
        ax.plot(
            results["Prognoseziel"],
            results["Prognosefehler"],
            label=MODEL_SHORT_NAMES[model_key],
            color=MODEL_COLORS[model_key],
            linewidth=2 if model_key == "naive" else 1.5,
            linestyle="--" if model_key == "naive" else "-",
            zorder=4 if model_key == "naive" else 2,
        )

    # Nulllinie:
    # positive Fehler = Unterschätzung
    # negative Fehler = Überschätzung
    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
        color="black",
    )

    # Prognosehorizont kennzeichnen
    ax.text(
        0.02,
        0.96,
        f"h = {horizon}",
        transform=ax.transAxes,
        ha="left",
        va="top",
    )

    # Achsen beschriften
    ax.set_xlabel("Prognoseziel")
    ax.set_ylabel("Prognosefehler")

    # Jahreszahlen auf x-Achse
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Gitternetz und Legende
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend()

    # Abbildung speichern
    save_figure(
        fig,
        f"figure_error_over_origins_h{horizon}.png",
    )


def get_ranking(metrics, horizon, metric):
    """Ermittelt die Modellrangfolge und berücksichtigt Gleichstände."""

    # Ergebnisse des gewünschten Horizonts auswählen
    data = metrics[metrics["Prognosehorizont"] == horizon].copy()

    # Modelle nach Prognosefehler sortieren
    data = data.sort_values(metric)

    # Beide Naiv-Modelle sind bei h=12 gleichwertig
    if horizon == 12:
        naive_value = data.loc[data["model_key"] == "naive", metric].iloc[0]

        seasonal_value = data.loc[data["model_key"] == "seasonal_naive", metric].iloc[0]

        if abs(naive_value - seasonal_value) < 1e-6:
            ranking = []
            tie_added = False

            for model_key in data["model_key"]:
                if model_key in ("naive", "seasonal_naive"):
                    if not tie_added:
                        ranking.append("Naiv = Saisonal naiv")
                        tie_added = True
                else:
                    ranking.append(MODEL_SHORT_NAMES[model_key])

            return ranking

    # Rangfolge ohne Gleichstand
    return [MODEL_SHORT_NAMES[model_key] for model_key in data["model_key"]]


def create_robustness_ranking(main_metrics, robustness_metrics):
    """Vergleicht die Rangfolgen von Haupt- und Robustheitsanalyse"""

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


def create_robustness_dm_appendix():
    """Erstellt die DM-Tabelle der Robustheitsanalyse."""

    # Ergebnisse gegen beide Referenzmodelle laden
    seasonal_results = pd.read_csv(DM_ROBUSTNESS_FILE)
    naive_results = pd.read_csv(DM_NAIVE_ROBUSTNESS_FILE)

    # Ergebnisse zusammenführen
    results = pd.concat(
        [seasonal_results, naive_results],
        ignore_index=True,
    )

    # Ergebnisse formatieren
    table = format_dm_table(results)

    # Vergleichsmodelle eindeutig bezeichnen
    table["Vergleich"] = table["Vergleichsmodell"] + " vs. " + table["Referenzmodell"]

    # Benötigte Spalten auswählen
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


def load_total_runtime(model_key):
    """Lädt die gemessene Gesamtlaufzeit eines Modells"""

    runtime_path = TABLE_PATH / model_key / "runtime.csv"
    runtime = pd.read_csv(runtime_path)

    total_row = runtime[runtime["Prognosehorizont"].astype(str) == "Gesamt"]

    if total_row.empty:
        raise ValueError(f"Keine Gesamtlaufzeit für {model_key} gefunden.")

    return total_row["Gesamtlaufzeit (Sekunden)"].iloc[0]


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

    # Gesamtlaufzeiten der Modelläufe
    naive_total_runtime = load_total_runtime("naive")
    seasonal_naive_total_runtime = load_total_runtime("seasonal_naive")
    sarima_total_runtime = load_total_runtime("sarima")
    prophet_total_runtime = load_total_runtime("prophet")
    xgboost_total_runtime = load_total_runtime("xgboost")

    # Kriterien als Zeilen und Modelle als Spalten darstellen.
    # Dadurch bleibt die Tabelle im Hochformat besser lesbar.
    table = pd.DataFrame(
        {
            "Kriterium": [
                "Mittlere Laufzeit h=1 (s)",
                "Mittlere Laufzeit h=3 (s)",
                "Mittlere Laufzeit h=12 (s)",
                "Gesamtlaufzeit Hauptanalyse (s)",
                "Separate Suchlaufzeit (s)",
                "Modellsuche / Optimierung",
                "Optimierungshäufigkeit",
                "Modellstruktur / Merkmale",
                "Nachvollziehbarkeit",
            ],
            "Naiv": [
                format_runtime(runtimes["naive"][1]),
                format_runtime(runtimes["naive"][3]),
                format_runtime(runtimes["naive"][12]),
                format_runtime(naive_total_runtime),
                "-",
                "Keine",
                "Keine",
                "Letzter bekannter Wert",
                "Direkt aus dem letzten Wert ableitbar",
            ],
            "Saisonal naiv": [
                format_runtime(runtimes["seasonal_naive"][1]),
                format_runtime(runtimes["seasonal_naive"][3]),
                format_runtime(runtimes["seasonal_naive"][12]),
                format_runtime(seasonal_naive_total_runtime),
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
                format_runtime(sarima_total_runtime),
                # Einmalige Rastersuche über 64 SARIMA-Spezifikationen
                format_runtime(get_sarima_search_time()),
                "64 Spezifikationen nach AIC",
                "Auswahl einmalig, Schätzung je Iteration",
                "AR-, MA- und saisonale Komponenten",
                "Modellaufbau klar nachvollziehbar",
            ],
            "Prophet": [
                format_runtime(runtimes["prophet"][1]),
                format_runtime(runtimes["prophet"][3]),
                format_runtime(runtimes["prophet"][12]),
                format_runtime(prophet_total_runtime),
                "-",
                "Keine separate Hyperparametersuche",
                "Schätzung je Iteration",
                "Trend, Changepoints und Saisonalität",
                "Trend- und Saisonkomponenten getrennt darstellbar",
            ],
            "XGBoost": [
                format_runtime(runtimes["xgboost"][1]),
                format_runtime(runtimes["xgboost"][3]),
                format_runtime(runtimes["xgboost"][12]),
                format_runtime(xgboost_total_runtime),
                "In Iterationslaufzeit enthalten",
                "50 Hyperparameterkombinationen",
                "Random Search je Iteration",
                "Baumensemble, 17 Merkmale",
                "Komplexer Modellaufbau mit vielen Entscheidungsbäumen",
            ],
        }
    )

    save_table(table, "table_5_4_model_effort.csv")


def format_configuration_value(parameter, value):
    """Formatiert ausgewählte Konfigurationswerte für den Anhang"""

    # Gewünschte Anzahl der Nachkommastellen
    decimal_places = {
        "AIC": 2,
        "Dauer Spezifikationssuche (s)": 1,
        "Ljung-Box-Statistik": 2,
        "Ljung-Box-p-Wert": 3,
    }

    # Andere Konfigurationswerte unverändert zurückgeben
    if parameter not in decimal_places:
        return value

    # Numerischen Wert einlesen
    numeric_value = float(str(value).replace(",", "."))

    # Anzahl der Nachkommastellen bestimmen
    decimals = decimal_places[parameter]

    # Mit deutschem Dezimaltrennzeichen formatieren
    return f"{numeric_value:.{decimals}f}".replace(".", ",")


def create_configuration_appendix():
    """Führt die Modellkonfigurationen beider Analysen zusammen"""

    tables = []

    # Haupt- und Robustheitsanalyse berücksichtigen
    analyses = {
        "Hauptanalyse": TABLE_PATH,
        "Robustheitsanalyse": ROBUSTNESS_PATH,
    }

    # Beide Analysen durchlaufen
    for analysis_name, analysis_path in analyses.items():

        # Konfiguration jedes Modells laden
        for model_key in MODELS:

            filepath = analysis_path / model_key / "configuration.csv"

            # Prüfen, ob Konfigurationsdatei vorhanden ist
            if not filepath.exists():
                raise FileNotFoundError(
                    f"Konfigurationsdatei nicht gefunden: {filepath}"
                )

            table = pd.read_csv(filepath)

            # Analyse als zusätzliche Spalte ergänzen
            table.insert(
                0,
                "Analyse",
                analysis_name,
            )

            # Ausgewählte numerische Werte lesbar formatieren
            table["Wert"] = table.apply(
                lambda row: format_configuration_value(
                    row["Parameter"],
                    row["Wert"],
                ),
                axis=1,
            )

            tables.append(table)

    # Konfigurationen gemeinsam speichern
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
    create_forecast_figure(3)
    create_forecast_figure(12)

    # h=1 und h=12 zu einer gemeinsamen Abbildung zusammenführen
    combine_images(
        [
            OUTPUT_FIGURE_PATH / "figure_5_2_forecasts_h1.png",
            OUTPUT_FIGURE_PATH / "figure_5_2_forecasts_h12.png",
        ],
        OUTPUT_FIGURE_PATH / "figure_5_2_forecasts_combined.png",
    )

    # Fehlerverteilungen für h=1 und h=12 erstellen
    create_error_figure()

    # Fehlerverlauf über die 58 Rolling-Origin-Iterationen für h=3
    create_error_origin_figure(1)
    create_error_origin_figure(3)
    create_error_origin_figure(12)

    # Rangfolgen von Haupt- und Robustheitsanalyse vergleichen
    create_robustness_ranking(
        main_metrics,
        robustness_metrics,
    )

    # Modellierungsaufwand vergleichen
    create_effort_table()

    # Ergänzende Ergebnisse für den Anhang erstellen
    create_forecast_metrics_appendix(main_metrics, "appendix_forecast_metrics.csv")
    create_error_h3_appendix()
    create_forecast_metrics_appendix(
        robustness_metrics, "appendix_robustness_metrics.csv"
    )
    create_robustness_dm_appendix()
    create_configuration_appendix()


if __name__ == "__main__":
    main()
