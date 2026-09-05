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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from pathlib import Path

# einheitliche Größe für Darstellungen
FIGSIZE = (10, 5)
DPI = 300

# Dateipfade
DATA_PATH = Path("data/processed/it_vacancies_monthly.csv")
FIGURE_PATH = Path("output/figures")
TABLE_PATH = Path("output/tables")

# Monatsbezeichnungen für Grafiken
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


def load_data(filepath):
    """Lädt aufbereitete monatliche Zeitreihe"""

    # Einlesen der Zeitreihe, date/Spalte automatisch als Datumswert
    data = pd.read_csv(filepath, parse_dates=["date"])

    # Datumsvariable = Index der Zeitreihe
    data = data.set_index("date").asfreq("MS")

    return data


def plot_time_series(data):
    """Erstellt einen Zeitreihenplot für den gesamten Zeitreihenzeitraum 2016-2025"""

    # Abbildung mit einheitlicher Größe
    fig, ax = plt.subplots(figsize=FIGSIZE)

    # Darstellung Stellenbestand
    ax.plot(data.index, data["vacancies"])

    # Titel und Achsenbeschriftungen
    ax.set_title("Gemeldete offene Arbeitsstellen 2016-2025")
    ax.set_xlabel("Monat")
    ax.set_ylabel("Gemeldete Arbeitsstellen")

    # Gitternetz und automatische Abstände
    ax.grid(alpha=0.3)
    fig.tight_layout()

    # Abbildung speichern
    fig.savefig(FIGURE_PATH / "fig_01_time_series.png", dpi=DPI, bbox_inches="tight")

    # Abbildung nach speichern schließen
    plt.close(fig)


def calculate_descriptive_statistics(data):
    """Berechnet deskriptive Kennzahlen"""

    # Stellenwerte für Berechnung
    vacancies = data["vacancies"]

    # niedrigster/höchster Stellenstand mit Monat
    minimum_month = vacancies.idxmin()

    maximum_month = vacancies.idxmax()

    # Tabelle für Kennzahlen/Werte
    statistics = pd.DataFrame(
        {
            "Kennzahl": [
                "Beobachtungen",
                "Mittelwert",
                "Median",
                "Standardabweichung",
                "Minimum",
                "Monat des Minimums",
                "Maximum",
                "Monat des Maximums",
            ],
            "Wert": [
                len(vacancies),
                vacancies.mean(),
                vacancies.median(),
                vacancies.std(),
                vacancies.min(),
                minimum_month.strftime("%Y-%m"),
                vacancies.max(),
                maximum_month.strftime("%Y-%m"),
            ],
        }
    )

    # Tabelle speichern
    statistics.to_csv(
        TABLE_PATH / "tab_01_descriptive_statistics.csv",
        index=False,
        float_format="%.2f",
    )


def calculate_annual_statistics(data):
    """Berechnet Jahresmittelwerte und Veränderungen zum Vorjahr"""

    # Monatswerte nach Kalenderjahr gruppiert und durchschnittlicher Stellenbestand berechnet
    annual = (
        data["vacancies"]
        .groupby(data.index.year)
        .mean()
        .rename("annual_mean")
        .to_frame()
    )

    # Prozentuale Veränderung gegenüber Vorjahr
    annual["change_percent"] = annual["annual_mean"].pct_change() * 100

    annual_output = annual.rename(
        columns={
            "annual_mean": "Jahresmittelwert",
            "change_percent": "Veränderung zum Vorjahr (in %)",
        }
    )

    annual_output.index.name = "Jahr"

    # Tabelle speichern
    annual_output.to_csv(
        TABLE_PATH / "tab_02_annual_statistics.csv", float_format="%.2f"
    )

    return annual


def plot_annual_average(annual):
    """Erstellt Balkendiagramm mit Jahresmittelwerten"""

    # Abbildung mit einheitlicher Größe
    fig, ax = plt.subplots(figsize=FIGSIZE)

    # durchschnittlicher Stellenbestand je Jahr
    ax.bar(annual.index.astype(str), annual["annual_mean"])

    # Titel und Achsenbeschriftungen
    ax.set_title("Durchschnittlich gemeldete offene Arbeitsstellen je Jahr")
    ax.set_xlabel("Jahr")
    ax.set_ylabel("Durchschnittlicher Stellenbestand")

    # Gitternetz und automatische Abstände
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    # Abbildung speichern
    fig.savefig(FIGURE_PATH / "fig_02_annual_average.png", dpi=DPI, bbox_inches="tight")

    # Abbildung nach speichern schließen
    plt.close(fig)


def add_calendar_features(data):
    """Ergänzt Spalten für Monate und Jahr für saisonale Darstellungen"""

    # Kopie erstellen
    seasonal_data = data.copy()

    # Kalenderjahr/-monat aus Datumsindex und Zahl (1-12) ableiten
    seasonal_data["year"] = seasonal_data.index.year
    seasonal_data["month"] = seasonal_data.index.month

    return seasonal_data


def plot_monthly_boxplot(data):
    """Stellt Verteilung der Stellenwerte nach Monat dar"""

    # Zusammenfassung der Stellenbestände für jeden Kalendermonat
    monthly_values = [
        data.loc[data["month"] == month, "vacancies"] for month in range(1, 13)
    ]

    # Abbildung mit einheitlicher Größe
    fig, ax = plt.subplots(figsize=FIGSIZE)

    # Boxplot für 12 Monate
    ax.boxplot(monthly_values, tick_labels=MONTH_LABELS)

    # Titel und Achsenbeschriftungen
    ax.set_title("Verteilung der Stellenbestände nach Monat")
    ax.set_xlabel("Monat")
    ax.set_ylabel("Gemeldete offene Arbeitsstellen")

    # Gitternetz und automatische Abstände
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    # Abbildung speichern
    fig.savefig(
        FIGURE_PATH / "fig_03_monthly_boxplot.png", dpi=DPI, bbox_inches="tight"
    )

    # Abbildung nach speichern schließen
    plt.close(fig)


def plot_seasonal_subseries(data):
    """Zeigt Entwicklung jedes Kalendermonats über die Jahre"""

    # Abbildung mit einheitlicher Größe
    fig, ax = plt.subplots(figsize=FIGSIZE)

    # Verlauf jedes Kalendermonats von 2016-2026
    for month in range(1, 13):
        month_data = data[data["month"] == month]

        # Entwicklung über Jahre darstellen
        ax.plot(
            month_data["year"],
            month_data["vacancies"],
            marker="o",
            label=MONTH_LABELS[month - 1],
        )

    # Titel und Achsenbeschriftungen
    ax.set_title("Entwicklung der Kalendermonate über die Jahre")
    ax.set_ylabel("Gemeldete Arbeitsstellen")
    ax.set_xlabel("Jahr")

    # Legende für 12 Kalendermonate
    ax.legend(title="Monat", ncol=3)

    # Gitternetz und automatische Abstände
    ax.grid(alpha=0.3)
    fig.tight_layout()

    # Abbildung speichern
    fig.savefig(
        FIGURE_PATH / "fig_04_seasonal_subseries.png", dpi=DPI, bbox_inches="tight"
    )

    # Abbildung nach speichern schließen
    plt.close(fig)


def plot_year_over_year(data):
    """Vergleicht monatliche Verläufe der Kalenderjahre"""

    # Abbildung erstellen
    fig, ax = plt.subplots(figsize=FIGSIZE)

    for year in sorted(data["year"].unique()):
        year_data = data[data["year"] == year]

        ax.plot(year_data["month"], year_data["vacancies"], marker="o", label=str(year))

    ax.set_title("Monatlicher Verlauf nach Kalenderjahr")
    ax.set_ylabel("Gemeldete Arbeitsstellen")
    ax.set_xlabel("Monat")

    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTH_LABELS)

    # Legende für Jahre
    ax.legend(title="Jahr", ncol=2)

    # Gitternetz und automatische Abstände
    ax.grid(alpha=0.3)
    fig.tight_layout()

    # Abbildung speichern
    fig.savefig(FIGURE_PATH / "fig_05_year_over_year.png", dpi=DPI, bbox_inches="tight")

    # Abbildung nach speichern schließen
    plt.close(fig)


def stl_decomposition(data):
    """Zerlegt Zeitreihe in Trend, Saisonalität und Restkomponente"""

    # additive Zerlegung mit jährlicher Saisonalität
    # robust = True --> weniger Einfluss Ausreißer
    stl = STL(data["vacancies"], period=12, robust=True)

    # STL-Zerlegung durchführen
    result = stl.fit()

    # STL-Komponenten in Tabelle zusammenfassen
    components = pd.DataFrame(
        {
            "Beobachtet": data["vacancies"],
            "Trend": result.trend,
            "Saisonalität": result.seasonal,
            "Rest": result.resid,
        }
    )

    components.index.name = "Datum"

    # Tabelle speichern
    components.to_csv(TABLE_PATH / "tab_03_stl_decomposition.csv", float_format="%.2f")

    # STL-Komponenten darstellen
    fig = result.plot()

    # Teilgrafiken für Beschriftungen
    axes = fig.axes

    # Achsenbeschriftungen
    axes[0].set_title("")
    axes[0].set_ylabel("Beobachtet")
    axes[1].set_ylabel("Trend")
    axes[2].set_ylabel("Saisonalität")
    axes[3].set_ylabel("Rest")
    axes[3].set_xlabel("Jahr")

    fig.suptitle("STL-Zerlegung der gemeldeten Arbeitsstellen")

    # einheitliche/automatische Anpassung Größe/Abstände
    fig.set_size_inches(10, 9)
    fig.tight_layout()

    # Abbildung speichern
    fig.savefig(
        FIGURE_PATH / "fig_06_stl_decomposition.png", dpi=DPI, bbox_inches="tight"
    )

    # Abbildung nach speichern schließen
    plt.close(fig)


def main():

    # aufbereitete Zeitreihe laden
    data = load_data(DATA_PATH)

    # Zeitreihenverlauf
    plot_time_series(data)

    # deskriptive Kennzahlen
    calculate_descriptive_statistics(data)

    # Jahresstatistiken
    annual = calculate_annual_statistics(data)
    plot_annual_average(annual)

    seasonal_data = add_calendar_features(data)

    # saisonale Darstellungen
    plot_monthly_boxplot(seasonal_data)
    plot_seasonal_subseries(seasonal_data)
    plot_year_over_year(seasonal_data)

    # STL-Zerlegung
    stl_decomposition(data)

if __name__ == "__main__":
    main()
