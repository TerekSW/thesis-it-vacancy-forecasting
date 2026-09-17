"""Stationaritätsdiagnostik der offenen gemeldeten Arbeitsstellen der Berufshauptgruppe 43

Vorgehen:
1. Daten laden
2. ADF-Test
3. KPSS-Test
4. Erste Differenzierung
5. saisonale Differenzierung
6. Kombination erste und saisonale Differenzierung untersuchen
7. ACF und PACF darstellen

Darstellungen:
-Grafiken nach output/figures
-Tabellen nach output/tables
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller, kpss

# einheitliche Größe für Darstellungen
FIGSIZE = (10, 5)
DPI = 300

# Dateipfade
DATA_PATH = Path("data/processed/it_vacancies_monthly.csv")
FIGURE_PATH = Path("output/figures")
TABLE_PATH = Path("output/tables")

# Anzahl betrachteter Verzögerungen bei ACF und PACF
LAGS = 36

# Signifikanzniveau Stationaritätstests
SIGNIFICANCE_LEVEL = 0.05

# Saisonlänge
SEASONAL_PERIOD = 12


def load_data(filepath):
    """Lädt aufbereitete monatliche Zeitreihe"""

    # Einlesen der Zeitreihe, date/Spalte automatisch als Datumswert
    data = pd.read_csv(filepath, parse_dates=["date"])

    # Datumsvariable = Index der Zeitreihe
    data = data.set_index("date").asfreq("MS")

    return data


def adf_test(series):
    """Führt Augmented-Dickey-Fuller-Test durch"""

    # ADF-Test durchführen
    # AIC = Anzahl Verzögerungen automatisch auswählen
    test_result = adfuller(series, regression="c", autolag="AIC")

    # Ergebnisse ADF-Test
    result = {
        "statistic": test_result[0],
        "p_value": test_result[1],
        "lags": test_result[2],
    }

    return result


def kpss_test(series):
    """Führt KPSS-Test durch"""

    # KPSS-Test durchführen
    # auto = Anzahl Verzögerungen automatisch bestimmt
    test_result = kpss(series, regression="c", nlags="auto")

    # Ergebnisse KPSS-Test
    result = {
        "statistic": test_result[0],
        "p_value": test_result[1],
        "lags": test_result[2],
    }

    return result


def evaluate_stationarity(adf_result, kpss_result):
    """Bewertet Stationarität anhand von ADF- und KPSS-Test"""

    # ADF p < 0.05 spricht gegen Einheitswurzel
    adf_stationarity = adf_result["p_value"] < SIGNIFICANCE_LEVEL

    # KPSS p > 0.05 spricht für Stationarität
    kpss_stationarity = kpss_result["p_value"] >= SIGNIFICANCE_LEVEL

    # beide Tests sprechen für Stationarität
    if adf_stationarity and kpss_stationarity:
        evaluation = "Stationär"

    # beide Tests sprechen gegen Stationarität
    elif not adf_stationarity and not kpss_stationarity:
        evaluation = "Nicht stationär"

    # beide Tests unterschiedliche Ergebnisse
    else:
        evaluation = "Nicht eindeutig"

    return evaluation


def stationarity_analysis(data):
    """Untersucht Stationarität der ursprünglichen/differenzierten Zeitreihen"""

    # Stellenbestand
    vacancies = data["vacancies"]

    # erste Differenz = Veränderung gegenüber Vormonat
    first_difference = vacancies.diff().dropna()

    # saisonale Differenz = Veränderung gegenüber Vorjahresmonat
    seasonal_difference = vacancies.diff(SEASONAL_PERIOD).dropna()

    # erste und saisonale Differenz
    combined_difference = seasonal_difference.diff().dropna()

    # Zeitreihe zusammenfassen
    series_data = [
        ("Original", vacancies),
        ("Erste Differenz", first_difference),
        ("Saisonale Differenz", seasonal_difference),
        ("Erste + saisonale Differenz", combined_difference),
    ]

    results = []

    # Jede Zeitreihe mit ADF- und KPSS-Test
    for name, series in series_data:

        # Stationaritätstests
        adf_result = adf_test(series)
        kpss_result = kpss_test(series)

        # Ergebnisse beurteilen
        evaluation = evaluate_stationarity(adf_result, kpss_result)

        # Ergebnisse aktueller Zeitreihe speichern
        results.append(
            {
                "name": name,
                "observations": len(series),
                "adf": adf_result,
                "kpss": kpss_result,
                "evaluation": evaluation,
            }
        )

    return (
        results,
        vacancies,
        first_difference,
        seasonal_difference,
        combined_difference,
    )


def format_p_value(p_value, is_kpss=False):
    """Formatiert p-Werte für Ergebnistabelle"""

    # KPPS p-Werte begrenzen
    if is_kpss and p_value >= 0.10:
        return "> 0,10"

    if is_kpss and p_value <= 0.01:
        return "< 0,01"

    return f"{p_value:.4f}".replace(".", ",")


def save_stationarity_results(results):
    """Speichert Ergebnisse der Stationaritätstests als Tabelle"""

    # Ergebnisse für Tabelle aufbereiten
    rows = []

    for result in results:
        rows.append(
            {
                "Zeitreihe": result["name"],
                "Beobachtungen": result["observations"],
                "ADF-Statistik": result["adf"]["statistic"],
                "ADF-p-Wert": format_p_value(result["adf"]["p_value"]),
                "ADF-Lags": result["adf"]["lags"],
                "KPSS-Statistik": result["kpss"]["statistic"],
                "KPSS-p-Wert": format_p_value(
                    result["kpss"]["p_value"],
                    is_kpss=True,
                ),
                "KPSS-Lags": result["kpss"]["lags"],
                "Bewertung": result["evaluation"],
            }
        )

    # Ergebnistabelle erstellen
    stationarity_output = pd.DataFrame(rows)

    # Tabelle speichern
    stationarity_output.to_csv(
        TABLE_PATH / "tab_07_stationarity_tests.csv", index=False, float_format="%.4f"
    )


def plot_differences(first_difference, seasonal_difference, combined_difference):
    """Stellt Differenzierungen grafisch dar"""

    # Abbildung mit 3 Bereichen erstellen
    fig, ax = plt.subplots(3, 1, figsize=(10, 10))

    # Erste Differenzierung darstellen
    ax[0].plot(first_difference.index, first_difference)

    ax[0].set_title("Erste Differenz")
    ax[0].set_ylabel("Veränderung")
    ax[0].grid(alpha=0.3)

    # Saisonale Differenz
    ax[1].plot(seasonal_difference.index, seasonal_difference)

    ax[1].set_title("Saisonale Differenz")
    ax[1].set_ylabel("Veränderung")
    ax[1].grid(alpha=0.3)

    # Erste und saisonale Differenz
    ax[2].plot(combined_difference.index, combined_difference)

    ax[2].set_title("Erste und saisonale Differenz")
    ax[2].set_ylabel("Veränderung")
    ax[2].set_xlabel("Jahr")
    ax[2].grid(alpha=0.3)

    fig.tight_layout()

    # Abbildung speichern
    fig.savefig(FIGURE_PATH / "fig_08_differences.png", dpi=DPI, bbox_inches="tight")

    # Abbildung nach speichern schließen
    plt.close(fig)


def plot_acf_pacf(
    vacancies,
    first_difference,
    seasonal_difference,
    combined_difference,
):
    """Stellt ACF und PACF der untersuchten Zeitreihen dar"""

    # Zeitreihen mit Titel und festem Dateinamen zusammenfassen
    series_data = [
        (
            vacancies,
            "Ursprüngliche Zeitreihe",
            "fig_09_acf_pacf_original.png",
        ),
        (
            first_difference,
            "Erste Differenz",
            "fig_10_acf_pacf_first_difference.png",
        ),
        (
            seasonal_difference,
            "Saisonale Differenz",
            "fig_11_acf_pacf_seasonal_difference.png",
        ),
        (
            combined_difference,
            "Erste und saisonale Differenz",
            "fig_12_acf_pacf_combined_difference.png",
        ),
    ]

    # Für jede Zeitreihe ACF und PACF darstellen
    for series, title, filename in series_data:

        # Abbildung mit 2 Bereichen erstellen
        fig, ax = plt.subplots(2, 1, figsize=(10, 8))

        # Autokorrelationsfunktion darstellen
        plot_acf(series, lags=LAGS, ax=ax[0])

        ax[0].set_title(f"ACF: {title}")
        ax[0].set_ylabel("Autokorrelation")
        ax[0].set_xlabel("Lag")
        ax[0].set_ylim(-1.05, 1.05)
        ax[0].grid(alpha=0.3)

        # partielle Autokorrelationsfunktion darstellen
        plot_pacf(series, lags=LAGS, ax=ax[1], method="ywm")

        ax[1].set_title(f"PACF: {title}")
        ax[1].set_ylabel("Partielle Autokorrelation")
        ax[1].set_xlabel("Lag")
        ax[1].set_ylim(-1.05, 1.05)
        ax[1].grid(alpha=0.3)

        # automatische Abstände
        fig.tight_layout()

        # Abbildung unter festgelegtem Dateinamen speichern
        fig.savefig(
            FIGURE_PATH / filename,
            dpi=DPI,
            bbox_inches="tight",
        )

        # Abbildung nach Speichern schließen
        plt.close(fig)


def main():

    # aufbereitete Zeitreihe laden
    data = load_data(DATA_PATH)

    # Stationaritätsanalyse durchführen
    results, vacancies, first_difference, seasonal_difference, combined_difference = (
        stationarity_analysis(data)
    )

    # Ergebnisse speichern
    save_stationarity_results(results)

    # Differenzierungen darstellen
    plot_differences(first_difference, seasonal_difference, combined_difference)

    # ACF und PACF darstellen
    plot_acf_pacf(vacancies, first_difference, seasonal_difference, combined_difference)


if __name__ == "__main__":
    main()
