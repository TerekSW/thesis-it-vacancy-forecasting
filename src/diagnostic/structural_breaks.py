"""
Analyse struktureller Brüche der offenen gemeldeten Arbeitsstellen der Berufshauptgruppe 43

Vorgehen:
1. Daten laden
2. Regressionsvariablen
3. Chow-Test für vorgegebenen Bruchzeitpunkt
4. Bai-Perron-Analyse für unbekannte Bruchzeitpunkte
5. Sensitivitätsanalyse mit unterschiedlichen Mindestsegmentlängen und Auswahlkriterien
6. Ergebnisse speichern/darstellen

Darstellungen:
-Grafiken nach output/figures
-Tabellen nach output/tables
"""

from itertools import combinations, pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import f

# einheitliche Größe für Darstellungen
FIGSIZE = (10, 5)
DPI = 300

# Dateipfade
DATA_PATH = Path("data/processed/it_vacancies_monthly.csv")
FIGURE_PATH = Path("output/figures")
TABLE_PATH = Path("output/tables")

# vorgegebener Strukturbruch für Chow-Test
# April 2020 als erster vollständiger Monat (nach Beginn COVID-19-Maßnahmen)
CHOW_BREAK_DATE = pd.Timestamp("2020-04-01")

# Mindestabschnitt 24 Monate (2 Jahreszyklen)
# verhindert sehr kurze Ausschläge als Strukturbrüche zu interpretieren
MIN_SEGMENT_LENGTH = 24

# Mindestsegmentlänge für Sensitivitätsanalyse
SENSITIVITY_MIN_SEGMENT_LENGTHS = [12, 24, 36]

# Maximum zu schätzende Bruchzeitpunkte
MAX_BREAKS = 3

# Straffaktor 0.299 * log(n)^2.1
LWZ_COEFFICIENT = 0.299
LWZ_EXPONENT = 2.1


def load_data(filepath):
    """Lädt aufbereitete monatliche Zeitreihe"""

    # Einlesen der Zeitreihe, date/Spalte automatisch als Datumswert
    data = pd.read_csv(filepath, parse_dates=["date"])

    # Datumsvariable = Index der Zeitreihe
    data = data.set_index("date").asfreq("MS")

    return data


def create_regression_matrix(data, boundaries):
    """Erstellt Regressionsvariablen für vorgegebene Zeitabschnitte"""

    # Monatsdummies mit Januar als Referenzmonat (month_2, month_3, usw.)
    month_dummies = pd.get_dummies(
        data.index.month, prefix="month", drop_first=True, dtype=float
    )

    # gleichen Datumsindex benutzen
    month_dummies.index = data.index

    # Montatseffekte gelten für gesamten Zeitraum
    regression_data = month_dummies.copy()

    # Für jeden Abschnitt eigenes Niveau und Zeittrend erstellen
    for segment_number, (start, end) in enumerate(pairwise(boundaries), start=1):

        # Innerhalb aktuellen Abschnitt = 1, außerhalb = 0
        segment_constant = np.zeros(len(data))
        segment_constant[start:end] = 1

        # eigener Zeittrend innerhalb aktuellen Zeittrend
        # Start bei 0
        segment_time = np.zeros(len(data))
        segment_time[start:end] = np.arange(end - start)

        # Niveau und Zeittrend des Abschnitts hinzufügen
        regression_data[f"segment_{segment_number}_const"] = segment_constant
        regression_data[f"segment_{segment_number}_time"] = segment_time

    return regression_data


def calculate_rss(y, x):
    """Berechnet Residuenquadratsumme einer Regression"""

    # lineare Regression schätzen (kleinste Quadrate)
    model = sm.OLS(y, x).fit()

    # Summe quadrierten Abweichung zwischen beobachteten und durch Regression geschätzten Werten
    return model.ssr


def calculate_information_criteria(rss, n, parameter_count):
    """Berechnet BIC und LWZ für eine geschätzte Segmentierung"""

    # Gleicher Anpassungsterm für beide Kriterien
    fit_term = n * np.log(rss / n)

    # BIC steigt die Strafe für zusätzliche Parameter mit log(n)
    bic_penalty = np.log(n)
    bic = fit_term + parameter_count * bic_penalty

    # LWZ besitzt stärkeren Strafterm
    lwz_penalty = LWZ_COEFFICIENT * np.log(n) ** LWZ_EXPONENT
    lwz = fit_term + parameter_count * lwz_penalty

    return bic, lwz


def chow_test(data, break_date):
    """Führt Chow-Test durch. Vorgegebenen Zeitpunkt auf Strukturbruch prüfen"""

    # Stellenbestand als abhängige Variable
    y = data["vacancies"]

    # Position vorgegebenen Strukturbruch bestimmen
    break_position = data.index.get_loc(break_date)

    n = len(data)

    # Modell ohne Strukturbruch
    restricted_boundaries = (0, n)

    # Regressionsmatrix ohne Strukturbruch erstellen
    x_restricted = create_regression_matrix(data, restricted_boundaries)

    # RSS ohne Strukturbruch berechnen
    rss_restricted = calculate_rss(y, x_restricted)

    # Modell mit Strukturbruch
    # Modell an vorgegebenen Bruchzeitpunkt teilen
    unrestricted_boundaries = (0, break_position, n)

    # Regressionsmatrix mit zwei Abschnitten erstellen
    x_unrestricted = create_regression_matrix(data, unrestricted_boundaries)

    # RSS mit Strukturbruch berechnen
    rss_unrestricted = calculate_rss(y, x_unrestricted)

    # Anzahl zusätzlicher Parameter durch Strukturbruch
    restriction_count = x_unrestricted.shape[1] - x_restricted.shape[1]

    # Parameteranzahl Modell mit Strukturbruch
    unrestricted_parameter_count = x_unrestricted.shape[1]

    # Zähler F-Statistik
    numerator = (rss_restricted - rss_unrestricted) / restriction_count

    # Nenner F-Statistik
    denominator = rss_unrestricted / (n - unrestricted_parameter_count)

    # F-Statistik berechnen
    f_statistic = numerator / denominator

    # Freiheitsgrade
    dfn = restriction_count
    dfd = n - unrestricted_parameter_count

    # p-Wert der F-Verteilung
    p_value = f.sf(f_statistic, dfn, dfd)

    # Ergebnisse
    result = {"break_date": break_date, "f_statistic": f_statistic, "p_value": p_value}

    return result


def save_chow_results(chow_result):
    """Speichert Ergebnisse des Chow-Tests als Tabelle"""

    # Signifikanz auf 5% Niveau beurteilen
    significance = (
        "Statistisch signifikant"
        if chow_result["p_value"] < 0.05
        else "Nicht signifikant"
    )

    # Ergebnisstabelle erstellen
    chow_output = pd.DataFrame(
        {
            "Bruchdatum": [chow_result["break_date"].strftime("%Y.%m")],
            "F-Statistik": [chow_result["f_statistic"]],
            "p-Wert": [chow_result["p_value"]],
            "Signifikanz": [significance],
        }
    )

    # Tabelle speichern
    chow_output.to_csv(
        TABLE_PATH / "tab_04_chow_test.csv", index=False, float_format="%.4f"
    )


def bai_perron_analysis(data, min_segment_length=MIN_SEGMENT_LENGTH):
    """Schätzt unbekannte Strukturbrüche nach Bai-Perron-Prinzip
    und wählt Bruchanzahl nach BIC aus"""

    # Stellenbestand als abhängige Variable
    y = data["vacancies"]

    # Anzahl Beobachtungen
    n = len(data)

    # Maximale mögliche Bruchanzahl abhängig von der Mindestsegmentlänge bestimmen
    # mehr als eine zulässige Segmentierung möglich
    # Vermeidung erzwungene Lösung ohne freie Bruchpunktschätzung
    max_admissible_breaks = min(
        MAX_BREAKS,
        (n - 1) // min_segment_length - 1,
    )

    # Ergebnisse für unterschiedliche Anzahlen von Strukturbrüchen
    results = []

    # unterschiedliche Anzahlen von Strukturbrüchen untersuchen
    for break_count in range(max_admissible_breaks + 1):
        # Zu Beginn keine optimale Aufteilung, daher Vergleichswert unendlich
        best_rss = np.inf
        # Positionen für beste Brüche
        best_breaks = ()

        # Mögliche Bruchzeitpunkte erzeugen
        # Anfang und Ende muss jeweils mindestens festgelegte Mindestsegmentlänge verbleiben
        possible_breaks = combinations(
            range(min_segment_length, n - min_segment_length + 1), break_count
        )

        # Jede mögliche Kombination von Bruchzeitpunkten prüfen
        for break_positions in possible_breaks:
            # Start + mögliche Brüche + Ende zusammenfassen
            boundaries = (0, *break_positions, n)

            # Länge einzelnen Zeitabschnitte berechnen
            segment_lengths = np.diff(boundaries)

            # Mindestlänge Abschnitt überprüfen, wenn zu kurz Kombination nicht untersuchen
            if np.any(segment_lengths < min_segment_length):
                continue

            # Regressionsmatrix für aktuelle Verteilung erstellen
            regression_data = create_regression_matrix(data, boundaries)

            # RSS der aktuellen Aufteilung berechnen
            total_rss = calculate_rss(y, regression_data)

            # Prüfen, ob Aufteilung besser (kleinere RSS) als bisher untersuchte Kombinationen
            if total_rss < best_rss:
                best_rss = total_rss
                best_breaks = break_positions

        # Prüfen, ob für die aktuelle Bruchanzahl zulässige
        # Segmentierung gefunden wurde
        if not np.isfinite(best_rss):
            raise RuntimeError(
                "Keine zulässige Segmentierung für "
                f"{break_count} Brüche und Mindestsegmentlänge "
                f"{min_segment_length} gefunden."
            )

        # Grenzen besten gefundenen Aufteilung
        best_boundaries = (0, *best_breaks, n)

        # Regressionsmatrix besten Modells erstellen
        best_regression_data = create_regression_matrix(data, best_boundaries)

        # Anzahl Regressionsparameter bestes Modell
        regression_parameter_count = best_regression_data.shape[1]

        # geschätzten Bruchpositionen berücksichtigen
        total_parameters = regression_parameter_count + break_count

        # BIC und LWZ für beste Segmentierung berechnen
        bic, lwz = calculate_information_criteria(best_rss, n, total_parameters)

        # Position der ermittelten Brüche in Datumswert umwandeln
        break_dates = [data.index[position] for position in best_breaks]

        results.append(
            {
                "break_count": break_count,
                "break_dates": break_dates,
                "rss": best_rss,
                "bic": bic,
                "lwz": lwz,
            }
        )

    # bestes Modell = niedrigster BIC-Wert
    best_result = min(results, key=lambda result: result["bic"])

    return results, best_result


def select_best_break_result(results, criterion):
    """Wählt bestes Modell anhand von BIC und LWZ aus"""

    criterion = criterion.lower()

    # nur beide Auswahlkriterien zulassen
    if criterion not in {"bic", "lwz"}:
        raise ValueError("Kriterium muss 'bic' oder 'lwz' sein")

    # kleinsten Wert des gewählten Informationskriteriums auswählen
    return min(results, key=lambda result: result[criterion])


def run_breakpoint_sensitivity(data, reference_results=None):
    """Prüft Stabilität der Bruchzeitpunkte über mehrere Varianten

    -Mindestsegmentlängen 12, 24 und 36 Monate
    -optimale Bruchzahl für jede Mindestsegmentlänge anhand BIC und LWZ ausgewählt"""

    sensitivity_results = []

    for min_segment_length in SENSITIVITY_MIN_SEGMENT_LENGTHS:

        # Ergebnisse der Hauptanalyse für 24 Monate wiederverwenden
        if min_segment_length == MIN_SEGMENT_LENGTH and reference_results is not None:

            # vorhandene Ergebnisse aus Hauptanalyse übernehmen
            results = reference_results

        # Für andere Mindestsegmentlängen Bai-Perron-Analyse durchführen
        else:
            results, _ = bai_perron_analysis(
                data, min_segment_length=min_segment_length
            )

        # Für jede Mindestsegmentlänge beide Auswahlkriterien untersuchen
        for criterion in ("bic", "lwz"):
            # Modell auswählen dass nach aktuellen Kriterium den kleinsten Wert besitzt
            best_result = select_best_break_result(results, criterion)

            # Ergebnis der Sensitivitätsanalyse  hinzufügen
            sensitivity_results.append(
                {
                    "min_segment_length": min_segment_length,
                    "criterion": criterion.upper(),
                    "break_count": best_result["break_count"],
                    "break_dates": best_result["break_dates"],
                    "bic": best_result["bic"],
                    "lwz": best_result["lwz"],
                }
            )

    return sensitivity_results


def save_bai_perron_results(results, best_result):
    """Speichert Ergebnisse der Bai-Perron-Analyse als Tabelle"""

    # Ergebnisse für jede untersuchte Bruchanzahl aufbereiten
    break_dates = []

    for result in results:
        formatted_dates = []

        for date in result["break_dates"]:
            formatted_dates.append(date.strftime("%Y.%m"))

        break_dates.append("; ".join(formatted_dates))

    # Ergebnisstabelle erstellen
    bai_perron_output = pd.DataFrame(
        {
            "Mindestsegmentlänge": [MIN_SEGMENT_LENGTH] * len(results),
            "Anzahl Brüche": [result["break_count"] for result in results],
            "Bruchdaten": break_dates,
            "RSS": [result["rss"] for result in results],
            "BIC": [result["bic"] for result in results],
            "Ausgewählt": [
                "Ja" if result["break_count"] == best_result["break_count"] else "Nein"
                for result in results
            ],
        }
    )

    bai_perron_output.to_csv(
        TABLE_PATH / "tab_05_bai_perron.csv", index=False, float_format="%.2f"
    )


def save_breakpoint_sensitivity(sensitivity_results):
    """Speichert Ergebnisse der Sensitivitätsanalyse zur Bruchpunktbestimmung als Tabelle"""

    rows = []

    # Jede ausgewählte Variante in eine Tabellenzeile umwandeln
    for result in sensitivity_results:

        formatted_dates = "; ".join(
            date.strftime("%Y.%m") for date in result["break_dates"]
        )
        # Ergebnis der Zeile hinzufügen
        rows.append(
            {
                "Mindestsegmentlänge": result["min_segment_length"],
                "Kriterium": result["criterion"],
                "Anzahl Brüche": result["break_count"],
                "Bruchdatum": formatted_dates,
                "BIC": result["bic"],
                "LWZ": result["lwz"],
            }
        )

    sensitivity_output = pd.DataFrame(rows)

    # Tabelle speichern
    sensitivity_output.to_csv(
        TABLE_PATH / "tab_06_breakpoint_sensitivity.csv",
        index=False,
        float_format="%.2f",
    )


def plot_structural_breaks(data, chow_result, bai_perron_result):
    """Stellt ermittelte Strukturbrüche grafisch dar"""

    # Abbildung erstellen
    fig, ax = plt.subplots(figsize=FIGSIZE)

    # ursprüngliche Zeitreihe darstellen
    ax.plot(data.index, data["vacancies"], label="Gemeldete offene Arbeitsstellen")

    # vorgegebenen Bruchzeitpunkt Chow-Test darstellen
    ax.axvline(chow_result["break_date"], linestyle="--", label="Chow-Test")

    # Bruchzeitpunkte Bai-Perron-Analyse darstellen
    for number, break_date in enumerate(bai_perron_result["break_dates"]):
        ax.axvline(
            break_date,
            linestyle=":",
            label="Bai-Perron-basierte Bruchpunktanalyse" if number == 0 else None,
        )

    # Titel und Achsenbeschriftungen
    ax.set_title("Strukturbrüche der offenen gemeldeten Arbeitsstellen")
    ax.set_ylabel("Gemeldete offene Arbeitsstellen")
    ax.set_xlabel("Jahr")

    # Gitternetz, Legende und automatische Abstände
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    # Abbildung speichern
    fig.savefig(
        FIGURE_PATH / "fig_07_structural_breaks.png", dpi=DPI, bbox_inches="tight"
    )

    # Abbildung nach speichern schließen
    plt.close(fig)


def main():

    # Aufbereitete Zeitreihe laden
    data = load_data(DATA_PATH)

    # Chow-Test
    chow_result = chow_test(data, CHOW_BREAK_DATE)
    save_chow_results(chow_result)

    # Bai-Perron-Analyse
    bai_perron_results, best_bai_perron = bai_perron_analysis(data)
    save_bai_perron_results(bai_perron_results, best_bai_perron)

    # Sensitivitätsanalyse 12/24/36 Monate
    # Auswahl nach BIC/LWZ
    sensitivity_results = run_breakpoint_sensitivity(
        data, reference_results=bai_perron_results
    )

    save_breakpoint_sensitivity(sensitivity_results)

    # grafische Darstellungen
    plot_structural_breaks(data, chow_result, best_bai_perron)


if __name__ == "__main__":
    main()
