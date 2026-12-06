# Predictive Analysis für den deutschen IT-Arbeitsmarkt

Predictive Analysis für den deutschen IT-Arbeitsmarkt: 
Entwicklung und Evaluation von SARIMA-, Prophet- und XGBoost-Modellen auf Basis offener Daten der         
Bundesagentur für Arbeit

Dieses Repository enthält den Python-Code meiner Bachelorarbeit im Studiengang Wirtschaftsinformatik (B.Sc.) an der IU Internationalen Hochschule.

## Über das Projekt

Ziel der Arbeit ist die Prognose des monatlichen Bestands gemeldeter IT-Arbeitsstellen in Deutschland und der Vergleich verschiedener Prognoseverfahren hinsichtlich ihrer Genauigkeit, Robustheit und ihres Implementierungsaufwands.

**Forschungsfragen:**

1. Welches Prognosemodell erzielt die höchste Prognosegenauigkeit, gemessen anhand von MAE, RMSE und MAPE?
2. Wie unterscheiden sich Prognosebias und Stabilität der Modelle über verschiedene Untersuchungszeiträume?
3. Welcher Zusammenhang besteht zwischen Modellkomplexität, Prognosegenauigkeit und Implementierungsaufwand?

**Datengrundlage:**
- Quelle: Bundesagentur für Arbeit
- Berufsgruppe: KldB 2010, Berufshauptgruppe 43 (IKT-Berufe)
- Zeitraum: Januar 2016 bis Dezember 2025
- Umfang: 120 monatliche Beobachtungen

## Modelle und Methoden

**Prognosemodelle:**
- Einfaches Naiv-Modell
- Saisonales Naiv-Modell
- SARIMA
- Prophet
- XGBoost

**Analyse und Evaluation:**
- Explorative Zeitreihenanalyse und STL-Zerlegung
- Stationaritätstests (ADF, KPSS)
- Autokorrelationsanalyse (ACF, PACF)
- Strukturbruchanalyse (Chow-Test, Bai-Perron)
- Rolling-Origin-Validierung (1, 3 und 12 Monate)
- Fehlermaße: MAE, RMSE, MAPE und Mean Error
- Diebold-Mariano-Test und Robustheitsanalyse
- Feature Engineering und Hyperparameteroptimierung

## Ergebnisse

SARIMA erzielte in der Haupt- und Robustheitsanalyse für alle untersuchten Prognosehorizonte die höchste Prognosegenauigkeit.

**Mean Absolute Error (MAE) der Hauptanalyse:**

| Modell | 1 Monat | 3 Monate | 12 Monate |
|---|---:|---:|---:|
| Naiv | 457 | 1.181 | 4.052 |
| Saisonal naiv | 3.938 | 3.994 | 4.052 |
| **SARIMA** | **334** | **700** | **2.440** |
| Prophet | 3.510 | 4.163 | 6.953 |
| XGBoost | 547 | 1.255 | 4.342 |

*MAE in gemeldeten Arbeitsstellen.*

Die Ergebnisse zeigen, dass eine höhere Modellkomplexität nicht zwangsläufig zu besseren Prognosen führt.

## Technologien

- **Sprache:** Python
- **Datenverarbeitung:** pandas, NumPy
- **Statistische Modellierung:** statsmodels
- **Prognoseverfahren:** Prophet, XGBoost
- **Machine Learning:** scikit-learn
- **Bildverarbeitung:** Pillow
- **Versionsverwaltung:** Git, GitHub

## Projektstruktur

```text
thesis-it-vacancy-forecasting/
├── data/                   # Rohdaten und aufbereitete Daten
├── src/                    # Datenanalyse, Prognosemodelle und Evaluation
├── output/                 # Ergebnisse und Abbildungen
├── combine_figures.py      # Zusammenführung von Prognoseabbildungen
├── create_results.py       # Erstellung von Ergebnistabellen und Abbildungen
├── run_evaluation.py       # Hauptanalyse
├── run_robustness.py       # Robustheitsanalyse
├── requirements.txt        # Python-Abhängigkeiten
└── README.md
```

## Installation und Ausführung

**Voraussetzungen:** Python 3.x, pip und Git.

Repository klonen:

```bash
git clone https://github.com/TerekSW/thesis-it-vacancy-forecasting.git
cd thesis-it-vacancy-forecasting
```

Virtuelle Umgebung erstellen:

```bash
python -m venv .venv
```

Unter Windows (PowerShell) aktivieren:

```powershell
.\.venv\Scripts\Activate.ps1
```

Abhängigkeiten installieren:

```bash
python -m pip install -r requirements.txt
```

**Hauptanalyse ausführen:**

```bash
python run_evaluation.py
```

**Robustheitsanalyse ausführen:**

```bash
python run_robustness.py
```

**Ergebnisse und Abbildungen erstellen:**

```bash
python create_results.py
```

Die Skripte werden aus dem Hauptverzeichnis ausgeführt. Die benötigten Daten befinden sich unter `data/`, die erzeugten Ergebnisse unter `output/`.

## Reproduzierbarkeit und Einschränkungen

- Dokumentierte Python-Abhängigkeiten in `requirements.txt`
- Festgelegte Modellkonfigurationen und Zufallsstartwert (`random_state=42`)
- Speicherung von Prognosen, Fehlermaßen und Modellkonfigurationen
- Checkpoints zur Sicherung von Zwischenergebnissen
- Plausibilitätsprüfungen der Daten und Prognosen
- Begrenzte Datenbasis mit 120 Monatswerten
- Nur bei der BA gemeldete offene Arbeitsstellen
- Mögliche Auswirkungen der KldB-Überarbeitung ab 2021
- Eingeschränkte Übertragbarkeit auf andere Arbeitsmarktdaten

## Autor

**Tobias Weber**  
B.Sc. Wirtschaftsinformatik – IU Internationale Hochschule

GitHub: [TerekSW](https://github.com/TerekSW)

## Lizenz

Alle Rechte vorbehalten. Die Veröffentlichung des Quellcodes in diesem Repository gewährt keine zusätzliche Nutzungslizenz.