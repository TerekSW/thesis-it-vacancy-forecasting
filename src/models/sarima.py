"""Erstellt und konfiguriert SARIMA-Modelle für monatliche Zeitreihen"""

import warnings
from itertools import product  # Erzeugt alle Kombinationen der SARIMA-Parameter

import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox

# Warnung bei fehlernder Konvergenz
from statsmodels.tools.sm_exceptions import ConvergenceWarning

# SARIMAX-Implementierung (keine exogenen Variablen genutzt)
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Saisonlänge
SEASONAL_PERIOD = 12

# Differenzierungsordnungen aus zuvor durchgeführten Stationaritätsdiagnostik
DIFFERENCING_ORDER = 0
SEASONAL_DIFFERENCING_ORDER = 0

# Suchraum für nicht-saisonale autoregressive Ordnung p
AR_ORDERS = [0, 1, 2, 3]

# Suchraum für nicht-saisonale Moving-Average-Ordnung q
MA_ORDERS = [0, 1, 2, 3]

# Suchraum für saisonale autoregressive Ordnung P
SEASONAL_AR_ORDERS = [0, 1]

# Suchraum für saisonale Moving-Average-Ordnung Q
SEASONAL_MA_ORDERS = [0, 1]

# Lag für Ljung-Box-Test
LJUNG_BOX_LAG = 12

# Signifikanzniveau für die Residualdiagnostik
SIGNIFICANCE_LEVEL = 0.05


def fit_sarima(train, order, seasonal_order):
    """Schätzt ein SARIMA-Modell auf den Trainingsdaten"""

    # SARIMA-Modell mit festgelegter nicht-saisonaler und saisonaler Modellordnung erstellen
    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=True,
        enforce_invertibility=True,
    )

    # Konvergenzwarnungen nicht direkt ausgeben
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)

        try:
            # Modellparameter mittels Maximum-Likelihood schätzen
            fitted_model = model.fit(disp=False, maxiter=500)

            # mle_retvals enthält Informationen zum Optimierungsprozess
            # converged" gibt an, ob das Konvergenzkriterium erreicht wurde
            converged = fitted_model.mle_retvals.get("converged", False)

        # Numerische Fehler
        except (np.linalg.LinAlgError, ValueError):
            fitted_model = None
            converged = False

        # Bei fehlender Konvergenz oder numerischen Abbruch gleiche SARIMA-Spezifikation mit Nelder-Mead erneut geschätzt
        if not converged:
            fitted_model = model.fit(disp=False, method="nm", maxiter=1000)

    return fitted_model


def select_sarima_specification(train):
    """Wählt die konvergierende SARIMA-Spezifikation mit den niedrigsten AIC"""

    # Startwert unendlich, damit erster gültiger Wert automatisch übernommen wird
    best_aic = np.inf

    # Platzhalter für bisher beste Modellordnung und zugehöriges Modell
    best_order = None
    best_seasonal_order = None
    best_model = None

    # Kartesisches Produkt aller Suchräume
    parameter_combinations = product(
        AR_ORDERS, MA_ORDERS, SEASONAL_AR_ORDERS, SEASONAL_MA_ORDERS
    )

    # Alle 64 Parameterkombinationen nacheinander untersuchen
    for p, q, seasonal_p, seasonal_q in parameter_combinations:

        # Nicht-saisonale Ordnung (p, d, q)
        order = (p, DIFFERENCING_ORDER, q)

        # Saisonale Ordnung (P, D, Q, s)
        seasonal_order = (
            seasonal_p,
            SEASONAL_DIFFERENCING_ORDER,
            seasonal_q,
            SEASONAL_PERIOD,
        )

        # Aktuelle Spezifikation schätzen
        try:
            fitted_model = fit_sarima(
                train=train, order=order, seasonal_order=seasonal_order
            )
        except (ValueError, np.linalg.LinAlgError):
            continue

        # mle_retvals enthält Informationen zum Optimierungsprozess
        # converged" gibt an, ob das Konvergenzkriterium erreicht wurde
        if not fitted_model.mle_retvals.get("converged", False):
            continue

        # Prüfen, ob AIC-Wert gültige endliche Zahl
        if not np.isfinite(fitted_model.aic):
            continue

        # Spezifikation speichern, wenn AIC niedriger als bisher beste AIC
        if fitted_model.aic < best_aic:
            best_aic = fitted_model.aic
            best_order = order
            best_seasonal_order = seasonal_order
            best_model = fitted_model

    # Abbrechen, falls keine konvergierende und numerisch gültige Spezifikation gefunden wurde
    if best_model is None:
        raise ValueError(
            "Es konnte keine konvergierende SARIMA-Spezifikation bestimmt werden"
        )

    # Bestes geschätztes Modell sowie seine Ordnungen zurückgeben
    return best_model, best_order, best_seasonal_order


def ljung_box_test(fitted_model, order, seasonal_order):
    """Untersucht Residuen des ausgewählten SARIMA-Modells"""

    # Anzahl geschätzten AR- und MA-Parameter bestimmen
    # order[0] = p, order[2] = q, seasonal_order[0] = P, seasonal_order[2] = Q
    model_df = order[0] + order[2] + seasonal_order[0] + seasonal_order[2]

    # Residuen bis Lag 12 auf verbleibende Autokorrelation untersuchen
    test_result = acorr_ljungbox(
        fitted_model.resid.dropna(),
        lags=[LJUNG_BOX_LAG],
        model_df=model_df,
        return_df=True,
    )

    # Ljung-Box-Teststatistik und p-Wert auslesen
    statistic = test_result["lb_stat"].iloc[0]
    p_value = test_result["lb_pvalue"].iloc[0]

    # Nullhypothese: Bis zum betrachteten Lag liegt keine Autokorrelation der Residuen vor
    # Bei p >= 0,05 wird die Nullhypothese nicht verworfen
    if p_value >= SIGNIFICANCE_LEVEL:
        evaluation = "Keine signifikante verbleibende Autokorrelation"
    else:
        evaluation = "Signifikante verbleibende Autokorrelation"

    # Ergebnisse für die spätere Ausgabe zurückgeben
    return {"statistic": statistic, "p_value": p_value, "evaluation": evaluation}


def forecast_sarima(train, horizon, order, seasonal_order):
    """Erstellt eine SARIMA-Prognose mit festgelegter Spezifikation"""

    # Prognosehorizont muss mindestens einen Monat umfassen
    if horizon < 1:
        raise ValueError("Der Prognosehorizont muss mindestens 1 betragen")

    # zuvor ausgewählte SARIMA-Spezifikation unverändert
    # Parameter auf aktuellen Trainingsfenster neu geschätzt
    fitted_model = fit_sarima(train=train, order=order, seasonal_order=seasonal_order)

    # Prüfen, ob erneute Modellschätzung konvergiert
    if not fitted_model.mle_retvals.get("converged", False):
        raise ValueError(
            "Das SARIMA-Modell ist bei der erneuten Schätzung nicht konvergiert"
        )

    # Prognose für vollständigen Prognosehorizont erstellen
    forecast = fitted_model.forecast(steps=horizon)

    return forecast.to_numpy()
