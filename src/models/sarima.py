"""Erstellt und konfiguriert SARIMA-Modelle für monatliche Zeitreihen"""

import warnings
from itertools import product

import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import ConvergenceWarning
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

    # SARIMA-Modell mit festgelegter nicht-saisonaler  und saisonaler Modellordnung erstellen
    model = SARIMAX(train, order=order, seasonal_order=seasonal_order)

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

