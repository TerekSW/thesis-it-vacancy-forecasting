"""
Einlesen und Aufbereiten des BA-Exports "ba_gemeldete_arbeitsstellen_bhg43_2016-01_2025-12_stand-2026-09"
"""

import pandas as pd

# Monatsnamen als Zahlen abbilden
MONTHS = {"Januar": 1, "Februar": 2, "März": 3, "April": 4, "Mai": 5, "Juni": 6, "Juli": 7, "August": 8, 
          "September": 9, "Oktober": 10, "November": 11, "Dezember": 12}


def parse_month(text):
    """Umwandlung Monatsdaten in Zeitstempel (1. des Monats)"""
    
    # keine Zeichenkette = kein gültiger Monat
    if not isinstance(text, str): 
        return None
    
    # Zerlegung von z.B. "Januar 2016" --> ["Januar", "2016"]
    parts = text.strip().split() 
    
    # ungültiger Eintrag 
    if len(parts) != 2:
        return None
    
    name, year = parts

    # unbekannter Monat z.B. Fußzeile
    if name not in MONTHS: 
        return None
    
    # Monatsdaten einheitlich 1. des Monats (Jahr-Monat-Tag)
    return pd.Timestamp(year=int(year), month=MONTHS[name], day=1) 


def load_data(filepath):
    """BA-Datei einlesen und Ausgabe als DataFrame (Datum, Bestand)"""
    
    # ersten 5 Zeilen enthalten Metadaten
    df = pd.read_csv(filepath, sep=";", skiprows=5, encoding="utf-8")

    # Entfernt leere Spalten (als "Unnamed" eingelesen)
    df = df.drop(columns= 
                 [col for col in df.columns 
                  if col.startswith("Unnamed")])
 
    # Umbennenung relevante Spalten
    df = df.rename(columns={"Berichtsmonat": "month",
                            "Bestand gem. Arbeitsstellen": "vacancies"})
    
    # Umwandlung Monatsdaten in Datum
    df["date"] = df["month"].apply(parse_month) 
    
    # Entfernung Zeilen ohne gültiges Datum
    df = df.dropna(subset=["date"]) 
    
    # Umwandlung Stellenbestand in Interger
    df["vacancies"] = pd.to_numeric(df["vacancies"]).astype(int) # Text in Zahl umwandeln
    
    # Sortierung Datum (aufsteigend) und neuer Index
    df = df.sort_values("date") 
    df = df.reset_index(drop=True) 
    
    return df[["date", "vacancies"]]


def check_data(df):
    """Überprüfung aufbereitete Zeitreihe auf Vollständigkeit und Datenfehler"""
    
    # Ausgabe Anzahl Monatsdaten (Ziel = 120)
    print("Anzahl Beobachtungen: ", len(df)) 
    
    # Ausgabe frühster/spätester Monat
    print("Zeitraum: ", df["date"].min().strftime("%Y-%m"),        
          "bis",
          df["date"].max().strftime("%Y-%m")) 

    # Überprüfung auf fehlende Stellenbestandswerte
    print("Fehlende Werte: ", df["vacancies"].isna().sum()) 
    
    # Erzeugung vollständige Monatsliste
    all_months = pd.date_range(start = "2016-01-01", end = "2025-12-01", freq="MS")
    
    # Ermittlung fehlende/doppelte Monate
    missing_months = all_months.difference(df["date"])
    duplicate_months = df.loc[df["date"].duplicated(), "date"]
    
    if len(missing_months) == 0 and len(duplicate_months) == 0:
       print("Es sind alle Monate einmal enthalten") 
    else:
        if len(missing_months) > 0:
            print(f"Fehlende Monate: {missing_months}")
        if len(duplicate_months) > 0:
            print(f"Duplikate: {duplicate_months}")


if __name__ == "__main__":
    
    # unbearbeiteter BA-Export
    filepath = "data/raw/ba_gemeldete_arbeitsstellen_bhg43_2016-01_2025-12_stand-2026-09.csv"
    
    # Einlesen und Aufbereiten Ba-Export
    data = load_data(filepath)
    check_data(data)
    
    # Speichert bereinigten Datensatz für Analyse
    data.to_csv("data/processed/it_vacancies_monthly.csv", index=False)
    
    print("\nDatei erfolgreich gespeichert unter data/processed/it_vacancies_monthly.csv")
       