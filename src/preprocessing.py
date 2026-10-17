# ==============================
# PREPROCESSING
# ==============================

import os
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_data(path):
    """Charge la base de données.

    Supporte les fichiers CSV et Excel (.xls, .xlsx). Si l'extension
    n'est pas reconnue, on tente d'abord de lire en CSV puis en Excel
    et on lève une erreur claire si les deux lectures échouent.
    """
    if path is None:
        raise ValueError("`path` must be provided")

    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = p.suffix.lower()

    try:
        if ext == ".csv":
            return pd.read_csv(p)
        if ext in (".xls", ".xlsx"):
            # prefer openpyxl for .xlsx (installed in the workspace venv)
            engine = "openpyxl" if ext == ".xlsx" else None
            return pd.read_excel(p, engine=engine)

        # Unknown extension: try CSV first, then Excel
        try:
            return pd.read_csv(p)
        except Exception as e_csv:
            try:
                return pd.read_excel(p)
            except Exception as e_xl:
                raise ValueError(
                    f"Unable to read file as CSV or Excel. CSV error: {e_csv}; Excel error: {e_xl}"
                )
    except Exception:
        # re-raise to provide a traceback to the caller
        raise


def clean_data(df):
    """Nettoyage : suppression NA et doublons"""
    df = df.dropna()
    df = df.drop_duplicates()
    return df


def encode_target(df):
    """Encodage de la variable `Stress_Class` en valeurs numériques.

    Cette fonction effectue la conversion en place sur la colonne
    `Stress_Class` (remplace les labels textuels par des entiers).
    """
    if "Stress_Class" not in df.columns:
        raise KeyError("No 'Stress_Class' column found. Expected 'Stress_Class'.")

    mapping = {
        "Low_Stress": 0,
        "Moderate_Stress": 1,
        "High_Stress": 2,
    }
    df["Stress_Class"] = df["Stress_Class"].map(mapping)
    return df


def split_features_target(df):
    """Séparation X et y"""
    # Drop identifier and target columns from features
    drop_cols = [c for c in ("Crab_ID", "Stress_Class") if c in df.columns]
    X = df.drop(columns=drop_cols)

    if "Stress_Class" not in df.columns:
        raise KeyError("Target column 'Stress_Class' not found. Did you run encode_target?")

    y = df["Stress_Class"]
    # If the target column contains textual labels, map them to numeric codes
    # so downstream sklearn estimators receive numeric targets.
    if not pd.api.types.is_numeric_dtype(y):
        mapping = {
            "Low_Stress": 0,
            "Moderate_Stress": 1,
            "High_Stress": 2,
        }
        y = y.map(mapping)

    return X, y


def scale_data(X_train, X_test):
    """Normalisation des données"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled
