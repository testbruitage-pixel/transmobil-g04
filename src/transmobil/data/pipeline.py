from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from transmobil.data.dataset import DEFAULT_CONFIG, load_config


class DataLeakageError(ValueError):
    """Exception levée si une variable de fuite (ex. arrival_ts) est détectée."""


FORBIDDEN_COLUMNS = {"arrival_ts", "actual_arrival", "end_ts"}

NUMERIC_FEATURES = [
    "n_stops",
    "distance_km",
    "hour",
    "hour_sin",
    "hour_cos",
    "dayofweek",
    "is_weekend",
    "is_peak_hour",
    "traffic_index",
    "traffic_missing",
    "driver_experience_y",
    "vehicle_age_y",
]

CATEGORICAL_FEATURES = [
    "line_id",
    "mode",
    "origin_stop",
    "dest_stop",
    "weather",
    "event",
    "mode_peak_interaction",
]


def check_no_leakage(df: pd.DataFrame) -> None:
    """Vérifie qu'aucune colonne interdite (fuite de cible) n'est présente."""
    leaked = FORBIDDEN_COLUMNS.intersection(df.columns)
    if leaked:
        raise DataLeakageError(f"Fuite de données détectée ! Colonnes interdites présentes : {sorted(leaked)}")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construit les variables explicatives à partir des données brutes/nettoyées.
    Échoue immédiatement si `arrival_ts` est présent.
    """
    check_no_leakage(df)

    feat = df.copy()
    feat["departure_ts"] = pd.to_datetime(feat["departure_ts"], errors="raise")

    # Variables temporelles
    feat["month"] = feat["departure_ts"].dt.month
    feat["hour"] = feat["departure_ts"].dt.hour
    feat["dayofweek"] = feat["departure_ts"].dt.dayofweek
    feat["is_weekend"] = (feat["dayofweek"] >= 5).astype(int)
    feat["is_peak_hour"] = feat["hour"].isin([7, 8, 9, 17, 18, 19]).astype(int)

    # Encodage cyclique de l'heure (capture la périodicité 23h -> 00h)
    feat["hour_sin"] = np.sin(2.0 * np.pi * feat["hour"] / 24.0)
    feat["hour_cos"] = np.cos(2.0 * np.pi * feat["hour"] / 24.0)

    # Interaction explicitement demandée (heure de pointe x mode)
    feat["mode_peak_interaction"] = feat["mode"].astype(str) + "_" + feat["is_peak_hour"].astype(str)

    # Indicateur binaire de capteur en panne (MNAR)
    feat["traffic_missing"] = feat["traffic_index"].isna().astype(int)

    return feat


def temporal_split(
    df: pd.DataFrame,
    config_path: str | Path = DEFAULT_CONFIG,
) -> dict[str, pd.DataFrame]:
    """
    Découpage temporel strict et obligatoire (jamais aléatoire) :
    - train : mois 1 à 7
    - calib : mois 8 (calibration conforme)
    - val   : mois 9 (validation)
    - test  : mois 10 à 12 (test avec dérive)
    """
    check_no_leakage(df)
    cfg = load_config(config_path)
    split_cfg = cfg["temporal_split"]

    df_sorted = df.copy()
    df_sorted["departure_ts"] = pd.to_datetime(df_sorted["departure_ts"])
    df_sorted = df_sorted.sort_values("departure_ts").reset_index(drop=True)
    months = df_sorted["departure_ts"].dt.month

    splits = {
        "train": df_sorted[months.isin(split_cfg["train_months"])].reset_index(drop=True),
        "calib": df_sorted[months.isin(split_cfg["calibration_months"])].reset_index(drop=True),
        "val": df_sorted[months.isin(split_cfg["validation_months"])].reset_index(drop=True),
        "test": df_sorted[months.isin(split_cfg["test_months"])].reset_index(drop=True),
    }

    # Vérification stricte de non-chevauchement temporel entre train, calib et val
    if not splits["train"].empty and not splits["calib"].empty:
        assert splits["train"]["departure_ts"].max() < splits["calib"]["departure_ts"].min(), (
            "Chevauchement temporel détecté entre train et calibration !"
        )
    if not splits["calib"].empty and not splits["val"].empty:
        assert splits["calib"]["departure_ts"].max() < splits["val"]["departure_ts"].min(), (
            "Chevauchement temporel détecté entre calibration et validation !"
        )

    return splits


def get_feature_preprocessor() -> ColumnTransformer:
    """
    Préprocesseur scikit-learn ajusté uniquement sur le jeu d'entraînement :
    - Imputation médiane + standardisation pour les variables numériques
    - OneHotEncoder pour les variables catégorielles
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="inconnu")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def prepare_datasets(
    df: pd.DataFrame,
    config_path: str | Path = DEFAULT_CONFIG,
) -> tuple[dict[str, tuple[pd.DataFrame, pd.Series | None]], ColumnTransformer]:
    """
    Pipeline complet : vérifie l'absence de fuite, crée les features, découpe dans le temps
    et ajuste le préprocesseur uniquement sur `train`.
    """
    df_feat = build_features(df)
    splits = temporal_split(df_feat, config_path=config_path)

    preprocessor = get_feature_preprocessor()
    train_df = splits["train"]

    if train_df.empty:
        raise ValueError("Le jeu d'entraînement (mois 1-7) est vide.")

    # Fit strictement sur train uniquement
    preprocessor.fit(train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])

    prepared: dict[str, tuple[pd.DataFrame, pd.Series | None]] = {}
    feature_names = list(preprocessor.get_feature_names_out())

    for split_name, split_df in splits.items():
        if split_df.empty:
            prepared[split_name] = (pd.DataFrame(columns=feature_names), None)
            continue

        X_trans = preprocessor.transform(split_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
        X_df = pd.DataFrame(X_trans, columns=feature_names, index=split_df.index)
        y_ser = split_df["duration_min"] if "duration_min" in split_df.columns else None
        prepared[split_name] = (X_df, y_ser)

    return prepared, preprocessor
