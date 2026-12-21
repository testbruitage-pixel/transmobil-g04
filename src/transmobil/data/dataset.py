"""Chargement, validation Pandera, nettoyage et scénarios de stress (T03, T05 — rôle A).

python -m transmobil.data.dataset      # make data : data/raw -> data/processed
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandera.pandas as pa
import yaml
from pandera.pandas import Check, Column, DataFrameSchema

from transmobil import PROJECT_ROOT

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "simulator.yaml"
WEATHER_VALUES = ["sec", "pluie_legere", "forte_pluie"]
EVENT_VALUES = ["aucun", "marche", "match", "fete_religieuse"]
# Libellés accentués ou avec espace acceptés en entrée (API, saisie humaine), ramenés au code canonique.
WEATHER_ALIASES = {"pluie légère": "pluie_legere", "pluie legere": "pluie_legere", "forte pluie": "forte_pluie"}
EVENT_ALIASES = {"marché": "marche", "fête religieuse": "fete_religieuse", "fete religieuse": "fete_religieuse"}


def load_config(config_path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Charge la configuration YAML du simulateur (chemin relatif résolu depuis la racine du projet)."""
    path = Path(config_path)
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Fichier de configuration introuvable : {path.resolve()}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(relative: str | Path) -> Path:
    path = Path(relative)
    return path if path.is_absolute() else PROJECT_ROOT / path


def normalize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Ramène météo et événement à leurs codes canoniques (ceux du jeu de données)."""
    out = df.copy()
    if "weather" in out.columns:
        out["weather"] = out["weather"].astype(str).str.strip().str.lower().replace(WEATHER_ALIASES)
    if "event" in out.columns:
        out["event"] = out["event"].astype(str).str.strip().str.lower().replace(EVENT_ALIASES)
    return out


# Schéma Pandera obligatoire pour valider les données d'entrée (T05)
TRIPS_SCHEMA = DataFrameSchema(
    columns={
        "trip_id": Column(str, nullable=False, unique=True),
        "line_id": Column(str, nullable=False),
        "mode": Column(
            str,
            nullable=False,
            checks=Check.isin(["bus", "brt", "minibus"]),
        ),
        "origin_stop": Column(str, nullable=False),
        "dest_stop": Column(str, nullable=False),
        "n_stops": Column(int, nullable=False, checks=Check.ge(1)),
        "distance_km": Column(float, nullable=False, checks=Check.gt(0.0)),
        "departure_ts": Column(pa.DateTime, nullable=False),
        "weather": Column(
            str,
            nullable=False,
            checks=Check.isin(WEATHER_VALUES),
        ),
        "event": Column(
            str,
            nullable=False,
            checks=Check.isin(EVENT_VALUES),
        ),
        "traffic_index": Column(
            float,
            nullable=True,  # 5 à 10 % de valeurs manquantes (capteurs en panne)
            checks=Check.in_range(0.0, 1.0),
        ),
        "driver_experience_y": Column(float, nullable=False, checks=Check.ge(0.0)),
        "vehicle_age_y": Column(float, nullable=False, checks=Check.ge(0.0)),
        "duration_min": Column(float, nullable=False, checks=Check.gt(0.0)),
    },
    checks=[
        # Garde-fou anti-fuite directement au niveau du schéma Pandera
        Check(
            lambda df: "arrival_ts" not in df.columns,
            error="FUITE DE DONNÉES : la colonne 'arrival_ts' doit être exclue.",
        )
    ],
    strict=False,  # Autorise les colonnes dérivées (month, hour, traffic_missing, etc.)
    coerce=True,
)


def validate_trips(df: pd.DataFrame) -> pd.DataFrame:
    """Valide un DataFrame de trajets contre le schéma Pandera."""
    df_checked = normalize_categories(df)
    if "departure_ts" in df_checked.columns:
        df_checked["departure_ts"] = pd.to_datetime(df_checked["departure_ts"])
    return TRIPS_SCHEMA.validate(df_checked, lazy=True)


def clean_trips(trips: pd.DataFrame) -> pd.DataFrame:
    """Nettoyage des trajets (extrait du notebook EDA pour être reproductible par ``make data``).

    Les identifiants (ligne, arrêts) gardent leur casse d'origine : ce sont des clés vers
    ``stops.csv`` et ``lines.csv``, qui sont en majuscules.
    """
    clean = trips.drop_duplicates(subset=["trip_id"]).reset_index(drop=True).copy()
    clean["departure_ts"] = pd.to_datetime(clean["departure_ts"], errors="coerce")
    clean = clean.dropna(subset=["departure_ts", "duration_min"])
    clean = clean.drop(columns=["arrival_ts"], errors="ignore")  # anti-fuite
    for col in ["line_id", "origin_stop", "dest_stop"]:
        clean[col] = clean[col].astype(str).str.strip().str.upper()
    clean["mode"] = clean["mode"].astype(str).str.strip().str.lower()
    clean = normalize_categories(clean)
    clean = clean[(clean["duration_min"] > 0) & (clean["distance_km"] > 0)].copy()
    clean["month"] = clean["departure_ts"].dt.month
    clean["hour"] = clean["departure_ts"].dt.hour
    clean["dayofweek"] = clean["departure_ts"].dt.dayofweek
    clean["is_peak_hour"] = clean["hour"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    clean["traffic_missing"] = clean["traffic_index"].isna().astype(int)
    return clean.sort_values("departure_ts", kind="stable").reset_index(drop=True)


def build_processed(config_path: str | Path = DEFAULT_CONFIG) -> Path:
    """``make data`` : lit data/raw, nettoie, valide et écrit data/processed."""
    cfg = load_config(config_path)
    raw = project_path(cfg["data_paths"]["raw_dir"])
    parquet = raw / "transmobil_trips_2025_01_09.parquet"
    trips = pd.read_parquet(parquet) if parquet.exists() else pd.read_csv(raw / "transmobil_trips_2025_01_09.csv")
    clean = validate_trips(clean_trips(trips))
    out = project_path(cfg["data_paths"]["trips_clean"])
    out.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(out, index=False)
    for name in ("stops", "lines"):
        pd.read_csv(raw / f"{name}.csv").drop_duplicates().to_csv(
            project_path(cfg["data_paths"][f"{name}_clean"]), index=False
        )
    pd.read_csv(raw / "calendar_2025_01_09.csv").drop_duplicates().to_csv(
        project_path(cfg["data_paths"]["calendar_clean"]), index=False
    )
    return out


def load_clean_trips(config_path: str | Path = DEFAULT_CONFIG) -> pd.DataFrame:
    """Charge les trajets nettoyés (produits depuis data/raw s'ils n'existent pas) et les valide."""
    cfg = load_config(config_path)
    trips_path = project_path(cfg["data_paths"]["trips_clean"])
    if not trips_path.exists():
        build_processed(config_path)
    df = pd.read_parquet(trips_path) if trips_path.suffix == ".parquet" else pd.read_csv(trips_path)
    return validate_trips(df)


def generate_stress_scenario(
    df: pd.DataFrame,
    scenario_name: str,
    config_path: str | Path = DEFAULT_CONFIG,
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Génère un jeu de données perturbé selon l'un des 3 scénarios de stress reproductibles :
    - 'pluie_extreme'
    - 'greve_transports'
    - 'panne_majeure_axe'
    """
    cfg = load_config(config_path)
    scenarios = cfg["stress_scenarios"]

    if scenario_name not in scenarios:
        available = list(scenarios.keys())
        raise ValueError(f"Scénario inconnu '{scenario_name}'. Choix disponibles : {available}")

    params = scenarios[scenario_name]
    rng = np.random.default_rng(seed if seed is not None else cfg["random_seed"])

    df_stress = df.copy()
    if "departure_ts" in df_stress.columns:
        df_stress["departure_ts"] = pd.to_datetime(df_stress["departure_ts"])

    # Masque des trajets ciblés par le stress
    mask = pd.Series(True, index=df_stress.index)

    if "affected_modes" in params:
        mask &= df_stress["mode"].isin(params["affected_modes"])

    if "target_hours" in params:
        hours = df_stress["departure_ts"].dt.hour
        mask &= hours.isin(params["target_hours"])

    n_affected = int(mask.sum())
    if n_affected == 0:
        return df_stress

    # 1. Modification éventuelle de la météo
    if "weather_override" in params:
        df_stress.loc[mask, "weather"] = params["weather_override"]

    # 2. Perturbation de l'indice de trafic et simulation de pannes capteurs
    if "traffic_index_override" in params:
        df_stress.loc[mask, "traffic_index"] = params["traffic_index_override"]

    if "traffic_index_missing_rate" in params:
        missing_draws = rng.random(n_affected) < params["traffic_index_missing_rate"]
        idx_affected = df_stress.index[mask]
        df_stress.loc[idx_affected[missing_draws], "traffic_index"] = np.nan
        if "traffic_missing" in df_stress.columns:
            df_stress["traffic_missing"] = df_stress["traffic_index"].isna().astype(int)

    # 3. Augmentation de la durée moyenne et de la variance (bruit log-normal hétéroscédastique)
    dur_mult = params["duration_multiplier"]
    var_mult = params["variance_multiplier"]
    sigma = 0.15 * var_mult
    noise = rng.lognormal(mean=-0.5 * (sigma**2), sigma=sigma, size=n_affected)

    df_stress.loc[mask, "duration_min"] = df_stress.loc[mask, "duration_min"] * dur_mult * noise

    # 4. Injection d'incidents graves supplémentaires (queue droite épaisse x2 à x3.5)
    inc_prob = params["incident_probability"]
    incidents = rng.random(n_affected) < inc_prob
    if incidents.any():
        idx_inc = df_stress.index[mask][incidents]
        inc_mult = rng.uniform(2.0, 3.5, size=int(incidents.sum()))
        df_stress.loc[idx_inc, "duration_min"] *= inc_mult

    # Arrondi propre et validation finale Pandera
    df_stress["duration_min"] = df_stress["duration_min"].round(2)
    return validate_trips(df_stress)


def simulate_drift(df: pd.DataFrame, config_path: str | Path = DEFAULT_CONFIG, seed: int | None = None) -> pd.DataFrame:
    """Dérive annoncée pour le mois 10 (``network_properties.temporal_drift``) : une nouvelle ligne
    BRT réduit la durée des lignes concurrentes (× 0,8) et en augmente l'écart-type (× 1,35).
    Les variables explicatives ne changent pas : seul le comportement réel du réseau dérive."""
    cfg = load_config(config_path)
    drift = cfg["network_properties"]["temporal_drift"]
    rng = np.random.default_rng(seed if seed is not None else cfg["random_seed"])
    out = df.copy()
    lines = [str(x).upper() for x in drift["affected_lines"]]
    mask = out["line_id"].astype(str).str.upper().isin(lines).to_numpy()
    sigma = 0.25 * drift["variance_inflation_factor"]
    noise = rng.lognormal(mean=-0.5 * sigma**2, sigma=sigma, size=int(mask.sum()))
    drifted = out.loc[mask, "duration_min"] * drift["duration_reduction_factor"] * noise
    out.loc[mask, "duration_min"] = drifted.clip(lower=1.0)
    out["duration_min"] = out["duration_min"].round(2)
    return out


def simulate_test_period(
    september: pd.DataFrame, config_path: str | Path = DEFAULT_CONFIG, seed: int | None = None
) -> pd.DataFrame:
    """Flux simulé des mois 10 à 12 (le vrai test caché n'a pas de cible).

    Septembre est recopié sur octobre, novembre et décembre (même jour du mois) ; la saison sèche
    reprend en novembre (météo « sec », panne de capteur au taux sec) ; la dérive de la nouvelle
    ligne BRT s'applique dès octobre. Chaque copie reçoit un identifiant de trajet distinct.
    """
    cfg = load_config(config_path)
    rng = np.random.default_rng(seed if seed is not None else cfg["random_seed"])
    parts = []
    for k in (1, 2, 3):
        part = september.copy()
        part["departure_ts"] = pd.to_datetime(part["departure_ts"]) + pd.DateOffset(months=k)
        part["trip_id"] = part["trip_id"].astype(str) + f"-M{9 + k}"
        if k >= 2:
            part["weather"] = "sec"
            missing = rng.random(len(part)) < cfg["network_properties"]["sensor_failure"]["missing_rate_dry"]
            part["traffic_index"] = part["traffic_index"].where(~missing, np.nan)
        parts.append(part)
    stream = pd.concat(parts, ignore_index=True)
    stream = simulate_drift(stream, config_path, seed)
    stream["traffic_missing"] = stream["traffic_index"].isna().astype(int)
    return stream.sort_values("departure_ts", kind="stable").reset_index(drop=True)


def build_simulated_test(config_path: str | Path = DEFAULT_CONFIG) -> Path:
    from transmobil.data.pipeline import temporal_split

    september = temporal_split(load_clean_trips(config_path), config_path)["val"]
    processed = project_path(load_config(config_path)["data_paths"]["processed_dir"])
    out = processed / "test_simulated_10_12.parquet"
    simulate_test_period(september, config_path).to_parquet(out, index=False)
    return out


if __name__ == "__main__":
    print(f"Données nettoyées écrites dans {build_processed().relative_to(PROJECT_ROOT)}")
    print(f"Flux simulé des mois 10-12 écrit dans {build_simulated_test().relative_to(PROJECT_ROOT)}")
