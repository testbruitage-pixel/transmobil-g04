"""Les trois familles de modèles quantiles (EF1.2 à EF1.4 — rôle A)."""

from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix

from transmobil.quantile.postprocess import (
    TARGET_QUANTILES,
    compute_crossing_rate,
    fix_quantile_crossing,
    quantile_col_name,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, tau: float) -> float:
    """Calcule la perte pinball moyenne pour un niveau de quantile tau (Annexe A)."""
    diff = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def mean_pinball_loss(
    y_true: np.ndarray,
    preds_df: pd.DataFrame,
    quantiles: list[float] = TARGET_QUANTILES,
) -> float:
    """Calcule la perte pinball moyenne sur l'ensemble des 7 quantiles."""
    losses = [pinball_loss(y_true, preds_df[quantile_col_name(q)].to_numpy(), q) for q in quantiles]
    return float(np.mean(losses))


class QuantRegModel:
    """
    EF1.2 : Régression quantile linéaire (statsmodels.QuantReg) avec
    splines sur l'heure et interactions heure x mode.
    """

    def __init__(self, quantiles: list[float] = TARGET_QUANTILES, max_iter: int = 1000):
        self.quantiles = quantiles
        self.max_iter = max_iter
        self.params: dict[float, pd.Series] = {}
        self.formula: str | None = None

    def _frozen_formula(self, df_train: pd.DataFrame) -> str:
        """Formule autonome : nœuds de spline et modalités figés sur l'entraînement.

        Équivalente à ``bs(hour, df=5, degree=3) * C(mode) + …`` (2 nœuds intérieurs aux
        quantiles 1/3 et 2/3 de l'heure), mais sans état patsy : le modèle se sérialise et la
        matrice de prédiction a toujours les mêmes colonnes.
        """
        hour = df_train["hour"].astype(float)
        knots = [round(float(k), 6) for k in np.quantile(hour, [1 / 3, 2 / 3])]
        lo, hi = float(hour.min()), float(hour.max())

        def levels(col: str) -> str:
            return repr(sorted(df_train[col].astype(str).unique().tolist()))

        return (
            f"bs(hour, knots={knots}, degree=3, lower_bound={lo}, upper_bound={hi}) "
            f"* C(mode, levels={levels('mode')}) + distance_km + n_stops + "
            f"C(weather, levels={levels('weather')}) + C(event, levels={levels('event')}) + "
            "traffic_missing + driver_experience_y + vehicle_age_y"
        )

    def _build_design_matrix(self, df_raw: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        if fit:
            self.formula = self._frozen_formula(df_raw)
        if self.formula is None:
            raise RuntimeError("appeler fit() avant predict()")
        data = df_raw.assign(hour=df_raw["hour"].clip(*self._hour_bounds()))
        return dmatrix(self.formula, data=data, return_type="dataframe")

    def _hour_bounds(self) -> tuple[float, float]:
        assert self.formula is not None
        lo = float(self.formula.split("lower_bound=")[1].split(",")[0])
        hi = float(self.formula.split("upper_bound=")[1].split(")")[0])
        return lo, hi

    def fit(self, df_train: pd.DataFrame, y_train: pd.Series) -> "QuantRegModel":
        X_design = self._build_design_matrix(df_train, fit=True)
        y_arr = np.asarray(y_train, dtype=float)

        for q in self.quantiles:
            res = sm.QuantReg(y_arr, X_design).fit(q=q, max_iter=self.max_iter)
            self.params[q] = res.params  # seuls les coefficients sont conservés (modèle léger)
        return self

    def predict(
        self,
        df_eval: pd.DataFrame,
        fix_crossing: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, float]]:
        X_design = self._build_design_matrix(df_eval, fit=False)
        raw_preds = {}
        for q in self.quantiles:
            raw_preds[quantile_col_name(q)] = X_design.to_numpy() @ self.params[q].to_numpy()

        df_preds = pd.DataFrame(raw_preds, index=df_eval.index)
        rate_before = compute_crossing_rate(df_preds, self.quantiles)

        if fix_crossing:
            df_preds = fix_quantile_crossing(df_preds, self.quantiles, method="chernozhukov")
        rate_after = compute_crossing_rate(df_preds, self.quantiles)

        stats = {
            "crossing_rate_before": rate_before,
            "crossing_rate_after": rate_after,
        }
        return df_preds, stats


class LightGBMQuantileModel:
    """
    EF1.3 : Gradient boosting quantile (LightGBM, objective='quantile'),
    un modèle par quantile, optimisé par validation temporelle via Optuna (>= 30 essais).
    """

    def __init__(self, quantiles: list[float] = TARGET_QUANTILES, random_state: int = 42):
        self.quantiles = quantiles
        self.random_state = random_state
        self.best_params: dict[str, Any] = {}
        self.models: dict[float, lgb.LGBMRegressor] = {}

    def tune_hyperparameters(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        n_trials: int = 30,
    ) -> dict[str, Any]:
        """Optimise les hyperparamètres sur q50 par validation temporelle (Optuna >= 30 essais).

        ``X_val`` doit être une période *postérieure* à ``X_train`` mais *interne* à l'entraînement
        (juillet pour un apprentissage sur janvier–juin) : le mois de validation officiel
        (septembre) ne doit jamais servir à choisir les hyperparamètres.
        """
        if n_trials < 30:
            raise ValueError("Le cahier des charges impose au moins 30 essais Optuna (n_trials >= 30).")

        def objective(trial: optuna.Trial) -> float:
            params = {
                "objective": "quantile",
                "alpha": 0.50,
                "n_estimators": trial.suggest_int("n_estimators", 150, 600),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 150),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "random_state": self.random_state,
                "verbose": -1,
                "n_jobs": -1,
            }
            model = lgb.LGBMRegressor(**params)
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            return pinball_loss(y_val.to_numpy(), preds, tau=0.50)

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
        )
        study.optimize(objective, n_trials=n_trials)
        self.best_params = study.best_params
        return self.best_params

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "LightGBMQuantileModel":
        base_params = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 50,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": self.random_state,
            "verbose": -1,
            "n_jobs": -1,
        }
        base_params.update(self.best_params)

        for q in self.quantiles:
            model = lgb.LGBMRegressor(objective="quantile", alpha=q, **base_params)
            model.fit(X_train, y_train)
            self.models[q] = model
        return self

    def predict(
        self,
        X_eval: pd.DataFrame,
        fix_crossing: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, float]]:
        raw_preds = {quantile_col_name(q): self.models[q].predict(X_eval) for q in self.quantiles}
        df_preds = pd.DataFrame(raw_preds, index=X_eval.index)
        rate_before = compute_crossing_rate(df_preds, self.quantiles)

        if fix_crossing:
            df_preds = fix_quantile_crossing(df_preds, self.quantiles, method="chernozhukov")
        rate_after = compute_crossing_rate(df_preds, self.quantiles)

        stats = {
            "crossing_rate_before": rate_before,
            "crossing_rate_after": rate_after,
        }
        return df_preds, stats


class QRFQuantileModel:
    """
    EF1.4 : Troisième modèle — Quantile Regression Forest (QRF).
    """

    def __init__(
        self,
        quantiles: list[float] = TARGET_QUANTILES,
        n_estimators: int = 150,
        min_samples_leaf: int = 20,
        random_state: int = 42,
    ):
        # Import paresseux : la bibliothèque compilée peut être bloquée sur certains postes
        # (contrôle d'application Windows) sans empêcher le reste du projet de fonctionner.
        from quantile_forest import RandomForestQuantileRegressor

        self.quantiles = quantiles
        self.model = RandomForestQuantileRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1,
        )

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "QRFQuantileModel":
        self.model.fit(X_train.to_numpy(), y_train.to_numpy())
        return self

    def predict(
        self,
        X_eval: pd.DataFrame,
        fix_crossing: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, float]]:
        raw_arr = self.model.predict(X_eval.to_numpy(), quantiles=self.quantiles)
        col_names = [quantile_col_name(q) for q in self.quantiles]
        df_preds = pd.DataFrame(raw_arr, columns=col_names, index=X_eval.index)

        rate_before = compute_crossing_rate(df_preds, self.quantiles)
        if fix_crossing:
            df_preds = fix_quantile_crossing(df_preds, self.quantiles, method="sort")
        rate_after = compute_crossing_rate(df_preds, self.quantiles)

        stats = {
            "crossing_rate_before": rate_before,
            "crossing_rate_after": rate_after,
        }
        return df_preds, stats
