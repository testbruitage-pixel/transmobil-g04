import numpy as np
import pandas as pd

TARGET_QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def quantile_col_name(q: float) -> str:
    """Formate un quantile (ex: 0.05 -> 'q05', 0.50 -> 'q50')."""
    return f"q{round(q * 100):02d}"


def compute_crossing_rate(
    preds: np.ndarray | pd.DataFrame,
    quantiles: list[float] = TARGET_QUANTILES,
) -> float:
    """
    Calcule la proportion de lignes présentant au moins un croisement de quantiles
    (c'est-à-dire q_tau1 > q_tau2 pour tau1 < tau2).
    """
    arr = preds.to_numpy() if isinstance(preds, pd.DataFrame) else np.asarray(preds, dtype=float)
    if arr.shape[1] != len(quantiles):
        raise ValueError(f"Attendu {len(quantiles)} colonnes, reçu {arr.shape[1]}.")

    # Vérifie si une colonne de droite est strictement inférieure à celle de gauche
    has_crossing = np.any(np.diff(arr, axis=1) < -1e-9, axis=1)
    return float(np.mean(has_crossing))


def fix_quantile_crossing(
    preds: np.ndarray | pd.DataFrame,
    quantiles: list[float] = TARGET_QUANTILES,
    method: str = "chernozhukov",
) -> pd.DataFrame:
    """
    Corrige le croisement des quantiles (EF1.5) par tri ou réarrangement de Chernozhukov.
    Garantit un taux de croisement égal à 0 après correction.
    """
    col_names = [quantile_col_name(q) for q in quantiles]
    index = preds.index if isinstance(preds, pd.DataFrame) else None
    arr = preds.to_numpy().copy() if isinstance(preds, pd.DataFrame) else np.asarray(preds, dtype=float).copy()

    if method == "sort":
        sorted_arr = np.sort(arr, axis=1)
    elif method == "chernozhukov":
        # Réarrangement monotone de Chernozhukov et al. (2010) sur grille discrète :
        # évalue la fonction quantile empirique monotone associée aux prédictions brutes.
        q_arr = np.asarray(quantiles, dtype=float)
        # Poids trapézoïdaux sur [0, 1] pour intégrer l'indicatrice I(q_hat(u) <= y)
        weights = np.diff(np.concatenate([[0.0], (q_arr[:-1] + q_arr[1:]) / 2.0, [1.0]]))
        sorted_idx = np.argsort(arr, axis=1)
        sorted_vals = np.take_along_axis(arr, sorted_idx, axis=1)
        sorted_weights = np.take_along_axis(np.broadcast_to(weights, arr.shape), sorted_idx, axis=1)
        cum_weights = np.cumsum(sorted_weights, axis=1)

        rearranged = np.empty_like(arr)
        for j, tau in enumerate(q_arr):
            pos = np.argmax(cum_weights >= tau - 1e-12, axis=1)
            rearranged[:, j] = sorted_vals[np.arange(arr.shape[0]), pos]
        sorted_arr = rearranged
    else:
        raise ValueError(f"Méthode inconnue '{method}'. Utilisez 'sort' ou 'chernozhukov'.")

    return pd.DataFrame(sorted_arr, columns=col_names, index=index)
