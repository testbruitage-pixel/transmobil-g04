# Contrat d'intégration entre les rôles A et B

Ce document fixe les interfaces entre la partie de **Yaye Dienaba SENE (A — modélisation et
service)** et celle de **Juanito TRESOR (B — calibration et agent)**. Tant qu'une brique d'A
n'est pas livrée, la partie B fonctionne avec ses substituts ; dès qu'elle l'est, le
basculement est automatique et ne demande aucune modification du code de B.

## 1. Modèles quantiles (A) → calibration (B)

A dépose, pour chaque modèle `quantreg`, `lgbm`, `third` et chaque partie `calib`, `valid`,
`test`, le fichier :

```
artifacts/quantile/<modele>_<partie>.parquet
    trip_id  q05  q10  q25  q50  q75  q90  q95     # quantiles déjà corrigés du croisement (EF1.5)
```

* `make calibrate` choisit le modèle principal par **perte pinball sur la calibration** (août)
  et calibre la CQR, la Mondrian et l'ACI dessus ; la CQR est aussi calculée pour chaque modèle
  (`artifacts/conformal/report_b.json → cqr_per_model`).
* Substitut tant que ces fichiers sont absents : `transmobil.conformal.reference_model`
  (quantiles conditionnels empiriques, sans croisement), clairement identifié comme tel.
* Découpage temporel : `transmobil.data.split.temporal_split(df) -> (train, calib, valid)` est
  utilisé s'il existe, sinon la règle imposée (mois 1–7 / 8 / 9) est appliquée.
* Test simulé des mois 10–12 (simulateur d'A) : `data/processed/test_simulated_10_12.parquet`
  — s'il existe, l'ACI de `metrics.json` est évaluée sur ce flux.

## 2. Service de calibration (B) → API FastAPI (A)

```python
from transmobil.conformal.service import ConformalService

svc = ConformalService.load()                       # artifacts/conformal/service.pkl (make calibrate)
iv = svc.interval(trip_df, quantiles_row, confidence=0.90)
# iv.lower, iv.upper, iv.q50, iv.method ("cqr_mondrian_aci"), iv.segment, iv.details["qhat"]

ack = svc.feedback(segment, q05, q95, y_reel, qhat_used=qhat_stocke, ts=depart)   # POST /feedback
ub, methode = svc.upper_bound(quantiles_row, risk=0.10)                            # départ au plus tard
```

À stocker en base pour chaque prédiction (schéma SQL d'A) : `prediction_id`, `segment`,
`q05`, `q50`, `q95`, `qhat`, `lower`, `upper`, `confidence`, `method`, puis `actual` au retour.

## 3. Agent (B) → API (A) : route `POST /chat`

```python
from transmobil.agent.session import ChatService

chat = ChatService()                                 # fournisseur via TRANSMOBIL_PROVIDER

@app.post("/chat")
def post_chat(body: ChatIn) -> dict:
    return chat.handle(body.session_id, body.message)
    # {"session_id", "provider", "answer", "prediction_ids", "tool_calls", "latency_ms", "usage", ...}
```

## 4. Outils de l'agent → API (A) : architecture cible

Avec `TRANSMOBIL_API_URL` renseignée, l'agent n'accède aux modèles **que** par HTTP
(`transmobil.agent.backend.HttpBackend`) :

| Outil | Requête | Corps / réponse attendus |
| --- | --- | --- |
| `predict_trip` | `POST /trips/predict` | `{origin_stop, dest_stop, departure_ts, confidence}` → mêmes champs que `LocalBackend.predict` (`prediction_id`, `q50_min`, `lower_min`, `upper_min`, `arrival_*`, `method`, `legs`, `conditions`) |
| `report_feedback` | `POST /feedback` | `{prediction_id, actual_duration_min}` → accusé + `aci_update` |
| `explain_prediction` | `GET /predictions/{id}/explain` | 5 facteurs SHAP sur q50 (T21) |
| `compare_routes` | `POST /routes/compare` | `{origin_stop, dest_stop, departure_ts}` |
| `latest_departure` | `POST /routes/latest-departure` | `{origin_stop, dest_stop, arrival_ts, risk}` |

Erreurs métier : HTTP 4xx avec `{"detail": {"error": "PAST_DATE", "message": "…"}}` — le code
est relayé tel quel au LLM. `resolve_stop` et `get_conditions` ne touchent aucun modèle et
restent locaux à l'agent.

**État à la fusion (11/12/2026)** : contrat implémenté dans `src/transmobil/api/main.py` — l'API
instancie un moteur unique (`LocalBackend.build()` : modèle d'A + calibration de B) au démarrage,
expose ces routes et enregistre en base les prédictions de l'agent. `POST /predict` garde le
schéma « trajet complet » d'A (rejeu, centre d'appels).
