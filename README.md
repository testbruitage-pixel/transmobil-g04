# TransMobil SA — durées de trajet en intervalles fiables (binôme G04)

Remplacer « 35 min » par « entre 28 et 52 min, avec 90 % de confiance » — et tenir la promesse :
sur 100 trajets réels, au moins 90 arrivent dans l'intervalle annoncé, y compris en heure de
pointe, sous la pluie et quand le réseau change. Le tout interrogeable en français par un agent
LLM qui **n'invente jamais un chiffre**.

## Rôles (déclarés au sprint 0)

| Rôle | Étudiant | Périmètre |
| --- | --- | --- |
| **A — Modélisation et service** | Yaye Dienaba SENE | données et simulateur, features, 3 modèles quantiles, croisement, API FastAPI, base de données, Docker, rejeu, onglet Couverture |
| **B — Calibration et agent** | Juanito TRESOR | baselines, métriques, split conformal, CQR, Mondrian, ACI, validité, MAPIE, agent LLM et 7 outils, fournisseurs, 40 scénarios, onglet Assistant |

Revue croisée : B a relu la partie A lors de la fusion (`docs/revue_croisee_partie_A.md`,
22 constats corrigés) ; A relit la partie conforme de B. Toute PR est approuvée par l'autre ;
aucun commit direct sur `main`.

## Architecture

```
                 ┌──────────── pipeline hors ligne ────────────┐
data/raw ─► make data ─► make train (A) ─► make calibrate (B) ─► make evaluate ─► metrics.json
            Pandera        QuantReg · LightGBM · QRF   CQR Mondrian + ACI    figures, rapports
                 └─────────────────────────────────────────────┘
                                   │ artefacts
                 ┌──────────── service en ligne ───────────────┐
usager ─► tableau de bord ─► agent LLM (7 outils) ─► API FastAPI ─► modèle + calibration
                                                       │   ▲
                                              SQLite : prédictions, retours ─► ACI par segment
```

| Dossier | Contenu | Rôle |
| --- | --- | --- |
| `src/transmobil/data/` | nettoyage, validation Pandera, features, découpage temporel, simulateur de stress et de dérive | A |
| `src/transmobil/quantile/` | QuantReg, LightGBM + Optuna, QRF, croisement, service des modèles, `predictions.csv` ; `baseline.py` (B) | A (+ B) |
| `src/transmobil/conformal/` | split, CQR, Mondrian, ACI, validité, MAPIE, localisée, service de calibration | B |
| `src/transmobil/metrics/` | couverture, largeur, Winkler, pinball, couverture glissante, `metrics.json` | B |
| `src/transmobil/agent/` | outils, schémas, fournisseurs, boucle, garde-fous, traces, évaluation | B |
| `src/transmobil/api/` | API FastAPI, base de données, rejeu | A |
| `dashboard/` | onglet Assistant (B), onglet Couverture (A) | A + B |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -e ".[dashboard,models,compare,dev]"
cp .env.example .env                                     # puis renseigner GEMINI_API_KEY (ou ANTHROPIC_API_KEY)
ollama pull qwen2.5:3b                                   # modèle local de l'agent (EF3.4)
```

Les données brutes sont dans `data/raw/` (contenu de `transmobil_dataset.zip`).

## Commandes

| Commande | Effet |
| --- | --- |
| `make data` | nettoyage + validation → `data/processed/`, flux simulé des mois 10–12 |
| `make train` | QuantReg, LightGBM (Optuna 30 essais, réglé sur juillet), QRF → `artifacts/` |
| `make calibrate` | CQR Mondrian + ACI sur le meilleur modèle → `artifacts/conformal/service.pkl` |
| `make evaluate` | métriques, figures `docs/figures/`, `metrics.json` |
| `make agent-eval` | 40 scénarios sur Gemini (API) et Qwen (Ollama) |
| `make api` / `make dashboard` / `make serve` | API sur :8000, tableau de bord sur :8501 |
| `make replay` | rejeu des mois 10–12 dans `/predict` et `/feedback` (API lancée) |
| `make test` / `make lint` | pytest + couverture ; ruff + mypy |
| `docker compose up` | API + tableau de bord, sans GPU |

`make data train calibrate evaluate` reproduit `metrics.json`. Sans `make` (Windows) :
`python -m transmobil.data.dataset`, `python -m transmobil.quantile.train`,
`python -m transmobil.conformal.pipeline all`, `python -m transmobil.api.replay --local`,
`streamlit run dashboard/app.py`. Le 18 décembre : `python -m transmobil.quantile.predict_test`.

## Résultats (validation de septembre et flux simulé octobre–décembre)

| Modèle quantile | Pinball moyenne (sept.) | Croisement avant → après |
| --- | --- | --- |
| QuantReg (splines × mode) | 2,625 | 4,9 % → 0 |
| **LightGBM** (Optuna, 30 essais) | **2,187** | 7,6 % → 0 |
| QRF | 2,294 | 0 → 0 |

| Intervalle à 90 % | Couverture | Largeur (min) | Winkler |
| --- | --- | --- | --- |
| Naïf ± 1,645 σ | 0,936 | 67,9 | 108,8 |
| Split conformal | 0,899 | 30,0 | 69,4 |
| CQR (LightGBM) | 0,899 | 27,6 | 47,5 |
| CQR Mondrian | 0,899 — pire segment **0,886** | 27,6 | 47,5 |
| ACI γ = 0,005, mois 10–12 avec dérive | 0,900 — min. glissant 7 j **0,883** (0,771 sans ACI) | 31,4 | 54,3 |

MAPIE : écart de couverture 0,0 point. Validité : 100 tirages conformes à Beta(901, 100).
Agent : 0 chiffre inventé livré ; tableau complet dans `docs/evaluation_agent.md`.

## Documentation

* `docs/rapport_partie_B.md` — méthodes (formules), résultats, analyse des échecs, limites (B)
* `docs/revue_croisee_partie_A.md` — revue croisée de la partie A et corrections
* `docs/contrat_integration_A_B.md` — interfaces entre les deux rôles
* `docs/fiches/` — fiches de lecture · `docs/contrats/` — schémas des outils et OpenAPI
* `docs/evaluation_agent.md` — exactitude des appels d'outils par modèle
* `notebooks/01_eda_nettoyage.ipynb` — analyse exploratoire (A)

## Assistants IA

Conformément au cahier des charges, l'usage d'assistants IA de code est déclaré dans le rapport.
