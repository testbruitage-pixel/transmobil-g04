# Journal de sprint — partie B (Juanito TRESOR)

Contribution du rôle B aux revues de sprint communes (`docs/sprints/S*.md`). Format imposé :
fait, pas fait, obstacle, décision.

## S0 — Cadrage (7–8 déc.)

* **Fait** : T02 fiche de lecture ACI (`docs/fiches/`) ; T04 schémas JSON des 7 outils validés
  par Pydantic, contrat OpenAPI exporté (`docs/contrats/`) ; part de T01 : `pyproject.toml`,
  configuration ruff/mypy/pytest, workflow CI.
* **Décision** : contrat d'échange fichier `artifacts/quantile/<modèle>_<partie>.parquet` avec A,
  pour que la calibration ne dépende pas du calendrier de livraison des modèles.

## S1 — Données et métriques (9–11 déc.)

* **Fait** : T08 baselines (moyenne ligne × tranche, ± 1,645 σ) dans `metrics.json` ; T09 module
  de métriques avec 16 tests calculés à la main (couverture, largeur, Winkler, pinball,
  croisement, couverture par segment, couverture glissante).
* **Obstacle** : modèles d'A pas encore disponibles.
* **Décision** : modèle quantile de référence de B (quantiles conditionnels empiriques) comme
  substitut explicitement étiqueté ; basculement automatique dès la livraison d'A.

## S2 — Modèles quantiles et CQR (12–15 déc.)

* **Fait** : T14 split conformal et CQR maison, couverture validation 0,896 (cible 0,88–0,92) ;
  T15 boucle d'agent, `resolve_stop`, `predict_trip`, 3 dialogues de bout en bout testés.
* **Décision** : garde-fou d'ancrage numérique dans la boucle (réécriture puis synthèse sûre)
  plutôt qu'une simple consigne : la pénalité « chiffre inventé » ne doit pas dépendre du modèle.

## S3 — Mondrian, ACI, outils (16–18 déc.)

* **Fait** : T16 Mondrian avec agglomération ascendante (pire segment 0,733 → 0,869) ; T17 ACI
  par segment, grille de 5 γ, γ = 0,005 retenu (minimum glissant 0,886 sous dérive contre 0,743) ;
  T18 100 tirages contre Beta(901, 100) (KS p = 0,17) et MAPIE (écart 0,0 point) ; T19 cinq
  outils restants, erreurs, ambiguïtés, appels parallèles, tous couverts par des tests.
* **Pas fait** : écart entre segments < 3 points (5,5 points) — cause : un seul jour de forte
  pluie en calibration (analyse dans le rapport).
* **Décision** : bonus CQR localisée et itinéraires avec correspondance (Bonferroni).

## S4 — Intégration et rendu (19–21 déc.)

* **Fait** : T23 abstraction fournisseur (Claude API, Qwen local via Ollama), 40 scénarios dont
  10 pièges, évaluateur automatique ; T25 onglet chat du tableau de bord ; garde-fous contre les
  identifiants d'arrêt devinés et les références de prédiction inventées (révélés par Qwen).
* **Obstacle** : Qwen 2.5 3B sur CPU (≈ 1 à 3 min par scénario, sélection d'outils faible).
* **À faire avec A** : brancher `ChatService` sur `POST /chat`, `ConformalService` sur
  `/predict` et `/feedback`, régénérer `metrics.json` sur ses modèles, revue croisée des PR.
