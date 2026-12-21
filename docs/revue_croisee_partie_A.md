# Revue croisée de la partie A (T26)

**Relecteur : Juanito TRESOR (rôle B) · Code relu : Yaye Dienaba SENE (rôle A) · 11 décembre 2026**

Le cahier des charges demande que B relise et teste les modèles quantiles de A. Cette revue
porte sur l'ensemble de la livraison d'A (données, modèles, API, rejeu, tableau de bord,
Docker) au moment de la fusion des deux moitiés. Chaque point indique la gravité, la
conséquence observable et la correction appliquée. Le code original d'A est conservé pour
comparaison dans `artifacts/quantile_a_original/` (non versionné).

Gravité : **critique** (résultat faux ou pénalité au barème), **majeure** (fonctionnalité
cassée), **mineure** (robustesse, lisibilité).

## Données et simulateur (`src/transmobil/data/`)

| # | Gravité | Constat | Conséquence | Correction |
| --- | --- | --- | --- | --- |
| A1 | majeure | Le nettoyage n'existait que dans le notebook, avec un chemin absolu propre au Mac d'A (`/Users/mac/Desktop/…`). | `make data` impossible ; aucune reproductibilité. | Nettoyage extrait dans `dataset.clean_trips` et `build_processed` ; `python -m transmobil.data.dataset` produit `data/processed/`. |
| A2 | critique | Le nettoyage passait `line_id`, `origin_stop`, `dest_stop` en minuscules, mais pas `stops.csv` ni les séquences de `lines.csv`. | Clés incohérentes entre fichiers ; l'agent (identifiants `S032`, `L08`) et le modèle ne parlaient plus des mêmes arrêts (catégories inconnues ignorées en silence par le one-hot). | Les identifiants gardent leur casse d'origine (majuscules). |
| A3 | critique | Météo et événements acceptés sous deux orthographes (`forte pluie` / `forte_pluie`, `marché` / `marche`). L'API et le scénario `pluie_extreme` produisaient les variantes absentes des données. | Les trajets « forte pluie » envoyés à l'API étaient vus par le modèle comme une modalité inconnue : la pluie n'était plus prise en compte. | Codes canoniques uniques ; les variantes accentuées sont acceptées en entrée puis normalisées (`normalize_categories`). |
| A4 | majeure | `temporal_drift.affected_lines: ["l03", "l07", "l11"]` ne correspondait à aucune ligne, et ce paramètre n'était utilisé nulle part. | Aucune dérive simulée pour les mois 10–12. | Lignes `L03`, `L07`, `L11` ; nouvelle fonction `simulate_drift` (durée × 0,8, écart-type × 1,35) et `simulate_test_period` (flux octobre–décembre). |
| A5 | mineure | Chemins relatifs au répertoire courant (`config/…`, `artifacts/`, `./transmobil.db`). | Échec selon l'endroit d'où l'on lance les commandes (tests, Docker). | Chemins résolus depuis la racine du projet. |

## Modèles quantiles (`src/transmobil/quantile/`)

| # | Gravité | Constat | Conséquence | Correction |
| --- | --- | --- | --- | --- |
| A6 | critique | Optuna choisissait les hyperparamètres de LightGBM sur **septembre** (validation officielle), puis la perte pinball était rapportée sur ce même mois. | Score optimiste (fuite de sélection) ; septembre ne mesure plus la généralisation. | Validation temporelle **interne** : apprentissage janvier–juin, réglage sur juillet ; septembre reste réservé à l'évaluation (`TUNING_MONTH = 7`, testé). |
| A7 | majeure | `QuantRegModel` n'était pas sérialisable (l'objet `design_info` de patsy refuse le pickle) et le script ne le sauvegardait pas ; les objets résultats de statsmodels embarquaient aussi toute la matrice d'entraînement. | Le modèle linéaire était inutilisable par l'API et par la calibration. | Formule figée (nœuds de spline et modalités fixés à l'entraînement, résultats identiques) ; seuls les coefficients sont conservés (6 Ko). |
| A8 | majeure | `quantile_forest` était importé au niveau du module. | Sur un poste où la bibliothèque compilée est bloquée (ce poste Windows), **tout le paquet** devenait inimportable et les tests d'A ne se lançaient même pas. | Import paresseux dans `QRFQuantileModel` ; l'entraînement continue sans QRF et le test QRF est ignoré proprement. |
| A9 | majeure | Seules les prédictions LightGBM étaient exportées, dans un format propre (`calib_preds.parquet`). | La CQR ne pouvait pas être comparée entre modèles (EF2.2 l'exige « sur chaque modèle d'EF1 »). | Export au contrat commun `artifacts/quantile/<modèle>_<partie>.parquet` pour QuantReg, LightGBM et QRF ; `metrics.json` mis à jour automatiquement. |

Vérifié sans correction : perte pinball, taux de croisement, réarrangement de Chernozhukov
(identité sur des quantiles déjà monotones, taux nul après correction), un modèle par quantile.

## API (`src/transmobil/api/`)

| # | Gravité | Constat | Conséquence | Correction |
| --- | --- | --- | --- | --- |
| A10 | critique | L'intervalle n'était pas conforme : marge fixe de 4,5 min codée en dur, multipliée par un facteur heuristique `(1 − αₜ)/(1 − α)`, avec un αₜ global unique. | Aucune garantie de couverture ; le mot « ACI » ne correspondait pas à l'algorithme de Gibbs et Candès. | `/predict` utilise le `ConformalService` de B : CQR Mondrian + ACI par segment, quantile conforme recalculé à chaque αₜ. |
| A11 | critique | Sans modèle chargé, `/predict` renvoyait des durées calculées par une formule inventée. | Chiffres sans fondement présentés comme des prédictions (pénalité possible en démonstration). | Réponse 503 `MODELS_NOT_LOADED` ; aucune valeur n'est fabriquée. |
| A12 | critique | `/explain` reconstruisait le trajet avec `n_stops = 10`, `distance_km = 8.0` et des valeurs par défaut pour le chauffeur et le véhicule. | L'explication SHAP portait sur un autre trajet que celui prédit ; facteurs illisibles (une colonne one-hot par facteur). | Variables réelles stockées en base (`features_json`) ; SHAP regroupé par variable d'origine (« Ligne (L01) », « Météo (sec) »). |
| A13 | majeure | `/chat` importait un module inexistant (`src.agent.engine`). | Route toujours en erreur silencieuse. | Branchée sur l'agent de B (`ChatService`) ; les prédictions de l'agent sont enregistrées en base pour `/feedback` et `/coverage`. |
| A14 | majeure | Motifs Pydantic `^(sec|pluie légère|forte pluie)$` refusant les codes du jeu de données. | Le script de rejeu, qui envoie les valeurs des données, recevait des erreurs 422. | Validateurs qui normalisent les deux écritures. |
| A15 | mineure | Identifiants `PRED_…` incompatibles avec le contrat de l'agent (`P-AAAAMMJJ-XXXXXX`). | Les références citées par l'agent n'étaient pas acceptées par ses outils. | Format commun. |
| A16 | mineure | `/coverage` déclenchait une alerte dès un seul retour, par segment mode × météo. | Alertes statistiquement non significatives. | Segments Mondrian, alerte à partir de 100 retours (risque de fausse alerte ≈ 5 % au lieu de ≈ 20 % avec 30), niveau 0,90 uniquement. |

## Rejeu, tableau de bord, Docker

| # | Gravité | Constat | Conséquence | Correction |
| --- | --- | --- | --- | --- |
| A17 | majeure | Le rejeu simulait la dérive avec le scénario `pluie_extreme` (météo invalide, cf. A3) sur 14 jours × 25 trajets. | Aucune dérive réseau, et trop peu de données pour voir l'ACI réagir. | Flux octobre–décembre de `simulate_test_period`, 92 jours × 120 trajets, option `--local` (API dans le processus). |
| A18 | critique | L'onglet supervision affichait des **valeurs de démonstration codées en dur** comme si elles étaient réelles (couverture 90,4 %, largeur 18,2 min, alerte minibus 81,4 %, intervalles d'exemple). | Chiffres inventés montrés au jury. | Onglet réécrit sur données réelles (API en direct, sinon flux évalué par `make evaluate`) ; sans données, la page explique comment les produire. |
| A19 | majeure | Le `Dockerfile` copiait un `pyproject.toml` inexistant ; les données n'étaient pas copiées ; `OLLAMA_BASE_URL=http://docker.internal` est une adresse invalide ; `.env` était obligatoire. | `docker compose up` échouait à la construction. | Image corrigée (dépendances déclarées dans `pyproject.toml`), Ollama joint via `host.docker.internal:11434`, `.env` facultatif, tableau de bord branché sur l'API. |
| A20 | mineure | Le `README.md` d'A était celui du jeu de données. | Pas de rôles, pas de commandes. | README du projet (rôles, installation, commandes). |

## Notebook d'analyse exploratoire

| # | Gravité | Constat | Conséquence | Correction |
| --- | --- | --- | --- | --- |
| A21 | mineure | Chemin absolu du Mac d'A ; nettoyage dupliqué dans le notebook (identifiants mis en minuscules, cf. A2). | Notebook non exécutable ailleurs ; tables exportées incohérentes avec `stops.csv`. | Chemins relatifs au dépôt ; le notebook appelle `clean_trips` (même code que `make data`) ; exécuté de bout en bout. |
| A22 | mineure | Indicateur de queue droite : « durée ≥ 2 × médiane de la ligne » = 18,7 % des trajets, alors que le sujet annonce 1 à 2 % de pannes. | Le ratio mélange des trajets courts et longs d'une même ligne : il mesure la longueur du trajet, pas la panne. | À reformuler dans le rapport : sur l'**allure** (min/km) rapportée à la médiane ligne × heure, 3,2 % des trajets sont à ≥ 2× et **1,65 %** à ≥ 2,5×, cohérent avec 1 à 2 % de pannes (durée × 2 à × 4). Analyse laissée à A. |

## Tests d'A

* Deux assertions étaient fausses pour une méthode conforme : `lower ≤ q05` (la CQR peut
  **resserrer** l'intervalle quand le modèle est trop prudent) et une alerte attendue sur un
  seul retour. Elles ont été remplacées par les propriétés correctes.
* Ajouts : normalisation des catégories, casse des identifiants, dérive sur les bonnes lignes,
  réglage d'Optuna hors septembre, API sans modèle (503), routes de l'agent, chat bout en bout.

## Bilan chiffré après correction

Voir `metrics.json` et `docs/rapport_partie_B.md` (régénérés avec les modèles d'A ré-entraînés).
