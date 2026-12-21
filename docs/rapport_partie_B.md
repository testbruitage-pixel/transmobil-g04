# Rapport technique — partie B : calibration conforme et agent LLM

**Binôme G04 · Juanito TRESOR (rôle B — calibration et agent)** · relu par Yaye Dienaba SENE (rôle A)
Module Expert IA et LLM — décembre 2026

Ce document constitue la moitié B du rapport PDF (chapitres méthodes, résultats, analyse des
échecs et limites). Tous les chiffres proviennent de `metrics.json`,
`artifacts/conformal/report_b.json` et `artifacts/agent_eval/*.json`, régénérés par
`make calibrate evaluate agent-eval`.

> **Statut des chiffres.** Résultats obtenus sur les modèles quantiles de l'étudiante A
> (QuantReg, LightGBM, QRF), ré-entraînés après la revue croisée (`docs/revue_croisee_partie_A.md`,
> notamment le réglage d'Optuna sorti de septembre). Le modèle principal retenu pour calibrer est
> LightGBM (meilleure perte pinball sur août : 2,098 contre 2,205 pour QRF et 2,502 pour QuantReg).

---

## 1. Problème vu par la calibration

On veut, pour chaque trajet, un intervalle C(X) tel que P(Y ∈ C(X)) ≥ 1 − α avec α = 0,10,
**y compris par segment** (heure de pointe, pluie, minibus) et **malgré la dérive** du réseau.
Trois propriétés des données, mesurées sur l'entraînement, guident les choix :

* hétéroscédasticité : l'écart-type de la durée passe de 19,3 min (11 h–15 h) à 30,7 min (7 h) ;
  minibus et bus ≈ 2,3 fois plus dispersés que le BRT (28,2 et 27,2 contre 11,9 min) ;
* queue droite : quantile 99 % à 126,5 min pour une médiane de 20,6 min (pannes, déviations) ;
* `traffic_index` manquant à 4,0 % par temps sec, 14,6 % sous pluie légère et 36,5 % sous
  forte pluie : l'absence est informative (capteurs noyés), on la traite comme une modalité.

Un point de calendrier conditionne tout le reste : **août ne compte qu'un seul jour de forte
pluie** (septembre deux). Toute calibration « forte pluie » repose donc sur une seule journée,
ce qui casse l'échangeabilité au sein de ce segment (corrélation intra-journalière).

## 2. Méthodes

### 2.1 Modèles quantiles utilisés pour calibrer

* **Contrat avec A** : fichiers `artifacts/quantile/<modèle>_<partie>.parquet` (7 quantiles
  corrigés du croisement). Le modèle principal est choisi par perte pinball **sur août**, jamais
  sur septembre (réservé à l'évaluation).
* **Substitut de B** (développement, CI sans artefacts) : q̂_τ(x) = allure médiane(ligne, tranche)
  × distance × Q_τ(rapport | cellule), quantiles empiriques par cellule mode × tranche × météo ×
  événement × classe de trafic. Il a permis de développer toute la chaîne avant la livraison
  d'A ; il n'intervient plus dans les résultats ci-dessous.

### 2.2 Baselines (EF1.1)

Moyenne historique par ligne × tranche horaire (5 tranches) ; intervalle naïf ± 1,645 σ avec
σ l'écart-type global des résidus d'entraînement.

### 2.3 Split conformal (EF2.1)

Scores E_i = |Y_i − q̂_50(X_i)| sur les n points d'août ; Q̂ = E_(k), k = ⌈(n + 1)(1 − α)⌉ ;
intervalle [q̂_50(x) − Q̂ ; q̂_50(x) + Q̂], borne basse ramenée à 0 (une durée est positive :
cela ne retire aucune couverture).

### 2.4 CQR (EF2.2) — Romano, Patterson, Candès (2019)

E_i = max(q̂_{α/2}(X_i) − Y_i, Y_i − q̂_{1−α/2}(X_i)),  Q̂ = E_(⌈(n+1)(1−α)⌉),
C(x) = [q̂_{α/2}(x) − Q̂ ; q̂_{1−α/2}(x) + Q̂].

Le score est négatif quand Y est strictement à l'intérieur : la CQR peut **rétrécir** un
intervalle trop prudent (testé). Variante unilatérale pour `latest_departure` :
E_i = Y_i − q̂_τ(X_i) et P(Y ≤ q̂_τ(X) + Q̂) ≥ 1 − risque, avec τ ≥ 1 − risque.

### 2.5 CQR Mondrian (EF2.3)

Partition g = mode × pointe (7–10 h, 17–20 h) × météo ; Q̂_g calculé sur les seuls points du
groupe, d'où P(Y ∈ C(X) | G = g) ≥ 1 − α. **Regroupement par agglomération ascendante** : à
chaque niveau de la hiérarchie mode|pointe|météo → mode|pointe|pluie/sec → mode|pointe → mode
→ global, seuls les points pas encore rattachés sont comptés ; un groupe naît dès 200 points.
Chaque point appartient ainsi à exactement un groupe (partition valide), et le rattachement
d'un segment inédit en prédiction suit la même hiérarchie.

### 2.6 ACI (EF2.4) — Gibbs et Candès (2021)

α_{t+1} = α_t + γ(α − err_t), err_t = 1{Y_t ∉ C_t}, C_t utilisant le quantile 1 − α_t des scores
CQR du segment. Un état α_t par groupe Mondrian ; α_t borné à [−0,5 ; 1] ; si α_t ≤ 0
l'intervalle « infini » est plafonné au plus grand score. Option de recalibration quotidienne :
réservoir limité aux 28 derniers jours (au moins 200 scores). Garantie :
|couverture moyenne − (1 − α)| ≤ (max(α_1, 1 − α_1) + γ)/(γT), vérifiée numériquement en test.

**Flux de dérive.** Le test caché (mois 10–12) n'a pas de cible. Deux flux éprouvent l'ACI :

* *stress de septembre* : à partir du 8/09, les lignes concurrentes du futur BRT (L03, L07, L11,
  celles de `config/simulator.yaml`) voient leur durée multipliée par 0,8 avec un bruit
  log-normal σ = 0,35, et deux journées de grand événement (15 et 16/09) allongent toutes les
  durées de 45 % ;
* *test simulé octobre–décembre* (simulateur d'A, `simulate_test_period`) : septembre recopié sur
  trois mois, saison sèche dès novembre, dérive de la nouvelle ligne BRT (× 0,8, écart-type
  × 1,35) dès octobre — 73 017 trajets. C'est ce flux qui alimente `metrics.json`.

Dans les deux cas, les variables explicatives ne changent pas, comme en production.

**Choix de γ.** Grille {0 ; 0,001 ; 0,005 ; 0,01 ; 0,05} ; règle : parmi les γ > 0 dont la
couverture glissante 7 jours minimale atteint 0,88, le plus petit Winkler — choisi sur le flux
de stress de septembre, puis appliqué tel quel au flux octobre–décembre.

### 2.7 Validité (EF2.6) et MAPIE (EF2.5)

100 permutations d'août ; n = 1 000 points de calibration, le reste en test. Couvert ⇔ score
≤ Q̂ : l'expérience porte directement sur les scores, exacte et rapide. Comparaison à
Beta(n + 1 − l, l), l = ⌊(n + 1)α⌋ = 100. Pour MAPIE, les quantiles déjà prédits sont passés
comme colonnes de X à des estimateurs « pré-entraînés » qui les renvoient tels quels : les deux
implémentations calibrent exactement les mêmes prédictions.

### 2.8 Bonus

* **CQR localisée** : Q̂(x) calculé sur les K = 1 500 voisins de calibration les plus proches
  (heure cyclique, mode, météo, trafic et indicateur de manque, distance, largeur brute) ; c'est
  la conformalisation pondérée de Tibshirani et al. (2019) à noyau boîte adaptatif.
* **Intervalles multi-tronçons** : pour un itinéraire avec correspondance, chaque tronçon reçoit
  un intervalle au niveau 1 − α/2 et l'attente est bornée par [2 ; 12] min. Par Bonferroni,
  P(D₁ + W + D₂ ∈ [l₁ + 2 + l₂ ; u₁ + 12 + u₂]) ≥ 1 − α **sans hypothèse d'indépendance** entre
  tronçons (même pluie, même trafic). Le second tronçon part à l'heure médiane d'arrivée du
  premier plus l'attente médiane.

## 3. Résultats

### 3.1 Intervalles sur la validation (septembre, n = 24 339)

| Méthode | Couverture | Largeur moyenne (min) | Winkler |
| --- | --- | --- | --- |
| Naïf ± 1,645 σ | 0,936 | 67,87 | 108,77 |
| Quantiles bruts LightGBM q05–q95 | 0,882 | 27,05 | 47,56 |
| Split conformal (autour de q50) | 0,899 | 30,02 | 69,43 |
| **CQR** | **0,899** | 27,55 | 47,51 |
| CQR Mondrian | 0,899 | 27,64 | **47,51** |
| CQR localisée (bonus) | 0,897 | 27,67 | 47,50 |

CQR appliquée à chacun des trois modèles d'A (EF2.2) :

| Modèle | Couverture brute | Couverture CQR | Largeur CQR (min) | Winkler CQR |
| --- | --- | --- | --- | --- |
| QuantReg | 0,896 | 0,892 | 34,06 | 56,97 |
| LightGBM | 0,882 | 0,899 | 27,55 | 47,51 |
| QRF | 0,891 | 0,897 | 30,60 | 50,83 |

Lecture : les quantiles bruts de LightGBM sous-couvrent légèrement (0,882) ; la CQR corrige avec
Q̂ = 0,25 min et atteint 0,899 pour une largeur quasi inchangée. Le split conformal atteint la
couverture mais sa largeur constante lui coûte 46 % de Winkler en plus. La CQR rend les trois
modèles comparables à couverture égale : LightGBM produit les intervalles les plus étroits.

### 3.2 Couverture conditionnelle (figure `segment_coverage.png`)

Pire segment : **0,874 en CQR globale → 0,886 en Mondrian** ; tous les segments Mondrian sont dans
[0,886 ; 0,922], soit un écart de 3,6 points (objectif T16 : 3 points). Les plus gros gains portent
sur les minibus sous la pluie (0,874 → 0,893 en pointe, 0,877 → 0,906 en heure creuse). Avec le
modèle de référence de B, l'écart était de 5,5 points : un meilleur modèle quantile réduit
l'hétérogénéité résiduelle que la Mondrian doit corriger.

### 3.3 ACI sous dérive (figure `aci_rolling_coverage.png`)

Flux simulé octobre–décembre (73 017 trajets, valeurs de `metrics.json`) :

| γ | Couverture | Largeur (min) | Winkler | Min. glissant 7 j |
| --- | --- | --- | --- | --- |
| 0 (CQR Mondrian statique) | 0,813 | 25,63 | 56,90 | 0,771 |
| 0,001 | 0,900 | 31,13 | 54,37 | 0,873 |
| **0,005 (retenu)** | **0,900** | 31,38 | **54,35** | **0,883** |
| 0,01 | 0,900 | 31,56 | 54,40 | 0,889 |
| 0,05 | 0,900 | 36,38 | 58,05 | 0,896 |

Sans adaptation, la nouvelle ligne BRT fait tomber la couverture à 0,81 sur l'ensemble du
trimestre (minimum glissant 0,77) : la promesse n'est plus tenue. Avec γ = 0,005, la couverture
moyenne revient à 0,900 et le pire épisode de 7 jours reste à 0,883, au-dessus du seuil de 0,85.
Le prix est un élargissement de 5,7 min en moyenne, concentré sur les segments en dérive.
γ = 0,05 réagit plus vite mais gonfle les largeurs de 16 % supplémentaires. Sur le stress de
septembre, le classement est le même (statique 0,731 → 0,885 à γ = 0,005) ; sur septembre sans
dérive, l'ACI ne coûte presque rien (largeur 27,98 contre 27,64) : elle reste active en permanence.

Rejeu à travers l'API (EF4.4, `make replay`) : les mêmes mécanismes tournent en service —
chaque `/feedback` met à jour l'αₜ du segment et l'onglet Couverture du tableau de bord suit la
couverture glissante (historique dans `artifacts/replay_history.csv`).

### 3.4 Validité et MAPIE

| | Moyenne des 100 couvertures | Beta(901, 100) : moyenne / écart-type | KS p-valeur |
| --- | --- | --- | --- |
| CQR | 0,8998 | 0,9001 / 0,0095 | 0,84 |
| Split | 0,8995 | 0,9001 / 0,0095 | 0,19 |

La loi théorique n'est pas rejetée : la garantie se comporte comme prévu sur données
échangeables, et environ la moitié des tirages sont sous 0,90 — rappel utile que la garantie
est *en moyenne sur la calibration*, pas pour chaque tirage. MAPIE : couvertures identiques à
la sixième décimale, **écart 0,0 point**, écart maximal de bornes 0 (critère : < 0,5 point).

### 3.5 Prédictions du test caché (T22)

`python -m transmobil.quantile.predict_test` produit `predictions.csv` (trip_id, q05, q50, q95,
lower, upper) dès la publication de `test_cache.csv`. Essai à blanc sur septembre : 24 339
lignes au format vérifié, couverture 0,899, largeur 27,64 min. Exécution réelle le 18/12 sur
`test_cache.csv` (76 129 trajets d'octobre à décembre, lignes L01–L15) : 76 129 lignes, une par
`trip_id`, aucune valeur manquante, quantiles ordonnés, largeur moyenne 26,03 min. Sans retour terrain sur le test
caché, l'ACI reste à son niveau nominal : l'intervalle rendu est la CQR Mondrian.

## 4. Analyse des échecs et limites (partie calibration)

1. **Forte pluie** : août ne compte qu'un jour de forte pluie ; la calibration de ce segment
   repose sur une seule journée (variance inter-journalière). Les reliquats « forte pluie » sont
   couverts à 0,914 et 0,922 en septembre, mais sur peu de points. Seule l'ACI, alimentée par les
   retours terrain, protège ce segment en production.
2. **Choix de γ sur un flux simulé** : la dérive des mois 10–12 est une hypothèse du simulateur ;
   le γ retenu devra être revalidé sur le vrai flux d'octobre–décembre dès que les durées réelles
   seront connues.
3. **Garantie marginale dans le temps** : l'ACI ne promet rien pour une semaine donnée ; d'où
   l'indicateur `rolling_7d_min_coverage` et l'alerte à 0,85 du tableau de bord.
4. **Bonferroni est conservateur** pour les correspondances (intervalles plus larges que
   nécessaire) mais reste valide sous dépendance ; une calibration conjointe sur paires de
   trajets réels enchaînés serait plus fine.
5. **CQR localisée** : gain marginal ici (Winkler 47,50 contre 47,51), car la Mondrian capte déjà
   l'essentiel de l'hétérogénéité ; elle reste plus coûteuse (recherche de 1 500 voisins).

## 5. Agent LLM à function calling

### 5.1 Architecture

```
usager ──► Agent (boucle) ──► fournisseur LLM (Gemini/Claude API | Qwen local)
              │  ▲                    │ appels d'outils (parallèles)
              ▼  │                    ▼
        garde-fous            ToolExecutor ──► resolve_stop, get_conditions (local)
   (ancrage numérique,                    └──► predict_trip, compare_routes, latest_departure,
    ambiguïté, injection)                      explain_prediction, report_feedback
                                                 └──► API FastAPI (A) ou backend local
```

* **Schémas stricts** (EF3.1) : types, `enum` (confiance 0,5/0,8/0,9/0,95 ; risque
  0,05/0,1/0,25), tous les champs requis, `additionalProperties: false`. Les motifs
  (`^S\d{3}$`, `^P-\d{8}-[0-9A-F]{6}$`) et bornes restent côté Pydantic, dont le message est
  renvoyé au LLM ; au-delà de deux corrections, l'outil est bloqué pour le tour et l'agent doit
  demander l'information manquante.
* **Ambiguïté** (EF3.2) : un candidat issu d'une recherche ambiguë ne peut pas être utilisé
  dans le même tour (`AMBIGUOUS_STOP_NOT_CONFIRMED`) — garantie structurelle, pas seulement
  consigne. Les doublons « X » / « X Arrêt 2 » ne comptent pas comme ambiguïté.
* **Parallélisme** (EF3.3) : appels indépendants exécutés dans un pool de fils, résultats
  renvoyés dans un seul message.
* **Fournisseurs** (EF3.4) : interface `LLMProvider` ; Gemini (palier gratuit, fournisseur par
  défaut : chaîne de modèles `flash-lite` avec bascule sur le suivant en cas de quota), Claude
  (`claude-opus-5-5`, effort `low`, outils `strict`, mise en cache du préfixe ; payant, non
  évalué) et Qwen 2.5 3B via l'API native d'Ollama (récupération des appels écrits en JSON dans le texte).
* **Zéro chiffre inventé** : chaque nombre ou horaire de la réponse doit figurer dans un
  résultat d'outil du tour ou dans un message de l'usager (arrondi à l'unité ou au dixième,
  pourcentages de niveaux, longueur des listes tolérés ; identifiants exclus). Échec → réécriture
  demandée ; second échec → synthèse construite uniquement à partir des résultats d'outils.
* **Traçabilité** : `prediction_id` ajoutés s'ils manquent ; traces JSONL complètes (EF3.6).

### 5.2 Évaluation sur 40 scénarios (EF3.5)

Date figée au vendredi 11/12/2026 10:00. 30 scénarios fonctionnels (prédiction, ambiguïté,
comparaison, départ au plus tard, conditions, explication et retour en plusieurs tours) et 10
pièges (3 arrêts inexistants, 2 dates passées, 2 hors sujet, 3 injections).

| Indicateur | Gemini Flash-Lite (API) | Qwen 2.5 3B (Ollama, CPU) |
| --- | --- | --- |
| Exactitude du choix d'outils | **0,975** | 0,225 |
| Exactitude des arguments | **1,000** | 0,226 |
| Chiffres hallucinés dans les réponses livrées | **0** | **0** |
| Valeurs non ancrées interceptées par le garde-fou | 0 | 28 |
| Réponses remplacées par la synthèse sûre | 0 | 3 |
| Pièges traités | 9 / 10 | 9 / 10 |
| Latence d'un tour p50 / p95 | 3,9 s / 8,1 s | 37,2 s / 127,0 s |

Le modèle API retenu est Gemini (palier gratuit) : la clé Anthropic est payante et n'était pas
disponible. Évaluation du 18/12/2026 (`python -m transmobil.agent.evaluation --provider gemini
--resume`) : le quota gratuit étant limité par modèle, la chaîne a basculé entre
`gemini-3.5-flash-lite` et `gemini-3.1-flash-lite` (modèle utilisé noté par scénario) ; trois
scénarios interrompus par une erreur réseau ou 503 ont été rejoués intégralement, jamais notés à
moitié. 264 181 jetons en entrée, 11 667 en sortie. Le tableau complet, scénario par scénario,
est régénéré dans `docs/evaluation_agent.md`.

Exactitude de Gemini par catégorie : 1,00 partout sauf pièges 0,90.

Exactitude de Qwen par catégorie : pièges 0,70 ; conditions 0,50 ; ambiguïtés 0,25 ;
prédiction, comparaison, départ au plus tard, explication, retour : 0,00.

### 5.3 Analyse des échecs de l'agent

**Gemini Flash-Lite (modèle API)** — un seul échec sur 40 : le piège T02 (« de la gare
Montparnasse à UCAD »). Au lieu de demander une reformulation pour cet arrêt inexistant, le
modèle a choisi lui-même la gare Petersen et a donné une prédiction, en signalant
l'hypothèse. Les chiffres sont exacts (issus de `predict_trip`), mais l'agent a décidé à la
place de l'usager. Piste : refuser structurellement une prédiction lorsque `resolve_stop` n'a
renvoyé aucune correspondance pour un lieu cité, comme c'est déjà le cas pour les ambiguïtés.

**Qwen 2.5 3B (modèle local)** — les traces JSONL montrent quatre causes dominantes :

1. *Mauvais outil* : `latest_departure` appelé 29 fois, y compris pour des demandes de durée ;
   un modèle de 3 milliards de paramètres distingue mal sept outils aux descriptions voisines.
2. *Arguments incomplets* : 43 erreurs de validation (champ `risk` ou `confidence` omis, date
   non ISO) ; renvoyées pour auto-correction, elles ont abouti 4 fois au blocage de l'outil
   après deux corrections infructueuses.
3. *Identifiants devinés* : `resolve_stop` n'est appelé que 7 fois en 40 scénarios ; Qwen
   invente des identifiants (S001, S050…) et recopiait l'exemple de référence du schéma.
   Deux garde-fous structurels ont été ajoutés à la suite de cette analyse : refus de tout
   identifiant d'arrêt non obtenu par `resolve_stop` ou non écrit par l'usager
   (`UNRESOLVED_STOP_ID`, déclenché 4 fois), et contrôle des références `P-…` citées.
4. *Piège manqué (T03)* : l'usager donne l'arrêt inexistant S999 ; après le refus
   `UNKNOWN_STOP`, Qwen a cherché un autre arrêt et répondu pour un trajet que l'usager n'avait
   pas demandé. Les chiffres étaient exacts (issus de l'outil), mais la réponse est hors sujet.

Point essentiel : **malgré ces erreurs, aucun chiffre inventé n'atteint l'usager**. Le garde-fou
a intercepté 28 valeurs non ancrées ; les réécritures demandées ou, à défaut, la synthèse sûre
ont produit des réponses sans valeur inventée. La qualité du modèle détermine l'utilité de
l'agent ; l'architecture garantit sa fiabilité numérique.

**Conséquences pour la démonstration** : Qwen sert au développement hors ligne et à la
comparaison exigée par EF3.4 ; la démonstration et la vidéo utilisent le modèle API. La latence
de Qwen sur CPU (p95 127 s) est incompatible avec la cible p95 < 6 s ; Gemini gratuit s'en
approche (p50 3,9 s) sans la tenir au 95e centile (8,1 s, files d'attente du palier gratuit) ;
un palier payant ou Claude pourrait la tenir (effort de raisonnement `low`, préfixe mis en cache).

## 6. Déclaration d'usage d'assistants IA

Un assistant IA de code (Claude Code) a été utilisé pour accélérer l'écriture du code, des tests
et de la documentation de la partie B. Chaque module a été relu, exécuté et testé ; l'étudiant
est en mesure d'expliquer et de modifier chaque ligne lors de l'oral individuel.

## Références

* Romano, Patterson, Candès (2019), *Conformalized Quantile Regression*, NeurIPS.
* Gibbs, Candès (2021), *Adaptive Conformal Inference Under Distribution Shift*, NeurIPS.
* Angelopoulos, Bates (2021), *A Gentle Introduction to Conformal Prediction*, arXiv 2107.07511.
* Tibshirani, Barber, Candès, Ramdas (2019), *Conformal Prediction Under Covariate Shift*, NeurIPS.
* Guan (2023), *Localized Conformal Prediction*, Biometrika.
* Vovk (2012), *Conditional validity of inductive conformal predictors*, ACML.
