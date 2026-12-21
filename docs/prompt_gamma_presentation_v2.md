Crée une présentation professionnelle en français de 19 diapositives pour la soutenance d'un projet universitaire (module « Expert IA et LLM »). Public : jury d'enseignants en data science. Durée de l'oral : environ 15 minutes, partagée entre les deux membres du binôme.

CONSIGNES DE STYLE
- Couleurs exactes : fond #FFFBF5 (crème), couleur principale #C2410C (terracotta), fond secondaire des cartes #F5EFE6 (sable), texte #291D18 (brun très foncé). Diapositives de titre et de conclusion sur fond #291D18 avec texte crème. Pas d'emoji.
- Peu de texte : titres courts, 3 à 5 puces maximum, phrases brèves. Chiffres clés en grand (format « chiffre + légende »).
- Chaque terme technique est suivi d'une explication simple entre parenthèses la première fois qu'il apparaît.
- En haut à droite de chaque diapositive de contenu, une petite étiquette indique qui présente : « Yaye — partie A », « Juanito — partie B » ou « Binôme ».
- Tableaux simples pour les comparaisons, schémas en blocs pour les architectures et les étapes de nettoyage.
- Notes d'orateur courtes sous chaque diapositive.
- Ne pas inventer de chiffres : utiliser uniquement ceux donnés ci-dessous.

RÉPARTITION DU BINÔME (à respecter dans les étiquettes)
- Yaye Dienaba SENE, rôle A (données, modèles et service) : dictionnaire de données, ingestion et validation Pandera, nettoyage, analyse exploratoire, variables et découpage temporel, 3 modèles quantiles, correction du croisement des quantiles, API FastAPI et base SQLite, explications SHAP, Docker et rejeu, onglet Couverture du tableau de bord, prédictions sur le test caché.
- Juanito TRESOR, rôle B (calibration et agent) : métriques et baselines, prédiction conforme (split conformal, CQR, CQR Mondrian, ACI), preuves de validité (100 tirages, MAPIE), agent LLM et ses 7 outils, garde-fous, évaluation sur 40 scénarios, onglet Chat du tableau de bord, revue croisée de la partie A.
- En commun : dépôt Git et intégration continue, Kanban, tableau de bord, rapport, soutenance.

CONTENU, DIAPOSITIVE PAR DIAPOSITIVE

1. Titre (Binôme)
« TransMobil SA : des durées de trajet annoncées en intervalles fiables »
Sous-titre : Prédiction conforme et agent LLM pour les transports de Dakar (BRT, bus, minibus Tata).
Binôme G04 : Yaye Dienaba SENE (rôle A, données, modèles et service) et Juanito TRESOR (rôle B, calibration et agent). Décembre 2026.

2. Le problème (Binôme)
- Aujourd'hui l'usager lit « 35 min » : un seul chiffre, souvent faux en heure de pointe ou sous la pluie.
- Objectif : annoncer « entre 28 et 52 min, avec 90 % de confiance » et tenir cette promesse.
- Tenir la promesse = sur 100 trajets réels, au moins 90 arrivent dans la fourchette, y compris par segment (pointe, pluie, minibus) et quand le réseau change.
- Le tout interrogeable en français par un assistant qui n'invente jamais un chiffre.

3. Qui fait quoi (Binôme)
Deux colonnes : « Yaye — partie A : données, modèles, service » et « Juanito — partie B : calibration, agent ». Reprendre la liste de la section RÉPARTITION, en 4 à 5 puces courtes par colonne. Bandeau commun : Git, Kanban de 28 tâches, tableau de bord, rapport.

4. Les données (Yaye — partie A)
- 223 871 trajets réels du 1er janvier au 30 septembre 2025, 15 colonnes : ligne, mode, arrêts de départ et d'arrivée, nombre d'arrêts, distance, heure de départ, météo, événement, indice de trafic, expérience du chauffeur, âge du véhicule, durée.
- Réseau : 15 lignes et 111 arrêts. Bus 138 217 trajets, BRT 44 010, minibus Tata 41 644.
- Fichiers annexes : arrêts, lignes et calendrier.
- Test caché d'octobre à décembre, publié le 18 décembre.

5. Le nettoyage : les étapes (Yaye — partie A)
Schéma en blocs, de gauche à droite :
1) Suppression des doublons d'identifiant de trajet.
2) Conversion des dates, suppression des trajets sans date ou sans durée.
3) Retrait de la colonne arrival_ts (heure d'arrivée) : elle révèle la réponse, c'est une fuite de données (information interdite car inconnue au moment de la prédiction).
4) Harmonisation : identifiants de lignes et d'arrêts en majuscules, modes en minuscules, libellés météo et événement ramenés à un code unique (« pluie légère » → pluie_legere).
5) Suppression des durées ou distances nulles ou négatives.
6) Validation Pandera (contrôle automatique du format : types, valeurs permises, indice de trafic entre 0 et 1, identifiants uniques, absence de arrival_ts).
Le nettoyage est reproductible en une commande (make data) et testé automatiquement.

6. Le nettoyage : les résultats (Yaye — partie A)
Grands chiffres :
- 223 871 trajets conservés sur 223 871 : aucune ligne supprimée.
- 0 doublon, 0 date illisible, 0 durée ou distance nulle ou négative, identifiants déjà cohérents.
- 1 colonne retirée : arrival_ts (fuite de données).
- 13 464 indices de trafic manquants (6,0 % des trajets) : conservés, avec un indicateur « capteur en panne » (traffic_missing), puis complétés par la médiane calculée uniquement sur les mois d'entraînement.
Message : les données brutes étaient propres ; le vrai risque n'était pas la saleté mais la fuite (arrival_ts) et les manquants non aléatoires.

7. Ce que révèlent les données (Yaye — partie A, analyse exploratoire)
- Hétéroscédasticité (la dispersion des durées change selon le contexte) : écart-type de 19,3 min entre 11 h et 15 h contre 30,7 min à 7 h ; minibus et bus environ 2,3 fois plus dispersés que le BRT.
- Queue droite (rares trajets très longs : pannes, déviations) : 1 % des trajets dépassent 126,5 min pour une médiane de 20,6 min (maximum 300 min).
- Indice de trafic manquant : 4,0 % par temps sec, 14,6 % sous pluie légère, 36,5 % sous forte pluie. L'absence est une information (capteurs noyés) : manquants non aléatoires.
- Point faible : août ne compte qu'un seul jour de forte pluie.

8. Préparation et découpage temporel (Yaye — partie A)
- Variables créées : heure, jour de la semaine, week-end, heure de pointe, encodage cyclique de l'heure (sinus et cosinus, pour que 23 h soit proche de minuit), interaction mode × heure de pointe, indicateur de trafic manquant.
- Découpage dans le temps, jamais au hasard : entraînement de janvier à juillet (174 492 trajets), calibration en août (25 040), validation en septembre (24 339), test d'octobre à décembre.
- Test automatique anti-fuite : le programme s'arrête si arrival_ts est présent.
- 3 scénarios de stress reproductibles : pluie extrême, grève des transports, panne majeure sur un axe.

9. Architecture générale (Binôme, schéma en blocs)
Chaîne hors ligne : données nettoyées et validées → 3 modèles quantiles (partie A) → calibration conforme (partie B) → métriques.
Service en ligne : usager → tableau de bord → agent LLM, 7 outils (B) → API FastAPI (serveur web qui répond aux demandes de prédiction, A) → modèle + calibration → base SQLite (petite base de données locale) des prédictions et des retours terrain, qui alimente la recalibration.

10. Les modèles quantiles (Yaye — partie A)
- Régression quantile (modèle qui prédit plusieurs niveaux de durée : rapide, médiane, lente) plutôt qu'une moyenne.
- Trois modèles : QuantReg (régression linéaire quantile), LightGBM (arbres de décision boostés), QRF (forêt aléatoire quantile).
- Perte pinball (erreur adaptée aux quantiles, plus basse = meilleure) sur août : LightGBM 2,098, QRF 2,205, QuantReg 2,502. Sur septembre : 2,187, 2,294 et 2,625. LightGBM est retenu.
- Croisement des quantiles (quand le quantile 5 % dépasse le quantile 95 %) : 7,6 % pour LightGBM et 4,9 % pour QuantReg, ramenés à 0.
- Optuna (recherche automatique des meilleurs réglages) : 30 essais sur juillet, jamais sur le mois d'évaluation.

11. La prédiction conforme (Juanito — partie B)
- Problème : les quantiles bruts de LightGBM ne couvrent que 88,2 % au lieu de 90 %.
- Prédiction conforme (méthode qui ajuste une fourchette à partir des erreurs passées, avec une garantie mathématique de couverture).
- CQR (régression quantile conformalisée : on mesure de combien les vrais trajets d'août sortent des quantiles, puis on élargit ou rétrécit la fourchette d'autant).
- Garantie : sur des données comparables, au moins 90 % des trajets tombent dans l'intervalle.

12. Résultats sur septembre, 24 339 trajets (Juanito — partie B)
| Méthode | Couverture | Largeur moyenne | Winkler |
| Intervalle naïf (± 1,645 écart-type) | 0,936 | 67,9 min | 108,8 |
| Quantiles bruts LightGBM | 0,882 | 27,1 min | 47,6 |
| Split conformal | 0,899 | 30,0 min | 69,4 |
| CQR | 0,899 | 27,6 min | 47,5 |
Légende : couverture (part des trajets dans la fourchette, cible 0,90) ; Winkler (score qui récompense les fourchettes étroites et pénalise les trajets qui en sortent, plus bas = meilleur).
Message : la CQR atteint la cible avec des fourchettes 2,5 fois plus étroites que l'intervalle naïf.

13. Une promesse par segment : CQR Mondrian (Juanito — partie B)
- Une calibration séparée par groupe : mode × heure de pointe × météo ; les groupes de moins de 200 trajets rejoignent leur voisin le plus proche.
- Pire segment : 0,874 avec la CQR globale → 0,886 avec la Mondrian.
- Gains les plus nets : minibus sous la pluie (0,874 → 0,893 en pointe, 0,877 → 0,906 en heure creuse).
- Tous les segments entre 0,886 et 0,922.

14. Résister aux changements du réseau : ACI (Juanito — partie B)
- Dérive (le comportement réel change après l'entraînement) : une nouvelle ligne BRT modifie les durées dès octobre.
- ACI (calibration adaptative : chaque durée réelle signalée corrige la largeur des fourchettes suivantes du segment), γ (vitesse de réaction) = 0,005.
- Flux simulé d'octobre à décembre, 73 017 trajets : sans adaptation, couverture 0,813 et pire semaine 0,771 ; avec ACI, couverture 0,900 et pire semaine 0,883 (au-dessus du seuil d'alerte 0,85).
- Coût : fourchettes élargies de 5,7 min en moyenne.

15. Preuves de validité (Juanito — partie B)
- 100 tirages aléatoires de la calibration : couverture moyenne 0,8998, conforme à la loi Beta prévue par la théorie (test de Kolmogorov-Smirnov, p-valeur 0,84 : aucun écart détecté).
- Comparaison avec MAPIE (bibliothèque de référence) : écart de 0,0 point.
- Bonus : CQR localisée (fourchette calculée sur les 1 500 trajets les plus semblables) et correspondances valides grâce à Bonferroni (le risque de 10 % est partagé entre les deux trajets).

16. L'agent LLM et ses garde-fous (Juanito — partie B)
- Function calling (le LLM ne calcule rien : il appelle 7 outils du projet) : trouver un arrêt, météo et trafic, prédire un trajet, comparer des itinéraires, départ au plus tard, expliquer une prédiction, signaler la durée réelle.
- Fournisseurs interchangeables : Gemini via API en priorité, Claude via API en secours, Qwen 2.5 en local via Ollama.
- Garde-fous : chaque nombre doit venir d'un outil (sinon réponse réécrite puis remplacée par une synthèse sûre) ; question en cas d'arrêt ambigu ; refus des arrêts inventés, dates passées, hors sujet et injections de prompt ; chaque prédiction a une référence P-… et chaque échange est journalisé.

17. Évaluation de l'agent sur 40 scénarios (Juanito — partie B)
- 30 scénarios fonctionnels et 10 pièges.
- Modèle local Qwen 2.5 3B : bon choix d'outil dans 22,5 % des cas, latence médiane 37 s, pièges déjoués 9 sur 10.
- Résultat clé : 0 chiffre inventé livré à l'usager ; le garde-fou a intercepté 28 valeurs non justifiées.
- Message : la qualité du modèle détermine l'utilité de l'agent ; l'architecture garantit sa fiabilité.

18. Démonstration et organisation (Binôme)
- Tableau de bord Streamlit à deux onglets : « Supervision Couverture » (Yaye : couverture glissante sur 7 jours par mode, alerte sous 0,85, intervalles par segment) et « Chat Usager & Agent LLM » (Juanito : « Combien de temps de Sicap Liberté 6 à Petersen en BRT demain à 8 h ? »).
- Kanban Trello de 28 tâches : 18 faites, 6 en cours, 2 en revue, 2 à faire au 14 décembre.
- Revue croisée de la partie A par Juanito : 22 corrections (fuite de données dans le réglage Optuna, identifiants incohérents, intervalle de l'API non conforme, Docker cassé).
Prévoir deux emplacements d'image : capture du tableau de bord et capture du Trello.

19. Limites, suite et conclusion (Binôme)
- Limites : forte pluie calibrée sur un seul jour d'août ; γ choisi sur un flux simulé ; garantie « en moyenne », d'où l'alerte à 0,85 ; Bonferroni prudent pour les correspondances.
- Suite : prédictions sur le test caché le 18 décembre.
- Conclusion en trois chiffres : 90 % de couverture tenue par segment et sous dérive ; fourchettes 2,5 fois plus étroites ; 0 chiffre inventé.
- Merci, questions ?
