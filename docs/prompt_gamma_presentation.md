Crée une présentation professionnelle en français de 16 diapositives pour la soutenance d'un projet universitaire (module « Expert IA et LLM »). Public : jury d'enseignants en data science. Durée de l'oral : environ 15 minutes.

CONSIGNES DE STYLE
- Style sobre et professionnel, fond clair, une couleur d'accent bleu foncé, pas d'emoji.
- Peu de texte par diapositive : titres courts, 3 à 5 puces maximum, phrases brèves.
- Règle importante : chaque terme technique est suivi d'une explication simple entre parenthèses la première fois qu'il apparaît, par exemple « CQR (méthode qui transforme une prévision en fourchette garantie) ».
- Mettre les chiffres clés en grand (format « chiffre + légende »).
- Utiliser des tableaux simples pour les comparaisons, et des schémas en blocs pour les architectures.
- Ajouter des notes d'orateur courtes sous chaque diapositive.
- Ne pas inventer de chiffres : utiliser uniquement ceux donnés ci-dessous.

CONTENU, DIAPOSITIVE PAR DIAPOSITIVE

1. Titre
« TransMobil SA : des durées de trajet annoncées en intervalles fiables »
Sous-titre : Prédiction conforme et agent LLM pour les transports de Dakar (BRT, bus, minibus Tata).
Binôme G04 : Yaye Dienaba SENE (rôle A, modélisation et service) et Juanito TRESOR (rôle B, calibration et agent). Décembre 2026.

2. Le problème
- Aujourd'hui, l'usager lit « 35 min » : un seul chiffre, souvent faux en heure de pointe ou sous la pluie.
- Objectif : annoncer « entre 28 et 52 min, avec 90 % de confiance » et tenir cette promesse.
- Tenir la promesse = sur 100 trajets réels, au moins 90 arrivent dans la fourchette annoncée, y compris par segment (pointe, pluie, minibus) et quand le réseau change.
- Le tout interrogeable en français par un assistant qui n'invente jamais un chiffre.

3. Les données
- Trajets réels de janvier à septembre ; test caché d'octobre à décembre.
- Hétéroscédasticité (la dispersion des durées change selon le contexte) : écart-type de 19,3 min entre 11 h et 15 h contre 30,7 min à 7 h ; minibus et bus environ 2,3 fois plus dispersés que le BRT.
- Queue droite (rares trajets très longs : pannes, déviations) : 1 % des trajets dépassent 126,5 min pour une médiane de 20,6 min.
- Indice de trafic manquant à 36,5 % sous forte pluie contre 4 % par temps sec : l'absence est elle-même une information (capteurs noyés).
- Point faible : août ne compte qu'un seul jour de forte pluie.

4. Architecture générale (schéma en blocs)
Chaîne hors ligne : données nettoyées et validées (Pandera, contrôle automatique du format des données) → 3 modèles quantiles (partie A) → calibration conforme (partie B) → métriques.
Service en ligne : usager → tableau de bord → agent LLM (7 outils) → API FastAPI (serveur web qui répond aux demandes de prédiction) → modèle + calibration → base SQLite (petite base de données locale) des prédictions et des retours terrain, qui alimente la recalibration.

5. Étape 1 : les modèles quantiles (partie A)
- Régression quantile (modèle qui prédit plusieurs niveaux de durée : rapide, médiane, lente) plutôt qu'une moyenne.
- Trois modèles comparés : QuantReg (régression linéaire quantile), LightGBM (arbres de décision boostés, rapides et précis), QRF (forêt aléatoire quantile).
- Perte pinball (erreur adaptée aux quantiles, plus elle est basse mieux c'est) sur août : LightGBM 2,098, QRF 2,205, QuantReg 2,502. LightGBM est retenu.
- Croisement des quantiles (quand le quantile 5 % dépasse le quantile 95 %, ce qui est absurde) corrigé : taux ramené à 0.
- Hyperparamètres réglés avec Optuna (outil de recherche automatique des meilleurs réglages) sur juillet, pour ne jamais toucher le mois d'évaluation.

6. Étape 2 : la prédiction conforme (partie B)
- Problème : les quantiles bruts de LightGBM ne couvrent que 88,2 % au lieu de 90 %.
- Prédiction conforme (méthode statistique qui ajuste une fourchette à partir des erreurs passées, avec une garantie mathématique de couverture).
- CQR (Conformalized Quantile Regression, régression quantile conformalisée : on mesure de combien les vrais trajets d'août sortent des quantiles, puis on élargit ou rétrécit la fourchette d'autant).
- Garantie : sur des données comparables, au moins 90 % des trajets tombent dans l'intervalle.

7. Résultats sur septembre (24 339 trajets)
Tableau :
| Méthode | Couverture | Largeur moyenne | Winkler |
| Intervalle naïf (± 1,645 écart-type) | 0,936 | 67,9 min | 108,8 |
| Quantiles bruts LightGBM | 0,882 | 27,1 min | 47,6 |
| Split conformal | 0,899 | 30,0 min | 69,4 |
| CQR | 0,899 | 27,6 min | 47,5 |
Légende : couverture (part des trajets réels dans la fourchette, cible 0,90) ; Winkler (score qui récompense les fourchettes étroites et pénalise les trajets qui en sortent, plus bas = meilleur).
Message : la CQR atteint la cible avec des fourchettes 2,5 fois plus étroites que l'intervalle naïf.

8. Étape 3 : être juste pour chaque segment (CQR Mondrian)
- CQR Mondrian (une calibration séparée par groupe : mode × heure de pointe × météo).
- Les petits groupes (moins de 200 trajets) sont regroupés avec leur voisin le plus proche.
- Pire segment : 0,874 avec la CQR globale → 0,886 avec la Mondrian.
- Gains les plus nets : minibus sous la pluie (0,874 → 0,893 en pointe, 0,877 → 0,906 en heure creuse).
- Tous les segments entre 0,886 et 0,922.

9. Étape 4 : résister aux changements du réseau (ACI)
- Dérive (le comportement réel change après l'entraînement) : une nouvelle ligne BRT modifie les durées à partir d'octobre.
- ACI (Adaptive Conformal Inference, calibration adaptative : chaque durée réelle signalée corrige automatiquement la largeur des fourchettes suivantes du segment).
- Paramètre γ (gamma, vitesse de réaction de l'adaptation) choisi égal à 0,005.
Chiffres clés sur le flux simulé d'octobre à décembre (73 017 trajets) :
- Sans adaptation : couverture 0,813, pire semaine 0,771. La promesse n'est plus tenue.
- Avec ACI : couverture 0,900, pire semaine 0,883 (au-dessus du seuil d'alerte de 0,85).
- Coût : fourchettes élargies de 5,7 min en moyenne, surtout sur les lignes en dérive.

10. Preuves de validité
- 100 tirages aléatoires de la calibration : couverture moyenne 0,8998, conforme à la loi théorique Beta (loi de probabilité prévue par la théorie ; test de Kolmogorov-Smirnov, test qui compare deux distributions, p-valeur 0,84 : aucun écart détecté).
- Comparaison avec MAPIE (bibliothèque de référence de prédiction conforme) : résultats identiques, écart de 0,0 point.
- Bonus : CQR localisée (fourchette calculée à partir des 1 500 trajets les plus semblables) et intervalles avec correspondance, valides grâce à la correction de Bonferroni (on partage le risque de 10 % entre les deux trajets, sans supposer qu'ils sont indépendants).

11. L'agent LLM (assistant voyageurs)
- LLM (grand modèle de langage, comme ChatGPT) avec function calling (le modèle ne calcule rien lui-même : il appelle des outils du projet qui calculent).
- 7 outils : trouver un arrêt, conditions météo et trafic, prédire un trajet, comparer des itinéraires, heure de départ au plus tard, expliquer une prédiction, signaler la durée réelle.
- Schémas stricts (format imposé des paramètres de chaque outil) et appels parallèles (plusieurs outils interrogés en même temps).
- Fournisseurs interchangeables : Gemini via API en priorité (rapide), Claude via API en secours, Qwen 2.5 en local sur l'ordinateur via Ollama (logiciel qui fait tourner un LLM hors ligne).

12. Les garde-fous : zéro chiffre inventé
- Ancrage numérique (chaque nombre de la réponse doit provenir d'un outil ou du message de l'usager) : sinon la réponse est réécrite, puis remplacée par une synthèse sûre.
- Ambiguïté : si « Liberté 6 » correspond à plusieurs arrêts, l'agent doit demander lequel avant de prédire.
- Identifiants d'arrêt inventés refusés, dates passées et demandes hors sujet refusées, résistance aux injections de prompt (messages piégés qui tentent de détourner l'assistant).
- Traçabilité : chaque prédiction a une référence (P-…) et chaque échange est journalisé.

13. Évaluation de l'agent (40 scénarios)
- 30 scénarios fonctionnels et 10 pièges (arrêts inexistants, dates passées, hors sujet, injections).
- Modèle local Qwen 2.5 3B (petit modèle de 3 milliards de paramètres) : bon choix d'outil dans 22,5 % des cas seulement, latence médiane 37 s, pièges déjoués 9 sur 10.
- Résultat clé : 0 chiffre inventé livré à l'usager ; le garde-fou a intercepté 28 valeurs non justifiées.
- Message : la qualité du modèle détermine l'utilité de l'agent ; l'architecture garantit sa fiabilité.
- Le modèle API (Gemini) est utilisé pour la démonstration : réponses en quelques secondes.

14. Démonstration
- Tableau de bord Streamlit (outil Python pour créer des interfaces web) avec deux onglets.
- Onglet Assistant : « Combien de temps de Sicap Liberté 6 à Petersen en BRT demain à 8 h ? », puis « Je dois arriver avant 9 h avec 95 % de certitude, je pars quand au plus tard ? ».
- Onglet Couverture : rejeu de 90 jours, couverture glissante sur 7 jours autour de 0,90, alerte si elle passe sous 0,85.

15. Limites et suite
- Forte pluie : calibration fondée sur un seul jour d'août ; seule l'ACI protège ce segment en production.
- γ choisi sur un flux simulé : à revalider sur les vraies durées d'octobre à décembre.
- Garantie « en moyenne » : rien n'est promis pour une semaine donnée, d'où l'alerte à 0,85.
- Bonferroni prudent pour les correspondances : fourchettes un peu trop larges.
- Travail en binôme : revue croisée de la partie A (22 corrections : fuite de données dans le réglage d'Optuna, identifiants incohérents, intervalle de l'API non conforme, Docker cassé).

16. Conclusion
- Une promesse chiffrée et tenue : 90 % de couverture, par segment et sous dérive.
- Des fourchettes 2,5 fois plus étroites qu'une méthode naïve.
- Un assistant en français qui n'invente aucun chiffre.
- Merci, questions ?
