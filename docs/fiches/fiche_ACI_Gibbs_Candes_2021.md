# Fiche de lecture — Adaptive Conformal Inference Under Distribution Shift

**Gibbs, I. et Candès, E. (2021).** *NeurIPS 34.* — Fiche rédigée par Juanito TRESOR (rôle B), relue par Yaye Dienaba SENE.

## Problème

La prédiction conforme garantit P(Y ∈ C(X)) ≥ 1 − α **si les données sont échangeables**. En
production, la loi change (nouvelle ligne BRT, Magal, hivernage) : les scores de calibration
d'août ne représentent plus ceux de novembre et la couverture décroche sans prévenir. Les
corrections classiques (pondération par rapport de vraisemblance, Tibshirani et al., 2019)
supposent un décalage de covariables connu ou estimable, ce qui n'est pas notre cas.

## Idée

Traiter le niveau α comme un **paramètre de contrôle** réajusté après chaque observation, comme
un régulateur en boucle fermée :

    α_{t+1} = α_t + γ (α − err_t),   err_t = 1{Y_t ∉ C_t(α_t)}

* raté → α_t baisse de γ(1 − α) → l'intervalle suivant s'élargit ;
* réussite → α_t remonte de γα → l'intervalle se resserre lentement ;
* l'intervalle C_t(α_t) utilise le quantile 1 − α_t des scores (α_t ≤ 0 : intervalle infini).

## Garantie (théorème principal)

Sans **aucune** hypothèse sur la suite (X_t, Y_t), même adversariale :

    | (1/T) Σ err_t − α | ≤ (max(α_1, 1 − α_1) + γ) / (γ T)   →  0

C'est une garantie de **fréquence d'erreur moyenne sur la durée**, pas une garantie conditionnelle
à chaque instant. Nous l'avons vérifiée numériquement (`tests/test_conformal.py::test_aci_long_run_coverage_bound`,
T = 20 000, flux de loi très différente de la calibration).

## Choix de γ (le seul hyperparamètre)

| γ | Réactivité | Stabilité des largeurs |
| --- | --- | --- |
| petit (0,001) | lente : rattrape une dérive en plusieurs jours | intervalles stables |
| moyen (0,005–0,01) | quelques centaines d'observations | bon compromis |
| grand (0,05) | immédiate | largeurs qui oscillent, intervalles inutilement larges |

Les auteurs suggèrent une grille et notent que γ doit être d'autant plus grand que la dérive
est rapide. Leur travail suivant (DtACI, 2022) agrège plusieurs γ en ligne.

## Ce que nous en retenons pour TransMobil

1. **Une instance par segment Mondrian** (mode × pointe × météo) : la correction d'un segment
   en dérive (lignes concurrentes du nouveau BRT) n'élargit pas inutilement les autres.
2. **Grille γ ∈ {0 ; 0,001 ; 0,005 ; 0,01 ; 0,05}** évaluée sur un flux de dérive ; règle de
   choix : couverture glissante 7 jours ≥ 0,88, puis plus petit score de Winkler → **γ = 0,005**.
3. **α_t borné** dans [−0,5 ; 1] et intervalle « infini » plafonné au plus grand score du
   réservoir, pour garder des largeurs affichables.
4. **Recalibration quotidienne** complémentaire : réservoir de scores limité aux 28 derniers
   jours (calibration + retours `report_feedback`).

## Limites relevées

* Garantie **marginale dans le temps** : une semaine peut rester sous 0,90 si la dérive est
  brutale (d'où notre suivi `rolling_7d_min_coverage` et l'alerte à 0,85 du tableau de bord).
* L'ACI a besoin du **retour terrain** (durée réelle) : sans flux `/feedback`, il ne corrige rien.
* L'adaptation élargit les intervalles : elle restaure la couverture, pas la précision du
  modèle. Une dérive durable impose de ré-entraîner les modèles quantiles (rôle A).
