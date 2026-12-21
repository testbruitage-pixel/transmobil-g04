"""Crée le tableau Kanban Trello du projet (backlog T01–T28 du cahier des charges).

    python scripts/trello_board.py            # lit TRELLO_KEY et TRELLO_TOKEN dans .env

Listes par statut, étiquettes par responsable (A, B, A+B) et par sprint, une carte par tâche
avec charge, critère de fin, livrables, échéance de fin de sprint et checklist « critère de fin ».
Les statuts reflètent l'état du dépôt au 11 décembre 2026.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.trello.com/1"

LISTS = ["À faire", "En cours", "En revue", "Fait"]
SPRINT_END = {
    "S0": "2026-12-08",
    "S1": "2026-12-11",
    "S2": "2026-12-15",
    "S3": "2026-12-18",
    "S4": "2026-12-21",
    "S2–S4": "2026-12-21",
}
LABELS = {
    "A": ("A — Yaye", "blue"),
    "B": ("B — Juanito", "green"),
    "A+B": ("A + B", "purple"),
    "S0": ("S0 cadrage", "sky"),
    "S1": ("S1 données", "lime"),
    "S2": ("S2 modèles · CQR", "yellow"),
    "S3": ("S3 Mondrian · ACI · API", "orange"),
    "S4": ("S4 intégration", "red"),
    "S2–S4": ("S2–S4", "black"),
}

# (id, tâche, resp, sprint, charge, critère de fin, statut, livrables / remarque)
TASKS = [
    (
        "T01",
        "Dépôt Git, arborescence, CI (ruff, pytest), tableau Kanban",
        "A+B",
        "S0",
        "2 + 2",
        "CI verte sur main",
        "En cours",
        "Arborescence, pyproject, CI GitHub Actions prêtes ; dépôt GitHub transmobil-g04 à créer et pousser.",
    ),
    (
        "T02",
        "Fiches de lecture : CQR (A), ACI (B)",
        "A+B",
        "S0",
        "2 + 2",
        "Fiches dans docs/",
        "En cours",
        "Fiche ACI faite (docs/fiches/fiche_ACI_Gibbs_Candes_2021.md) ; fiche CQR d'A à rédiger.",
    ),
    (
        "T03",
        "Dictionnaire de données, hypothèses sur le processus générateur",
        "A",
        "S0",
        "2",
        "Fichier relu par B",
        "En revue",
        "notebooks/01_eda_nettoyage.ipynb ; indicateur de queue droite à reformuler (revue A22).",
    ),
    (
        "T04",
        "Schémas JSON des 7 outils et contrat OpenAPI",
        "B",
        "S0",
        "3",
        "Schémas validés par Pydantic",
        "Fait",
        "src/transmobil/agent/schemas.py ; docs/contrats/ (tools_llm.json, openapi_outils.json).",
    ),
    (
        "T05",
        "Ingestion, validation pandera, 3 scénarios de stress",
        "A",
        "S1",
        "5",
        "Schéma validé, 3 scénarios de stress reproductibles",
        "Fait",
        "src/transmobil/data/dataset.py ; corrigé en revue (catégories, chemins, dérive).",
    ),
    (
        "T06",
        "Analyse exploratoire : variance heure/mode, queues, manquants",
        "A",
        "S1",
        "2,5",
        "Notebook + 6 graphiques commentés",
        "Fait",
        "notebooks/01_eda_nettoyage.ipynb (exécuté de bout en bout).",
    ),
    (
        "T07",
        "Pipeline de features, découpage temporel, test anti-fuite",
        "A",
        "S1",
        "3",
        "Test qui échoue si arrival_ts est utilisé",
        "Fait",
        "src/transmobil/data/pipeline.py ; tests/test_data_and_quantile.py.",
    ),
    (
        "T08",
        "Baselines EF1.1",
        "B",
        "S1",
        "2",
        "Couverture et largeur dans metrics.json",
        "Fait",
        "src/transmobil/quantile/baseline.py — naïf : couverture 0,936, largeur 67,9 min.",
    ),
    (
        "T09",
        "Module de métriques (couverture, largeur, Winkler, pinball, segments)",
        "B",
        "S1",
        "4",
        "≥ 10 tests unitaires sur cas calculés à la main",
        "Fait",
        "src/transmobil/metrics/ — 16 tests calculés à la main.",
    ),
    (
        "T10",
        "Régression quantile linéaire (EF1.2)",
        "A",
        "S2",
        "3",
        "7 quantiles, pinball par quantile",
        "Fait",
        "QuantReg splines × mode, pinball 2,625 ; rendu sérialisable en revue (A7).",
    ),
    (
        "T11",
        "Boosting quantile + Optuna (EF1.3)",
        "A",
        "S2",
        "4",
        "≥ 30 essais, meilleurs paramètres journalisés",
        "Fait",
        "LightGBM, 30 essais réglés sur juillet (revue A6), pinball 2,187.",
    ),
    ("T12", "Troisième modèle : QRF (EF1.4)", "A", "S2", "4", "Comparé aux deux autres", "Fait", "QRF pinball 2,294."),
    (
        "T13",
        "Correction du croisement des quantiles (EF1.5)",
        "A",
        "S2",
        "2",
        "Taux de croisement = 0 après correction",
        "Fait",
        "Réarrangement de Chernozhukov : 7,6 % → 0 (LightGBM).",
    ),
    (
        "T14",
        "Split conformal et CQR maison (EF2.1, EF2.2)",
        "B",
        "S2",
        "5",
        "Couverture validation ∈ [0,88 ; 0,92]",
        "Fait",
        "CQR : couverture 0,899 sur septembre.",
    ),
    (
        "T15",
        "Squelette d'agent : boucle, resolve_stop, predict_trip",
        "B",
        "S2",
        "4",
        "Dialogue de bout en bout sur 3 scénarios",
        "Fait",
        "src/transmobil/agent/loop.py ; tests/test_agent.py.",
    ),
    (
        "T16",
        "CQR Mondrian (EF2.3)",
        "B",
        "S3",
        "3",
        "Écart de couverture entre segments < 3 points",
        "En revue",
        "Pire segment 0,886 ; écart 3,6 points (cible 3) — analysé dans le rapport.",
    ),
    (
        "T17",
        "ACI et choix de γ (EF2.4)",
        "B",
        "S3",
        "4",
        "Couverture glissante mois 10–12 ≥ 0,88",
        "Fait",
        "γ = 0,005 : minimum glissant 0,883 sur octobre–décembre simulés (0,771 sans ACI).",
    ),
    (
        "T18",
        "Expérience 100 tirages + comparaison MAPIE (EF2.5, EF2.6)",
        "B",
        "S3",
        "3",
        "Histogramme vs loi Beta, écart MAPIE < 0,5 pt",
        "Fait",
        "KS p = 0,84 ; écart MAPIE 0,0 point.",
    ),
    (
        "T19",
        "Cinq outils restants, erreurs, ambiguïtés (EF3.1–EF3.3)",
        "B",
        "S3",
        "4",
        "Tous les outils couverts par un test",
        "Fait",
        "7 outils testés ; garde-fous ambiguïté, identifiants devinés, chiffres inventés.",
    ),
    (
        "T20",
        "API FastAPI + base de données (EF4.1, EF4.2)",
        "A",
        "S3",
        "4",
        "Tests httpx sur les 5 routes",
        "Fait",
        "src/transmobil/api/ ; refondue en revue sur la calibration conforme (A10–A16).",
    ),
    (
        "T21",
        "Explications SHAP pour explain_prediction",
        "A",
        "S3",
        "2",
        "5 facteurs renvoyés en < 300 ms",
        "Fait",
        "SHAP regroupé par variable, ~100 ms à chaud.",
    ),
    (
        "T22",
        "Prédictions sur test_cache.csv",
        "A",
        "S3",
        "1",
        "predictions.csv au format imposé",
        "À faire",
        "Script prêt (python -m transmobil.quantile.predict_test) ; test caché publié le 18 décembre.",
    ),
    (
        "T23",
        "Abstraction fournisseur, Ollama, 40 scénarios évalués (EF3.4–EF3.6)",
        "B",
        "S4",
        "4,5",
        "Tableau d'exactitude des appels par modèle",
        "En cours",
        "Qwen local évalué (0 chiffre inventé, 9/10 pièges) ; évaluation Claude à lancer avec la clé API.",
    ),
    (
        "T24",
        "Docker Compose et script de rejeu (EF4.4)",
        "A",
        "S4",
        "3",
        "docker compose up démarre tout",
        "En cours",
        "Rejeu 90 jours validé (couverture 0,897) ; docker compose à tester sur un poste équipé de Docker.",
    ),
    (
        "T25",
        "Tableau de bord (EF4.3)",
        "A+B",
        "S4",
        "3 + 2",
        "Chat + couverture glissante + alerte",
        "Fait",
        "Onglets Assistant (B) et Couverture (A, données réelles) ; lanceur Bureau.",
    ),
    (
        "T26",
        "Revues croisées de code",
        "A+B",
        "S2–S4",
        "2 + 2",
        "Chaque PR approuvée par l'autre",
        "En cours",
        "Revue de A par B : docs/revue_croisee_partie_A.md (22 constats) ; revue de B par A à faire ; PR GitHub.",
    ),
    (
        "T27",
        "Rapport technique",
        "A+B",
        "S4",
        "4 + 4",
        "20 à 30 pages, PDF",
        "En cours",
        "Partie B rédigée (docs/rapport_partie_B.md) ; partie A et mise en PDF à faire.",
    ),
    (
        "T28",
        "Vidéo de démonstration et préparation de la soutenance",
        "A+B",
        "S4",
        "1,5 + 1,5",
        "Vidéo ≤ 5 min",
        "À faire",
        "Scénario usager dans le chat + réaction de l'ACI à la dérive (onglet Couverture).",
    ),
]


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, _, v = line.partition("=")
                if v.strip():
                    os.environ.setdefault(k.strip(), v.strip())


def main() -> None:
    load_env()
    key, token = os.environ.get("TRELLO_KEY"), os.environ.get("TRELLO_TOKEN")
    if not key or not token:
        sys.exit("TRELLO_KEY et TRELLO_TOKEN manquants dans .env")
    auth = {"key": key, "token": token}
    c = httpx.Client(base_url=API, timeout=30.0)

    def post(path: str, **params: object) -> dict:
        r = c.post(path, params={**auth, **params})
        r.raise_for_status()
        return r.json()

    board = post(
        "/boards",
        name="TransMobil G04 — Kanban",
        defaultLists="false",
        defaultLabels="false",
        desc="Backlog des 28 tâches du cahier des charges (5 sprints, 7–21 décembre 2026). "
        "Binôme G04 : Yaye Dienaba SENE (A) · Juanito TRESOR (B).",
        prefs_background="blue",
        # Espace de travail dédié (l'espace personnel gratuit est limité à 10 tableaux).
        **({"idOrganization": org} if (org := os.environ.get("TRELLO_ORG_ID")) else {}),
    )
    lists = {name: post("/lists", name=name, idBoard=board["id"], pos=str(i + 1))["id"] for i, name in enumerate(LISTS)}
    labels = {k: post("/labels", name=n, color=col, idBoard=board["id"])["id"] for k, (n, col) in LABELS.items()}
    for tid, title, resp, sprint, charge, critere, statut, notes in TASKS:
        desc = (
            f"**Responsable** : {LABELS[resp][0]}  \n**Sprint** : {sprint}  \n**Charge** : {charge} h  \n"
            f"**Critère de fin** : {critere}\n\n{notes}"
        )
        card = post(
            "/cards",
            idList=lists[statut],
            name=f"{tid} — {title}",
            desc=desc,
            due=f"{SPRINT_END[sprint]}T23:59:00.000Z",
            dueComplete=str(statut == "Fait").lower(),
            idLabels=f"{labels[resp]},{labels[sprint]}",
        )
        checklist = post("/checklists", idCard=card["id"], name="Critère de fin")
        post(f"/checklists/{checklist['id']}/checkItems", name=critere, checked=str(statut == "Fait").lower())
        print(f"{tid} -> {statut}")
    print(f"Tableau créé : {board['url']}")


if __name__ == "__main__":
    main()
