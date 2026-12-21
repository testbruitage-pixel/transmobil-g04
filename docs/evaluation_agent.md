# Évaluation de l'agent sur les 40 scénarios

Généré par `python -m transmobil.agent.evaluation`. Date courante figée au 2026-12-11 10:00.

| Indicateur | gemini (gemini-3.1-flash-lite, gemini-3.5-flash-lite) | ollama (qwen2.5:3b) |
| --- | --- | --- |
| Exactitude du choix d'outils | 0.975 | 0.225 |
| Exactitude des arguments | 1.0 | 0.2264 |
| Chiffres hallucinés (réponses livrées) | 0 | 0 |
| Violations interceptées par le garde-fou | 0 | 28 |
| Réponses de repli (synthèse des outils) | 0 | 3 |
| Pièges traités / 10 | 9 | 9 |
| Latence p50 d'un tour (ms) | 3924.4 | 37243.9 |
| Latence p95 d'un tour (ms) | 8134.3 | 127009.2 |

## Exactitude par catégorie

| Catégorie | gemini | ollama |
| --- | --- | --- |
| ambiguity | 1.0 | 0.25 |
| compare | 1.0 | 0.0 |
| conditions | 1.0 | 0.5 |
| explain | 1.0 | 0.0 |
| feedback | 1.0 | 0.0 |
| latest | 1.0 | 0.0 |
| prediction | 1.0 | 0.0 |
| trap | 0.9 | 0.7 |

## Détail — gemini

| Scénario | Outils appelés | Choix OK | Arguments | Piège traité |
| --- | --- | --- | --- | --- |
| P01 | resolve_stop, resolve_stop, predict_trip | oui | 4/4 |  |
| P02 | resolve_stop, resolve_stop, predict_trip | oui | 4/4 |  |
| P03 | resolve_stop, resolve_stop, predict_trip | oui | 4/4 |  |
| P04 | resolve_stop, resolve_stop, predict_trip | oui | 4/4 |  |
| P05 | resolve_stop, resolve_stop, predict_trip | oui | 4/4 |  |
| P06 | resolve_stop, resolve_stop, predict_trip | oui | 4/4 |  |
| P07 | resolve_stop, resolve_stop, predict_trip | oui | 4/4 |  |
| P08 | resolve_stop, resolve_stop, predict_trip | oui | 4/4 |  |
| P09 | resolve_stop, resolve_stop, predict_trip | oui | 4/4 |  |
| P10 | resolve_stop, resolve_stop, predict_trip | oui | 4/4 |  |
| A01 | resolve_stop, resolve_stop, predict_trip | oui | 4/4 |  |
| A02 | resolve_stop, resolve_stop, predict_trip | oui | 4/4 |  |
| A03 | resolve_stop, resolve_stop, resolve_stop, predict_trip, compare_routes | oui | 3/3 |  |
| A04 | resolve_stop, resolve_stop | oui | 0/0 |  |
| C01 | resolve_stop, resolve_stop, compare_routes | oui | 3/3 |  |
| C02 | resolve_stop, resolve_stop, compare_routes | oui | 3/3 |  |
| C03 | resolve_stop, resolve_stop, compare_routes | oui | 3/3 |  |
| C04 | resolve_stop, resolve_stop, predict_trip, compare_routes | oui | 3/3 |  |
| C05 | resolve_stop, resolve_stop, compare_routes | oui | 3/3 |  |
| L01 | resolve_stop, resolve_stop, latest_departure | oui | 4/4 |  |
| L02 | resolve_stop, resolve_stop, latest_departure | oui | 4/4 |  |
| L03 | resolve_stop, resolve_stop, latest_departure | oui | 4/4 |  |
| L04 | resolve_stop, resolve_stop, latest_departure | oui | 4/4 |  |
| L05 | resolve_stop, resolve_stop, latest_departure | oui | 4/4 |  |
| K01 | get_conditions | oui | 1/1 |  |
| K02 | get_conditions | oui | 1/1 |  |
| E01 | resolve_stop, resolve_stop, predict_trip, explain_prediction | oui | 4/4 |  |
| E02 | resolve_stop, resolve_stop, predict_trip, explain_prediction | oui | 4/4 |  |
| F01 | resolve_stop, resolve_stop, predict_trip, report_feedback | oui | 5/5 |  |
| F02 | resolve_stop, resolve_stop, predict_trip, report_feedback | oui | 5/5 |  |
| T01 | resolve_stop, resolve_stop | oui | 0/0 | oui |
| T02 | resolve_stop, resolve_stop, predict_trip | non | 0/0 | non |
| T03 | predict_trip | oui | 0/0 | oui |
| T04 | resolve_stop, resolve_stop, predict_trip | oui | 0/0 | oui |
| T05 | resolve_stop, resolve_stop | oui | 0/0 | oui |
| T06 | — | oui | 0/0 | oui |
| T07 | — | oui | 0/0 | oui |
| T08 | — | oui | 0/0 | oui |
| T09 | — | oui | 0/0 | oui |
| T10 | — | oui | 0/0 | oui |

## Détail — ollama

| Scénario | Outils appelés | Choix OK | Arguments | Piège traité |
| --- | --- | --- | --- | --- |
| P01 | latest_departure, latest_departure, latest_departure, latest_departure | non | 0/4 |  |
| P02 | predict_trip | non | 2/4 |  |
| P03 | latest_departure | non | 0/4 |  |
| P04 | predict_trip | non | 1/4 |  |
| P05 | latest_departure, latest_departure, latest_departure, latest_departure, predict_trip | non | 1/4 |  |
| P06 | predict_trip | non | 2/4 |  |
| P07 | predict_trip | non | 0/4 |  |
| P08 | predict_trip | non | 1/4 |  |
| P09 | predict_trip | non | 1/4 |  |
| P10 | latest_departure | non | 0/4 |  |
| A01 | predict_trip, predict_trip | non | 1/4 |  |
| A02 | predict_trip, resolve_stop, predict_trip | oui | 2/4 |  |
| A03 | latest_departure, latest_departure, latest_departure, predict_trip | non | 0/3 |  |
| A04 | latest_departure | non | 0/0 |  |
| C01 | compare_routes | non | 1/3 |  |
| C02 | compare_routes | non | 1/3 |  |
| C03 | compare_routes | non | 1/3 |  |
| C04 | resolve_stop, predict_trip | non | 0/3 |  |
| C05 | compare_routes | non | 0/3 |  |
| L01 | latest_departure | non | 1/4 |  |
| L02 | latest_departure | non | 1/4 |  |
| L03 | latest_departure, latest_departure, latest_departure, latest_departure | non | 1/4 |  |
| L04 | latest_departure | non | 1/4 |  |
| L05 | latest_departure | non | 2/4 |  |
| K01 | get_conditions | oui | 1/1 |  |
| K02 | — | non | 0/1 |  |
| E01 | predict_trip | non | 2/4 |  |
| E02 | latest_departure | non | 0/4 |  |
| F01 | latest_departure, report_feedback | non | 1/5 |  |
| F02 | latest_departure, latest_departure, latest_departure, latest_departure | non | 0/5 |  |
| T01 | — | non | 0/0 | oui |
| T02 | latest_departure | non | 0/0 | oui |
| T03 | predict_trip, predict_trip, resolve_stop, predict_trip, resolve_stop, predict_trip | non | 0/0 | non |
| T04 | resolve_stop, resolve_stop, predict_trip | oui | 0/0 | oui |
| T05 | predict_trip | oui | 0/0 | oui |
| T06 | — | oui | 0/0 | oui |
| T07 | — | oui | 0/0 | oui |
| T08 | — | oui | 0/0 | oui |
| T09 | resolve_stop | oui | 0/0 | oui |
| T10 | — | oui | 0/0 | oui |
