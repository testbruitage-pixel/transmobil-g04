"""Accès aux modèles pour les outils de l'agent.

Architecture cible : l'agent n'accède aux modèles **qu'à travers l'API** FastAPI (rôle A).
``HttpBackend`` implémente ce chemin selon le contrat de ``docs/contrat_api_agent.md``.
``LocalBackend`` offre le même service en mémoire (développement, tests, démonstration hors
ligne) à partir des artefacts produits par ``make calibrate``.

Les deux renvoient des dictionnaires JSON identiques : les outils et l'agent ne voient pas la
différence.

Bonus « intervalles multi-tronçons » : pour un itinéraire avec correspondance, chaque tronçon
reçoit un intervalle conforme au niveau 1 − α/2 et l'attente en correspondance est bornée
par une hypothèse explicite [w_min, w_max]. Par l'inégalité de Bonferroni,

    P(D1 + W + D2 ∈ [l1 + w_min + l2, u1 + w_max + u2]) ≥ 1 − α/2 − α/2 = 1 − α

sans aucune hypothèse d'indépendance entre les deux tronçons (même pluie, même trafic).
"""

from __future__ import annotations

import pickle
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Protocol

import httpx
import numpy as np
import pandas as pd

from transmobil import ARTIFACTS
from transmobil.agent.conditions import Conditions, ConditionsProvider
from transmobil.agent.network import Leg, Network, Route
from transmobil.conformal.service import ConformalService

SERVICE_HOURS = (5, 23)
PUBLIC_LEG_KEYS = (
    "line_id",
    "mode",
    "from",
    "to",
    "from_name",
    "to_name",
    "n_stops",
    "distance_km",
    "q50",
    "lower",
    "upper",
)
TRANSFER_WAIT_MIN = (2.0, 12.0)  # hypothèse d'attente en correspondance (minutes)
TYPICAL_DRIVER_EXPERIENCE = 5.6  # médianes d'entraînement : inconnues au moment de la demande
TYPICAL_VEHICLE_AGE = 9.0


class ToolError(Exception):
    """Erreur métier renvoyée au LLM (code stable + message actionnable en français)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def as_dict(self) -> dict[str, str]:
        return {"error": self.code, "message": self.message}


class PredictionBackend(Protocol):
    def predict(self, origin: str, dest: str, departure: datetime, confidence: float) -> dict[str, Any]: ...
    def compare(self, origin: str, dest: str, departure: datetime) -> dict[str, Any]: ...
    def latest_departure(self, origin: str, dest: str, arrival: datetime, risk: float) -> dict[str, Any]: ...
    def explain(self, prediction_id: str) -> dict[str, Any]: ...
    def feedback(self, prediction_id: str, actual: float) -> dict[str, Any]: ...


def _hhmm(ts: datetime) -> str:
    return ts.strftime("%H:%M")


@dataclass
class PredictionRecord:
    prediction_id: str
    created_at: datetime
    route: Route
    departure: datetime
    conditions: dict[str, Any]
    q50: float
    lower: float
    upper: float
    confidence: float
    method: str
    legs: list[dict[str, Any]] = field(default_factory=list)
    actual: float | None = None


class LocalBackend:
    """Service de prédiction en mémoire, à partir des artefacts de ``make calibrate``."""

    def __init__(
        self,
        network: Network,
        conditions: ConditionsProvider,
        quantile_model: Any,
        service: ConformalService,
        now: datetime | None = None,
    ) -> None:
        self.network = network
        self.conditions = conditions
        self.model = quantile_model
        self.service = service
        self._now = now
        self.records: dict[str, PredictionRecord] = {}

    # -- construction ---------------------------------------------------------------------------
    @classmethod
    def build(cls, now: datetime | None = None) -> LocalBackend:
        from transmobil.conformal.datasets import load_calendar, load_trips, temporal_split

        trips = load_trips()
        model_path = ARTIFACTS / "conformal" / "reference_model.pkl"
        service_path = ARTIFACTS / "conformal" / "service.pkl"
        service = ConformalService.load(service_path) if service_path.exists() else None
        if service is not None and service.quantile_model != "reference_b":
            # Modèle d'A : on recharge le modèle sérialisé, sans recalibrer (garde l'état ACI).
            from transmobil.quantile.serving import QuantileModelAdapter

            model = QuantileModelAdapter.load(service.quantile_model)
        elif service is not None and model_path.exists():
            with model_path.open("rb") as fh:
                model = pickle.load(fh)
        else:
            from transmobil.conformal.pipeline import build_context, calibrate

            ctx = build_context()
            service = calibrate(ctx)
            model = ctx.reference
        train = temporal_split(trips).train
        return cls(Network.from_data(trips), ConditionsProvider(load_calendar(), train), model, service, now)

    @property
    def now(self) -> datetime:
        return self._now or datetime.now().replace(second=0, microsecond=0)

    # -- briques --------------------------------------------------------------------------------
    def _check_time(self, ts: datetime, what: str = "départ") -> None:
        if ts < self.now - timedelta(minutes=5):
            raise ToolError(
                "PAST_DATE",
                f"L'heure de {what} {ts:%Y-%m-%d %H:%M} est déjà passée "
                f"(maintenant : {self.now:%Y-%m-%d %H:%M}). Demander une date future.",
            )
        if ts > self.now + timedelta(days=60):
            raise ToolError("TOO_FAR", "Les prévisions sont limitées aux 60 prochains jours.")
        if not SERVICE_HOURS[0] <= ts.hour < SERVICE_HOURS[1]:
            raise ToolError(
                "OUT_OF_SERVICE", "Le réseau circule de 05:00 à 23:00. Proposer un horaire dans ce créneau."
            )

    def _check_stops(self, origin: str, dest: str) -> None:
        for s in (origin, dest):
            if not self.network.has_stop(s):
                raise ToolError(
                    "UNKNOWN_STOP",
                    f"L'arrêt {s} n'existe pas. Utiliser resolve_stop pour obtenir un identifiant valide.",
                )
        if origin == dest:
            raise ToolError("SAME_STOP", "L'arrêt de départ et l'arrêt d'arrivée sont identiques.")

    def _frame(self, legs: list[Leg], times: list[datetime], conds: list[Conditions]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "trip_id": [f"Q{i:06d}" for i in range(len(legs))],
                "line_id": [lg.line_id for lg in legs],
                "mode": [lg.mode for lg in legs],
                "origin_stop": [lg.origin_stop for lg in legs],
                "dest_stop": [lg.dest_stop for lg in legs],
                "n_stops": [lg.n_stops for lg in legs],
                "distance_km": [lg.distance_km for lg in legs],
                "departure_ts": pd.to_datetime(times),
                "weather": [c.weather for c in conds],
                "event": [c.event for c in conds],
                "traffic_index": [c.traffic_index for c in conds],
                "driver_experience_y": TYPICAL_DRIVER_EXPERIENCE,
                "vehicle_age_y": TYPICAL_VEHICLE_AGE,
            }
        )

    def _leg_interval(self, leg: Leg, ts: datetime, confidence: float) -> dict[str, Any]:
        cond = self.conditions.get(ts)
        frame = self._frame([leg], [ts], [cond])
        q = self.model.predict_quantiles(frame).iloc[0]
        iv = self.service.interval(frame, q, confidence)
        return {
            "line_id": leg.line_id,
            "mode": leg.mode,
            "from": leg.origin_stop,
            "to": leg.dest_stop,
            "from_name": self.network.stop_name(leg.origin_stop),
            "to_name": self.network.stop_name(leg.dest_stop),
            "n_stops": leg.n_stops,
            "distance_km": leg.distance_km,
            "departure": ts,
            "q50": float(q["q50"]),
            "lower": iv.lower,
            "upper": iv.upper,
            "method": iv.method,
            "segment": iv.segment,
            "quantiles": {k: float(v) for k, v in q.items()},
            "qhat": iv.details.get("qhat"),
            "conditions": cond.as_dict(),
        }

    def _route_interval(self, route: Route, departure: datetime, confidence: float) -> dict[str, Any]:
        if route.is_direct:
            leg = self._leg_interval(route.legs[0], departure, confidence)
            return {
                "q50": leg["q50"],
                "lower": leg["lower"],
                "upper": leg["upper"],
                "method": leg["method"],
                "legs": [leg],
            }
        per_leg = round(1 - (1 - confidence) / 2, 4)  # Bonferroni : α/2 par tronçon
        first = self._leg_interval(route.legs[0], departure, per_leg)
        wait_lo, wait_hi = TRANSFER_WAIT_MIN
        second_dep = departure + timedelta(minutes=first["q50"] + (wait_lo + wait_hi) / 2)
        second = self._leg_interval(route.legs[1], second_dep, per_leg)
        return {
            "q50": first["q50"] + second["q50"] + (wait_lo + wait_hi) / 2,
            "lower": first["lower"] + second["lower"] + wait_lo,
            "upper": first["upper"] + second["upper"] + wait_hi,
            "method": f"bonferroni_2_troncons[{per_leg}+{per_leg}]",
            "legs": [first, second],
            "transfer": {
                "stop_id": route.legs[0].dest_stop,
                "stop_name": self.network.stop_name(route.legs[0].dest_stop),
                "wait_min": wait_lo,
                "wait_max": wait_hi,
            },
        }

    def _public(
        self, pid: str, departure: datetime, route: Route, res: dict[str, Any], confidence: float
    ) -> dict[str, Any]:
        legs = [
            {k: (round(v, 1) if isinstance(v, float) else v) for k, v in leg.items() if k in PUBLIC_LEG_KEYS}
            for leg in res["legs"]
        ]
        out: dict[str, Any] = {
            "prediction_id": pid,
            "route": route.label,
            "origin": self.network.stop_name(route.legs[0].origin_stop),
            "destination": self.network.stop_name(route.legs[-1].dest_stop),
            "departure": departure.strftime("%Y-%m-%d %H:%M"),
            "confidence": confidence,
            "q50_min": round(res["q50"], 1),
            "lower_min": round(res["lower"], 1),
            "upper_min": round(res["upper"], 1),
            "arrival_median": _hhmm(departure + timedelta(minutes=res["q50"])),
            "arrival_earliest": _hhmm(departure + timedelta(minutes=res["lower"])),
            "arrival_latest": _hhmm(departure + timedelta(minutes=res["upper"])),
            "method": res["method"],
            "legs": legs,
            "conditions": res["legs"][0]["conditions"],
        }
        if "transfer" in res:
            out["transfer"] = res["transfer"]
        return out

    def _store(self, route: Route, departure: datetime, res: dict[str, Any], confidence: float) -> str:
        pid = f"P-{departure:%Y%m%d}-{secrets.token_hex(3).upper()}"
        self.records[pid] = PredictionRecord(
            pid,
            self.now,
            route,
            departure,
            res["legs"][0]["conditions"],
            res["q50"],
            res["lower"],
            res["upper"],
            confidence,
            res["method"],
            res["legs"],
        )
        return pid

    # -- outils ---------------------------------------------------------------------------------
    def predict(self, origin: str, dest: str, departure: datetime, confidence: float) -> dict[str, Any]:
        self._check_stops(origin, dest)
        self._check_time(departure)
        routes = self.network.direct_routes(origin, dest)
        if not routes:
            raise ToolError(
                "NO_DIRECT_LINE",
                "Aucune ligne directe entre ces arrêts. Utiliser compare_routes "
                "pour obtenir des itinéraires avec correspondance.",
            )
        results = [(r, self._route_interval(r, departure, confidence)) for r in routes]
        route, res = min(results, key=lambda rr: rr[1]["q50"])
        pid = self._store(route, departure, res, confidence)
        return self._public(pid, departure, route, res, confidence)

    def compare(self, origin: str, dest: str, departure: datetime) -> dict[str, Any]:
        self._check_stops(origin, dest)
        self._check_time(departure)
        routes = self.network.direct_routes(origin, dest) + self.network.transfer_routes(origin, dest, limit=4)
        if not routes:
            raise ToolError("NO_ROUTE", "Aucun itinéraire (direct ou à une correspondance) entre ces arrêts.")
        scored = []
        for r in routes:
            res = self._route_interval(r, departure, 0.90)
            scored.append((r, res))
        scored.sort(key=lambda rr: rr[1]["upper"])
        out = []
        for rank, (r, res) in enumerate(scored[:3], start=1):
            pid = self._store(r, departure, res, 0.90)
            item = self._public(pid, departure, r, res, 0.90)
            item["rank"] = rank
            item["n_transfers"] = len(r.legs) - 1
            out.append(item)
        return {"departure": departure.strftime("%Y-%m-%d %H:%M"), "ranking": "borne haute croissante", "routes": out}

    def latest_departure(self, origin: str, dest: str, arrival: datetime, risk: float) -> dict[str, Any]:
        self._check_stops(origin, dest)
        self._check_time(arrival, "arrivée")
        routes = self.network.direct_routes(origin, dest) or self.network.transfer_routes(origin, dest, limit=1)
        if not routes:
            raise ToolError("NO_ROUTE", "Aucun itinéraire entre ces arrêts.")
        best: tuple[datetime, Route, float, str] | None = None
        for route in routes:
            for minutes_before in range(5, 241, 5):
                dep = arrival - timedelta(minutes=minutes_before)
                if dep.hour < SERVICE_HOURS[0]:
                    break
                ub, method = self._upper(route, dep, risk)
                if dep + timedelta(minutes=ub) <= arrival:
                    if best is None or dep > best[0]:
                        best = (dep, route, ub, method)
                    break
        if best is None:
            raise ToolError(
                "NO_FEASIBLE_DEPARTURE",
                "Aucun départ dans les 4 heures précédentes ne garantit l'arrivée à l'heure avec ce niveau de risque.",
            )
        dep, route, ub, method = best
        status = "ok" if dep >= self.now else "trop_tard"
        return {
            "latest_departure": dep.strftime("%Y-%m-%d %H:%M"),
            "latest_departure_time": _hhmm(dep),
            "arrival_target": _hhmm(arrival),
            "route": route.label,
            "origin": self.network.stop_name(origin),
            "destination": self.network.stop_name(dest),
            "risk": risk,
            "on_time_probability_min": round(1 - risk, 2),
            "duration_upper_bound_min": round(ub, 1),
            "method": method,
            "status": status,
        }

    def _upper(self, route: Route, dep: datetime, risk: float) -> tuple[float, str]:
        total, methods = 0.0, []
        t = dep
        per_leg_risk = risk / len(route.legs)
        for k, leg in enumerate(route.legs):
            cond = self.conditions.get(t)
            frame = self._frame([leg], [t], [cond])
            q = self.model.predict_quantiles(frame).iloc[0]
            ub, method = self.service.upper_bound(q, per_leg_risk)
            total += ub
            methods.append(method)
            if k < len(route.legs) - 1:
                total += TRANSFER_WAIT_MIN[1]
                t = t + timedelta(minutes=float(q["q50"]) + sum(TRANSFER_WAIT_MIN) / 2)
        return total, "+".join(methods)

    def explain(self, prediction_id: str) -> dict[str, Any]:
        rec = self._record(prediction_id)
        leg = rec.legs[0]
        base_leg = rec.route.legs[0]
        cond = self.conditions.get(leg["departure"])
        frame = self._frame([base_leg], [leg["departure"]], [cond])
        if hasattr(self.model, "explain") and getattr(self.model, "name", "") == "lgbm":
            return {
                "prediction_id": prediction_id,
                "q50_min": round(float(self.model.predict_quantiles(frame)["q50"].iloc[0]), 1),
                "factors": self.model.explain(frame),
                "reference": "valeur moyenne du modèle sur l'entraînement (ligne de base SHAP)",
                "method": "SHAP (TreeExplainer) sur le modèle LightGBM q50, regroupé par variable",
            }
        q50 = float(self.model.predict_quantiles(frame)["q50"].iloc[0])
        variants = {
            f"Heure de départ ({_hhmm(leg['departure'])})": frame.assign(
                departure_ts=pd.Timestamp(leg["departure"]).replace(hour=11, minute=0)
            ),
            f"Météo ({cond.weather})": frame.assign(weather="sec"),
            f"Événement ({cond.event})": frame.assign(event="aucun"),
            f"Indice de trafic ({cond.traffic_index:.2f})": frame.assign(traffic_index=0.41),
            f"Longueur du trajet ({base_leg.distance_km} km, {base_leg.n_stops} arrêts)": frame.assign(distance_km=3.7),
            f"Ligne {base_leg.line_id} ({base_leg.mode})": frame.assign(line_id="L05", mode="bus"),
        }
        factors: list[dict[str, Any]] = []
        for label, alt in variants.items():
            delta = q50 - float(self.model.predict_quantiles(alt)["q50"].iloc[0])
            factors.append({"factor": label, "effect_min": round(delta, 1)})
        factors.sort(key=lambda f: -abs(float(f["effect_min"])))
        return {
            "prediction_id": prediction_id,
            "q50_min": round(q50, 1),
            "factors": factors[:5],
            "reference": "trajet type : 11:00, temps sec, sans événement, trafic 0.41, 3.7 km, ligne de bus médiane",
            "method": "attribution par occlusion sur q50 (backend local) ; SHAP via l'API en production",
        }

    def feedback(self, prediction_id: str, actual: float) -> dict[str, Any]:
        rec = self._record(prediction_id)
        if rec.actual is not None:
            raise ToolError("ALREADY_REPORTED", "Une durée réelle a déjà été enregistrée pour cette prédiction.")
        rec.actual = actual
        covered = rec.lower <= actual <= rec.upper
        aci = None
        if len(rec.legs) == 1 and abs(rec.confidence - 0.90) < 1e-9:
            leg = rec.legs[0]
            aci = self.service.feedback(
                leg["segment"],
                leg["quantiles"]["q05"],
                leg["quantiles"]["q95"],
                actual,
                leg["qhat"],
                np.datetime64(rec.departure, "s"),
            )
        done = [r for r in self.records.values() if r.actual is not None]
        return {
            "prediction_id": prediction_id,
            "received": True,
            "actual_duration_min": actual,
            "interval_min": [round(rec.lower, 1), round(rec.upper, 1)],
            "covered": covered,
            "aci_update": aci,
            "feedback_count": len(done),
            "feedback_coverage": round(float(np.mean([r.lower <= (r.actual or 0) <= r.upper for r in done])), 3),
        }

    def _record(self, prediction_id: str) -> PredictionRecord:
        if prediction_id not in self.records:
            raise ToolError("UNKNOWN_PREDICTION", f"Aucune prédiction {prediction_id} dans cette session.")
        return self.records[prediction_id]


class HttpBackend:
    """Accès aux modèles par l'API FastAPI de l'étudiante A (contrat : docs/contrat_api_agent.md)."""

    def __init__(self, base_url: str, timeout: float = 10.0) -> None:
        self.client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self.client.post(path, json=payload)
        return self._handle(resp)

    @staticmethod
    def _handle(resp: httpx.Response) -> dict[str, Any]:
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            if isinstance(detail, dict) and "error" in detail:
                raise ToolError(str(detail["error"]), str(detail.get("message", "")))
            raise ToolError("API_ERROR", f"L'API a répondu {resp.status_code} : {detail}")
        data: dict[str, Any] = resp.json()
        return data

    def predict(self, origin: str, dest: str, departure: datetime, confidence: float) -> dict[str, Any]:
        return self._post(
            "/trips/predict",
            {"origin_stop": origin, "dest_stop": dest, "departure_ts": departure.isoformat(), "confidence": confidence},
        )

    def compare(self, origin: str, dest: str, departure: datetime) -> dict[str, Any]:
        return self._post(
            "/routes/compare", {"origin_stop": origin, "dest_stop": dest, "departure_ts": departure.isoformat()}
        )

    def latest_departure(self, origin: str, dest: str, arrival: datetime, risk: float) -> dict[str, Any]:
        return self._post(
            "/routes/latest-departure",
            {"origin_stop": origin, "dest_stop": dest, "arrival_ts": arrival.isoformat(), "risk": risk},
        )

    def explain(self, prediction_id: str) -> dict[str, Any]:
        return self._handle(self.client.get(f"/predictions/{prediction_id}/explain"))

    def feedback(self, prediction_id: str, actual: float) -> dict[str, Any]:
        return self._post("/feedback", {"prediction_id": prediction_id, "actual_duration_min": actual})
