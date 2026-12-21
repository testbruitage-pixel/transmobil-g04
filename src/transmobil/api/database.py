"""Stockage des prédictions et des retours terrain (EF4.2 — rôle A).

Schéma (SQLite par défaut, PostgreSQL via ``DATABASE_URL``) :

* ``predictions`` — une ligne par intervalle annoncé : variables du trajet (JSON), quantiles
  q05/q50/q95, intervalle conforme, méthode, segment Mondrian et correction Q̂ appliquée
  (nécessaires pour mettre à jour l'ACI au retour) ;
* ``feedbacks`` — durée réelle constatée, couverture, αₜ du segment après mise à jour.
"""

import os
from collections.abc import Generator
from datetime import UTC, datetime, timedelta

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker

from transmobil import PROJECT_ROOT

_DEFAULT_DB = PROJECT_ROOT / "data_store" / "transmobil.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{_DEFAULT_DB.as_posix()}")
ALERT_THRESHOLD = 0.85
# Une alerte demande au moins 100 retours dans la fenêtre : avec 30 retours, un segment réellement
# couvert à 90 % passe sous 85 % environ une fois sur cinq par simple fluctuation binomiale
# (écart-type ≈ 5,5 points) ; avec 100 retours, ce risque de fausse alerte tombe vers 5 %.
ALERT_MIN_RETURNS = 100

if DATABASE_URL.startswith("sqlite:///"):
    _DEFAULT_DB.parent.mkdir(parents=True, exist_ok=True)
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def _now() -> datetime:
    return datetime.now(UTC)


class PredictionRecord(Base):  # type: ignore[valid-type,misc]
    __tablename__ = "predictions"

    prediction_id = Column(String, primary_key=True, index=True)
    created_at = Column(DateTime, default=_now, index=True)
    source = Column(String, default="api")  # api | agent
    line_id = Column(String, index=True, nullable=False)
    mode = Column(String, index=True, nullable=False)
    origin_stop = Column(String, nullable=False)
    dest_stop = Column(String, nullable=False)
    departure_ts = Column(DateTime, nullable=False, index=True)
    weather = Column(String, nullable=False)
    event = Column(String, nullable=False)
    traffic_index = Column(Float, nullable=True)
    features_json = Column(Text, nullable=True)  # trajet complet, pour SHAP et l'audit
    q05 = Column(Float, nullable=False)
    q50 = Column(Float, nullable=False)
    q95 = Column(Float, nullable=False)
    lower = Column(Float, nullable=False)
    upper = Column(Float, nullable=False)
    confidence = Column(Float, default=0.90)
    method = Column(String, default="cqr_mondrian_aci")
    segment = Column(String, index=True, nullable=True)
    qhat = Column(Float, nullable=True)
    alpha_t = Column(Float, default=0.10)

    feedback = relationship("FeedbackRecord", back_populates="prediction", uselist=False)


class FeedbackRecord(Base):  # type: ignore[valid-type,misc]
    __tablename__ = "feedbacks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    prediction_id = Column(String, ForeignKey("predictions.prediction_id"), unique=True, nullable=False)
    reported_at = Column(DateTime, default=_now, index=True)
    actual_duration_min = Column(Float, nullable=False)
    is_covered = Column(Boolean, nullable=False)
    alpha_updated = Column(Float, nullable=True)

    prediction = relationship("PredictionRecord", back_populates="feedback")


def init_db() -> None:
    """Crée les tables si elles n'existent pas."""
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """Dépendance FastAPI fournissant une session SQL."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def compute_rolling_coverage(db: Session, days: int = 7) -> dict:
    """Couverture glissante sur ``days`` jours de départs, globale et par segment Mondrian,
    avec alerte sous 85 % (EF4.3) à partir de ``ALERT_MIN_RETURNS`` retours.
    Seules les prédictions au niveau 0,90 sont comptées."""
    rows = (
        db.query(PredictionRecord, FeedbackRecord)
        .join(FeedbackRecord, PredictionRecord.prediction_id == FeedbackRecord.prediction_id)
        .filter(PredictionRecord.confidence == 0.90)
        .order_by(PredictionRecord.departure_ts.asc())
        .all()
    )
    if not rows:
        return {
            "window_days": days,
            "total_evaluated": 0,
            "global_coverage": None,
            "mean_width": None,
            "segments": {},
            "alerts": [],
        }

    latest_ts = max(pred.departure_ts for pred, _ in rows)
    cutoff = latest_ts - timedelta(days=days)
    recent = [(p, f) for p, f in rows if p.departure_ts > cutoff] or rows

    segments: dict[str, list[int]] = {}
    for pred, fb in recent:
        segments.setdefault(pred.segment or f"{pred.mode}|{pred.weather}", []).append(int(fb.is_covered))

    summary, alerts = {}, []
    for seg, flags in sorted(segments.items()):
        cov = sum(flags) / len(flags)
        summary[seg] = {"count": len(flags), "coverage": round(cov, 4)}
        if cov < ALERT_THRESHOLD and len(flags) >= ALERT_MIN_RETURNS:
            alerts.append(f"Couverture {cov * 100:.1f} % < 85 % sur le segment « {seg} » ({len(flags)} retours)")

    return {
        "window_days": days,
        "window_end": latest_ts.isoformat(),
        "total_evaluated": len(recent),
        "global_coverage": round(sum(f.is_covered for _, f in recent) / len(recent), 4),
        "mean_width": round(sum(p.upper - p.lower for p, _ in recent) / len(recent), 2),
        "segments": summary,
        "alerts": alerts,
    }
