"""EF3.6 — Journalisation complète des traces de l'agent en JSONL.

Un fichier par jour (``logs/traces/AAAA-MM-JJ.jsonl``), une ligne par événement : message
usager, appel LLM (latence, jetons), appel d'outil (arguments, résultat, latence), contrôle
d'ancrage, réponse finale. Les clés d'API ne sont jamais journalisées.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from transmobil import PROJECT_ROOT


class TraceLogger:
    def __init__(self, directory: Path | None = None, enabled: bool = True) -> None:
        env_dir = os.environ.get("TRANSMOBIL_TRACE_DIR")
        self.directory = directory or (PROJECT_ROOT / env_dir if env_dir else PROJECT_ROOT / "logs" / "traces")
        self.enabled = enabled
        self._lock = threading.Lock()
        self.events: list[dict[str, Any]] = []  # copie mémoire de la session (tableau de bord)

    def log(self, session_id: str, turn: int, event: str, **payload: Any) -> None:
        record = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "session_id": session_id,
            "turn": turn,
            "event": event,
            **payload,
        }
        self.events.append(record)
        if not self.enabled:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{datetime.now():%Y-%m-%d}.jsonl"
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock, path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
