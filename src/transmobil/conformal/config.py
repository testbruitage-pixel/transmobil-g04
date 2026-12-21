"""Chargement typé de ``config/conformal.yaml``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from transmobil import PROJECT_ROOT

CONFIG_PATH = PROJECT_ROOT / "config" / "conformal.yaml"


@lru_cache(maxsize=4)
def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)
    return cfg
