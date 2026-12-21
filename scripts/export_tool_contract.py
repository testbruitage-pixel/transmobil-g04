"""T04 — Exporte les schémas des 7 outils et un contrat OpenAPI 3.1 (docs/contrats/).

    python scripts/export_tool_contract.py

* ``tools_llm.json``   : schémas stricts envoyés au LLM (ce que lit le modèle) ;
* ``tools_full.json``  : schémas complets Pydantic (motifs, bornes) ;
* ``openapi_outils.json`` : chaque outil exposé comme opération ``POST /tools/{nom}``,
  directement importable dans Swagger UI ou un client HTTP.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transmobil.agent.schemas import TOOL_MODELS, full_json_schema, tool_specs  # noqa: E402

OUT = ROOT / "docs" / "contrats"


def openapi() -> dict:
    paths = {}
    for name, model in TOOL_MODELS.items():
        paths[f"/tools/{name}"] = {
            "post": {
                "operationId": name,
                "summary": (model.__doc__ or "").strip(),
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{model.__name__}"}}},
                },
                "responses": {
                    "200": {"description": "Résultat JSON de l'outil"},
                    "422": {"description": "Arguments invalides : détail champ par champ, renvoyé au LLM"},
                    "409": {"description": "Erreur métier (PAST_DATE, UNKNOWN_STOP, NO_DIRECT_LINE…)"},
                },
            }
        }
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "TransMobil — outils de l'agent",
            "version": "1.0.0",
            "description": "Contrat des 7 outils appelés par function calling (rôle B).",
        },
        "paths": paths,
        "components": {"schemas": {m.__name__: full_json_schema(n) for n, m in TOOL_MODELS.items()}},
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dump = lambda obj: json.dumps(obj, indent=2, ensure_ascii=False) + "\n"  # noqa: E731
    (OUT / "tools_llm.json").write_text(dump(tool_specs()), encoding="utf-8")
    (OUT / "tools_full.json").write_text(dump({n: full_json_schema(n) for n in TOOL_MODELS}), encoding="utf-8")
    (OUT / "openapi_outils.json").write_text(dump(openapi()), encoding="utf-8")
    print(f"contrats écrits dans {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
