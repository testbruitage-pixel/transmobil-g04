PY ?= python
export PYTHONPATH := src

.PHONY: data train calibrate evaluate agent-eval serve api dashboard replay test lint contracts all

# Chaîne reproductible imposée : make data train calibrate evaluate -> metrics.json
all: data train calibrate evaluate

# --- Rôle A (Yaye Dienaba SENE) ----------------------------------------------------------------
data:                       ## nettoyage + validation Pandera + flux simulé des mois 10-12
	$(PY) -m transmobil.data.dataset

train:                      ## QuantReg, LightGBM (Optuna 30 essais), QRF -> artifacts/
	$(PY) -m transmobil.quantile.train

api:                        ## API FastAPI seule
	$(PY) -m uvicorn transmobil.api.main:app --port 8000

replay:                     ## rejeu des mois 10-12 dans /predict et /feedback (API lancée)
	$(PY) -m transmobil.api.replay --api-url http://localhost:8000

# --- Rôle B (Juanito TRESOR) -------------------------------------------------------------------
calibrate:                  ## CQR Mondrian + ACI -> artifacts/conformal/service.pkl
	$(PY) -m transmobil.conformal.pipeline calibrate

evaluate:                   ## métriques d'intervalles, figures, metrics.json
	$(PY) -m transmobil.conformal.pipeline evaluate

agent-eval:                 ## 40 scénarios sur le modèle API puis le modèle local
	$(PY) -m transmobil.agent.evaluation --provider gemini
	$(PY) -m transmobil.agent.evaluation --provider ollama

contracts:
	$(PY) scripts/export_tool_contract.py

# --- Commun ------------------------------------------------------------------------------------
dashboard:
	$(PY) -m streamlit run dashboard/app.py

serve:                      ## API + tableau de bord (équivalent local de docker compose up)
	$(PY) -m uvicorn transmobil.api.main:app --port 8000 & $(PY) -m streamlit run dashboard/app.py

test:
	$(PY) -m pytest --cov=transmobil --cov-report=term-missing

lint:
	$(PY) -m ruff check src tests dashboard scripts
	$(PY) -m mypy
