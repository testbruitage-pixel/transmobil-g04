FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# LightGBM a besoin de libgomp1 ; curl sert aux contrôles de santé.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Dépendances d'abord (couche mise en cache), puis le code (CPU uniquement, aucun GPU requis).
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --upgrade pip && pip install ".[dashboard,models]"

COPY config/ ./config/
COPY dashboard/ ./dashboard/
COPY .streamlit/ ./.streamlit/
COPY data/raw/ ./data/raw/

RUN mkdir -p /app/artifacts /app/data_store /app/data/processed /app/logs

EXPOSE 8000 8501
CMD ["uvicorn", "transmobil.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
