# Causal Lab — Space 1: 16 GB Free HF CPU Space ("Global Collector, Cleaner & Vault API")
# Target Peak RAM: ~11.0–12.2 GB (leaving ~3.8 GB OOM safety margin on 16 GB HF CPU Basic)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENV=production \
    CAUSAL_SPACE_ROLE=collector \
    CAUSAL_LOCAL_MODELS_ENABLED=false \
    HF_HOME=/app/cache/hf

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt /app/requirements.txt
COPY deploy/space1_collector/requirements-nlp.txt /app/requirements-nlp.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt && \
    pip install --no-cache-dir huggingface_hub>=0.26.0,<3.0.0

# Optional: uncomment below when enabling BGE-M3 + FinBERT + GLiNER + GGUF on 16 GB CPU Space
# RUN pip install --no-cache-dir -r /app/requirements-nlp.txt

COPY --chown=user:user . /app
RUN mkdir -p /app/data /app/cache/hf && chown -R user:user /app/data /app/cache

USER user
EXPOSE 7860

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port 7860 --workers 1"]
