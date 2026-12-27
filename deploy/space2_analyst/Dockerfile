# Causal Lab — Space 2: 16 GB Free HF CPU Space ("Deep Causal Analysis, Historical Analog & Trust Lab")
# Target Peak RAM: ~11.2 GB (leaving ~4.8 GB OOM safety margin on 16 GB HF CPU Basic)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENV=production \
    CAUSAL_SPACE_ROLE=analyst \
    CAUSAL_LOCAL_MODELS_ENABLED=false \
    HF_HOME=/app/cache/hf

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt /app/requirements.txt
COPY deploy/space2_analyst/requirements-analyst.txt /app/requirements-analyst.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt && \
    pip install --no-cache-dir huggingface_hub>=0.26.0,<3.0.0

# Optional: uncomment below for nightly batch Qwen3-8B Q4 GGUF (load -> run -> unload)
# RUN pip install --no-cache-dir -r /app/requirements-analyst.txt

COPY --chown=user:user . /app
RUN mkdir -p /app/data /app/cache/hf && chown -R user:user /app/data /app/cache

USER user
EXPOSE 7860

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port 7860 --workers 1"]
