FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    ANONYMIZED_TELEMETRY=FALSE \
    CHROMA_TELEMETRY=FALSE

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY p1/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt

# Pre-warm all-MiniLM-L6-v2 ONNX weights during image build so runtime works 100% offline.
RUN python -c "from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2; ef = ONNXMiniLM_L6_V2(); v = ef(['Inception-of-Context offline warmup']); assert len(v) == 1 and len(v[0]) == 384, 'Embedding warmup failed'"

ENV HF_HUB_OFFLINE=1

RUN mkdir -p /workspace /data/chroma

COPY p1 /app/p1
COPY p2 /app/p2
COPY p3 /app/p3
COPY bonus /app/bonus
RUN chmod +x /app/p3/entrypoint.sh

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/status >/dev/null || exit 1

ENTRYPOINT ["/app/p3/entrypoint.sh"]
