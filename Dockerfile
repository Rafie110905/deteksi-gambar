# syntax=docker/dockerfile:1

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_PORT=8091 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Dependensi sistem minimal untuk OpenCV headless, scikit-learn (OpenMP), dan audio/video WebRTC
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Buat user non-root dan folder data persisten dengan kepemilikan yang tepat
RUN groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data/captures \
    && chown -R appuser:appuser /app

# Salin kode aplikasi, aset audio, dan dataset bawaan
COPY --chown=appuser:appuser .streamlit/ ./.streamlit/
COPY --chown=appuser:appuser assets/ ./assets/
COPY --chown=appuser:appuser core/ ./core/
COPY --chown=appuser:appuser ui/ ./ui/
COPY --chown=appuser:appuser streamlit_app.py ./
COPY --chown=appuser:appuser dataset_sepatu_fitur_lengkap.csv dataset_sepatu_dengan_id.csv dataset_base.json dataset.json config.json log.json ./

USER appuser

EXPOSE 8091

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8091/_stcore/health', timeout=3); assert r.status == 200" || exit 1

CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8091", "--server.address=0.0.0.0", "--server.headless=true"]
