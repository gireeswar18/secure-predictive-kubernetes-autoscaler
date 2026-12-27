FROM python:3.11-slim

LABEL description="Network-Flow-Based DDoS Gateway, Model A Inference, and Traffic Generator"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends iptables \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "numpy>=1.26.0" \
    "scipy>=1.11.0" \
    "pandas>=2.2.0" \
    "scikit-learn>=1.4.0" \
    "xgboost-cpu>=2.0.0"

RUN mkdir -p ./src && touch ./src/__init__.py
COPY src/predict_flow.py ./src/predict_flow.py
COPY src/ddos_detector/ ./src/ddos_detector/
COPY outputs/models/model_A_best.json ./outputs/models/model_A_best.json
COPY outputs/features/model_A_compact_features.json ./outputs/features/model_A_compact_features.json

CMD ["python", "-m", "src.ddos_detector.gateway"]
