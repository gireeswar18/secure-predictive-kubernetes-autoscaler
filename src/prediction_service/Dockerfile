FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HOME=/tmp \
    TMPDIR=/tmp \
    PREDICTION_HOST=0.0.0.0 \
    PREDICTION_PORT=8004

WORKDIR /app

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0"

COPY src/prediction_service/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r ./requirements.txt

RUN mkdir -p ./src ./outputs/bitbrains_bilstm && touch ./src/__init__.py

COPY src/autoscaler/ ./src/autoscaler/
COPY src/prediction_service/ ./src/prediction_service/
COPY outputs/bitbrains_bilstm/config.json ./outputs/bitbrains_bilstm/config.json
COPY outputs/bitbrains_bilstm/model_checkpoint.pt ./outputs/bitbrains_bilstm/model_checkpoint.pt
COPY outputs/bitbrains_bilstm/scaler_x.joblib ./outputs/bitbrains_bilstm/scaler_x.joblib
COPY outputs/bitbrains_bilstm/scaler_y.joblib ./outputs/bitbrains_bilstm/scaler_y.joblib

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin appuser \
    && chown -R 10001:10001 /app

USER 10001:10001

EXPOSE 8004

CMD ["python", "-m", "src.prediction_service.app"]
