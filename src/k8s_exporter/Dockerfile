FROM python:3.11-slim

LABEL description="Custom Kubernetes Metrics Exporter for Multivariate LSTM (stdlib-only)"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    EXPORTER_HOST=0.0.0.0 \
    EXPORTER_PORT=9100 \
    POLL_INTERVAL_SECONDS=15

WORKDIR /app

COPY k8s_exporter/ ./k8s_exporter/

RUN useradd --system --uid 10001 --no-create-home exporter \
    && chown -R exporter:exporter /app

USER 10001:10001

EXPOSE 9100

CMD ["python", "-m", "k8s_exporter.server"]
