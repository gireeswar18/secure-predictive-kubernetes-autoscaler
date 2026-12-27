FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HOME=/tmp \
    TMPDIR=/tmp \
    AUTOSCALER_HOST=0.0.0.0 \
    AUTOSCALER_PORT=8005

WORKDIR /app

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0"

COPY src/autoscaler_service/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r ./requirements.txt

RUN mkdir -p ./src && touch ./src/__init__.py

COPY src/autoscaler/ ./src/autoscaler/
COPY src/autoscaler_service/ ./src/autoscaler_service/

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin appuser \
    && chown -R 10001:10001 /app

USER 10001:10001

EXPOSE 8005

CMD ["python", "-m", "src.autoscaler_service.app"]
