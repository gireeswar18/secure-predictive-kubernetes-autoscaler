"""FastAPI application exposing the Continuous Rolling-Window Bitbrains BiLSTM Prediction Service."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
import uvicorn

from src.prediction_service.service import PredictionCycleError, PredictionServiceRuntime


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
log = logging.getLogger("bilstm-prediction-service")


def create_app(runtime: Optional[PredictionServiceRuntime] = None) -> FastAPI:
    """Construct the FastAPI app bound to a PredictionServiceRuntime instance."""
    rt = runtime or PredictionServiceRuntime()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if rt.rolling_enabled:
            rt.start_rolling_loop()
        try:
            yield
        finally:
            rt.stop_rolling_loop()

    app = FastAPI(
        title="Bitbrains BiLSTM CPU Prediction Service",
        version="1.1.0",
        description="Continuous rolling-window Kubernetes CPU forecasting using outputs/bitbrains_bilstm.",
        lifespan=lifespan,
    )
    app.state.runtime = rt

    @app.get("/healthz")
    async def healthz():
        payload = rt.health()
        status_code = 200 if payload["model_loaded"] else 503
        return JSONResponse(status_code=status_code, content=payload)

    @app.get("/api/prediction/status")
    def prediction_status(end_ts: Optional[int] = Query(default=None)):
        return rt.probe_status(end_ts=end_ts)

    @app.get("/api/prediction/latest")
    def prediction_latest():
        return rt.get_latest()

    @app.post("/api/prediction/run")
    def prediction_run(
        end_ts: Optional[int] = Query(default=None),
        force: bool = Query(default=False),
    ):
        try:
            record, dup_skipped = rt.run_prediction_cycle(end_ts=end_ts, force=force)
            return {**record.to_dict(), "duplicate_skipped": dup_skipped}
        except PredictionCycleError as exc:
            log.warning("Prediction cycle rejected (%s): %s", exc.state, exc.message)
            raise HTTPException(
                status_code=exc.http_status,
                detail={
                    "status": exc.state,
                    "error": exc.message,
                    "model_tag": rt.model_tag,
                },
            ) from exc

    @app.get("/api/prediction/history")
    def prediction_history(limit: int = Query(default=50, ge=1, le=500)):
        return rt.get_history(limit=limit)

    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        "src.prediction_service.app:app",
        host=os.getenv("PREDICTION_HOST", "0.0.0.0"),
        port=int(os.getenv("PREDICTION_PORT", "8004")),
        log_level=os.getenv("LOG_LEVEL", "info"),
    )
