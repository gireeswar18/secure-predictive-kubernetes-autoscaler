"""FastAPI application exposing the Predictive Autoscaler service."""

from __future__ import annotations

import logging
import os
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel
import uvicorn

from src.autoscaler_service.service import (
    AutoscalerServiceRuntime,
    CycleConflictError,
    ModeAuthError,
    ModeForbiddenError,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)


class ModeSwitchRequest(BaseModel):
    dry_run: bool = True


def _extract_bearer(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return authorization.strip()


def create_app(runtime: Optional[AutoscalerServiceRuntime] = None) -> FastAPI:
    rt = runtime or AutoscalerServiceRuntime()
    app = FastAPI(
        title="Predictive Autoscaler Controller Service",
        version="1.0.0",
        description="Orchestrates BiLSTM Prediction -> ScalingPolicyEngine -> OPA -> CustomAutoscaler.",
    )
    app.state.runtime = rt

    @app.get("/healthz")
    async def healthz():
        return rt.health()

    @app.get("/api/autoscaler/status")
    def autoscaler_status():
        return rt.status()

    @app.get("/api/autoscaler/latest")
    def autoscaler_latest():
        return rt.latest()

    @app.get("/api/autoscaler/history")
    def autoscaler_history(limit: int = Query(default=50, ge=1, le=500)):
        return rt.history(limit=limit)

    @app.post("/api/autoscaler/cycle")
    def autoscaler_cycle():
        try:
            return rt.run_cycle()
        except CycleConflictError as exc:
            raise HTTPException(status_code=409, detail={"error": str(exc)}) from exc

    @app.post("/api/autoscaler/mode")
    def autoscaler_mode(
        body: ModeSwitchRequest,
        authorization: Optional[str] = Header(default=None),
    ):
        token = _extract_bearer(authorization)
        try:
            return rt.set_mode(dry_run=body.dry_run, auth_token=token)
        except ModeAuthError as exc:
            raise HTTPException(status_code=401, detail={"error": str(exc)}) from exc
        except ModeForbiddenError as exc:
            raise HTTPException(status_code=403, detail={"error": str(exc)}) from exc

    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        "src.autoscaler_service.app:app",
        host=os.getenv("AUTOSCALER_HOST", "0.0.0.0"),
        port=int(os.getenv("AUTOSCALER_PORT", "8005")),
        log_level=os.getenv("LOG_LEVEL", "info"),
    )
