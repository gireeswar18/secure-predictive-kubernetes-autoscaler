"""FastAPI Control Dashboard server (BFF + static web UI)."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from src.dashboard_backend.service import DashboardAggregator, ServiceEndpointsConfig
from src.dashboard_backend.tunnel import PortForwardManager, build_local_endpoints_env_overrides


FRONTEND_DIR = Path(__file__).resolve().parents[1] / "dashboard_frontend"


class TrafficStartRequest(BaseModel):
    mode: str = "benign"
    rate_per_sec: float = 2.0
    duration_sec: float = 15.0
    flood_pps: int = 100


class UnblockRequest(BaseModel):
    src_ip: Optional[str] = None


class ModeSwitchProxyRequest(BaseModel):
    dry_run: bool = True


def _should_manage_tunnels() -> bool:
    return os.getenv("DASHBOARD_USE_PORT_FORWARD", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def create_app(
    aggregator: Optional[DashboardAggregator] = None,
    *,
    manage_tunnels: Optional[bool] = None,
) -> FastAPI:
    agg = aggregator or DashboardAggregator()
    use_custom_agg = aggregator is not None
    use_tunnels = _should_manage_tunnels() if manage_tunnels is None else bool(manage_tunnels)

    def _sync_tunnel_endpoints(ports: dict[str, int]) -> None:
        if not use_custom_agg:
            agg.ep = ServiceEndpointsConfig(**build_local_endpoints_env_overrides(ports))

    tunnel_mgr = (
        PortForwardManager(on_endpoints_changed=_sync_tunnel_endpoints) if use_tunnels else None
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if tunnel_mgr is not None:
            tunnel_mgr.start()
        try:
            yield
        finally:
            if tunnel_mgr is not None:
                tunnel_mgr.stop()

    app = FastAPI(
        title="Kubernetes DDoS & Predictive Autoscaling Control Dashboard",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8010",
            "http://localhost:8010",
        ],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.middleware("http")
    async def no_cache_frontend(request, call_next):
        resp = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            resp.headers["Cache-Control"] = "no-store, max-age=0"
        return resp
    app.state.aggregator = agg

    @app.get("/api/dashboard/health")
    def dashboard_health():
        return agg.get_health()

    @app.get("/api/dashboard/overview")
    def dashboard_overview():
        return agg.get_overview()

    @app.get("/api/dashboard/security")
    def dashboard_security():
        return agg.get_security()

    @app.get("/api/dashboard/monitoring")
    def dashboard_monitoring(range_key: str = Query(default="3h", alias="range")):
        return agg.get_monitoring(range_key=range_key)

    @app.get("/api/dashboard/predictions")
    def dashboard_predictions():
        return agg.get_predictions()

    @app.get("/api/dashboard/autoscaling")
    def dashboard_autoscaling():
        return agg.get_autoscaling()

    @app.get("/api/dashboard/pods")
    def dashboard_pods():
        return agg.get_pods()

    @app.get("/api/dashboard/opa")
    def dashboard_opa():
        return agg.get_opa()

    @app.get("/api/dashboard/events")
    def dashboard_events(
        component: Optional[str] = Query(default=None),
        event_type: Optional[str] = Query(default=None),
        severity: Optional[str] = Query(default=None),
        limit: int = Query(default=150, ge=1, le=500),
    ):
        return agg.get_events(
            component=component,
            event_type=event_type,
            severity=severity,
            limit=limit,
        )

    @app.get("/api/dashboard/controls")
    def dashboard_controls():
        return agg.get_controls()

    @app.post("/api/dashboard/actions/autoscaler/cycle")
    def action_cycle():
        code, body = agg.action_autoscaler_cycle()
        return JSONResponse(status_code=code, content=body)

    @app.post("/api/dashboard/actions/autoscaler/mode")
    def action_mode(
        req: ModeSwitchProxyRequest,
        authorization: Optional[str] = Header(default=None),
    ):
        code, body = agg.action_autoscaler_mode(dry_run=req.dry_run, authorization=authorization)
        return JSONResponse(status_code=code, content=body)

    @app.post("/api/dashboard/actions/prediction/run")
    def action_prediction_run(force: bool = Query(default=False)):
        code, body = agg.action_prediction_run(force=force)
        return JSONResponse(status_code=code, content=body)

    @app.post("/api/dashboard/actions/traffic/start")
    def action_traffic_start(req: TrafficStartRequest):
        code, body = agg.action_traffic_start(
            mode=req.mode,
            rate_per_sec=req.rate_per_sec,
            duration_sec=req.duration_sec,
            flood_pps=req.flood_pps,
        )
        return JSONResponse(status_code=code, content=body)

    @app.post("/api/dashboard/actions/traffic/stop")
    def action_traffic_stop():
        code, body = agg.action_traffic_stop()
        return JSONResponse(status_code=code, content=body)

    @app.post("/api/dashboard/actions/mitigation/unblock")
    def action_unblock(req: UnblockRequest):
        code, body = agg.action_mitigation_unblock(src_ip=req.src_ip)
        return JSONResponse(status_code=code, content=body)

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

        @app.get("/")
        def serve_index():
            return FileResponse(str(FRONTEND_DIR / "index.html"))

    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        "src.dashboard_backend.app:app",
        host=os.getenv("DASHBOARD_HOST", "127.0.0.1"),
        port=int(os.getenv("DASHBOARD_PORT", "8010")),
        log_level=os.getenv("LOG_LEVEL", "info"),
    )
