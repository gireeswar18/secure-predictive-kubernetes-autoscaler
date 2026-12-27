"""Locust load test targeting the DDoS gateway's /compute forwarding path.

Run locally against `svc/ddos-gateway` (e.g. via `kubectl port-forward -n project-system svc/ddos-gateway 28080:8080`):
  locust -f demo/locustfile.py --host http://127.0.0.1:28080 --headless -u 2 -r 1 -t 30s
"""

from locust import HttpUser, constant_pacing, task


class GatewayCpuWorkloadUser(HttpUser):
    """Generates bounded benign CPU-intensive HTTP requests through ddos-gateway."""

    host = "http://127.0.0.1:28080"
    wait_time = constant_pacing(1.0)

    @task
    def compute_via_gateway(self) -> None:
        self.client.get("/compute?duration_ms=250&intensity=1.0", name="/compute")
