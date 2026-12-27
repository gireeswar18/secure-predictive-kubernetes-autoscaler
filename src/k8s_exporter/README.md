# Custom Kubernetes Metrics Exporter (`k8s_exporter`)

Standalone Prometheus metrics exporter for the Multivariate LSTM CPU prediction pipeline (`k8s_lstm`).
Collects metrics strictly from native Kubernetes & kubelet endpoints (`/stats/summary`, `/metrics/resource`, `/metrics/cadvisor`, and `/api/v1/pods`) **without** `kube-state-metrics` or external agents.

## Exposed Metrics

| Metric | Type | Labels | Description |
|---|---|---|---|
| `cpu_util_percent` | `gauge` | `namespace`, `pod`, `container` | CPU utilization `%` from counter deltas divided by CPU `requests` (fallback `limits`). |
| `mem_util_percent` | `gauge` | `namespace`, `pod`, `container` | Memory working-set `%` divided by memory `limits` (fallback `requests`). |
| `net_in_bps` | `gauge` | `namespace`, `pod`, `container` | Pod incoming network bytes/sec from `/stats/summary` `rxBytes` deltas. |
| `net_out_bps` | `gauge` | `namespace`, `pod`, `container` | Pod outgoing network bytes/sec from `/stats/summary` `txBytes` deltas. |
| `disk_read_bytes_per_sec` | `gauge` | `namespace`, `pod`, `container` | Container block/filesystem read bytes/sec from kubelet `/metrics/cadvisor` `container_fs_reads_bytes_total` deltas. |
| `disk_write_bytes_per_sec` | `gauge` | `namespace`, `pod`, `container` | Container block/filesystem write bytes/sec from kubelet `/metrics/cadvisor` `container_fs_writes_bytes_total` deltas. |
| `k8s_exporter_up` | `gauge` | — | `1` when the latest collection cycle succeeded, `0` otherwise. |
| `k8s_exporter_scrape_errors_total` | `counter` | — | Cumulative count of failed collection cycles. |
| `k8s_exporter_scrape_duration_seconds` | `gauge` | — | Duration of the last 15s polling cycle. |
| `k8s_exporter_skipped_containers_total` | `counter` | `reason` | Containers skipped due to missing CPU/memory requests & limits. |

---

## Deployment Steps (When Ready to Deploy)

Run all commands from `Implementation/LSTM Model/`:

### 1. Build and Load Image into Minikube
```powershell
docker build -f k8s_exporter/Dockerfile -t k8s-metrics-exporter:latest .
minikube image load k8s-metrics-exporter:latest
```

### 2. Deploy Exporter RBAC, Deployment, and ClusterIP Service
```powershell
kubectl apply -f k8s_exporter/manifests/rbac.yaml
kubectl apply -f k8s_exporter/manifests/deployment.yaml
kubectl rollout status deployment/k8s-metrics-exporter -n default
```

### 3. Update Existing Prometheus Config & Enable >=72h Persistent Retention
Update `ConfigMap/prometheus-config` (removes the old dead `lstm-metric-exporter` target while keeping `prometheus` and `kubernetes-pods` annotation discovery):
```powershell
kubectl apply -f k8s_exporter/manifests/prometheus-config.yaml
```

Create the 5Gi PVC and patch the retained `Deployment/prometheus` for 72h TSDB retention on `/prometheus`:
```powershell
kubectl apply -f k8s_exporter/manifests/prometheus-pvc.yaml
kubectl patch deployment prometheus -n default --type=strategic --patch-file k8s_exporter/manifests/prometheus-storage-patch.yaml
kubectl rollout status deployment/prometheus -n default
```

---

## Verification Commands

### 1. Check Exporter Pod, Logs, and Endpoints
```powershell
kubectl get pods,svc -n default -l app=k8s-metrics-exporter
kubectl logs deployment/k8s-metrics-exporter -n default --tail=30
kubectl get --raw "/api/v1/namespaces/default/services/k8s-metrics-exporter:9100/proxy/healthz"
kubectl get --raw "/api/v1/namespaces/default/services/k8s-metrics-exporter:9100/proxy/metrics"
```

### 2. Verify Prometheus Target Discovery & Series Ingestion
```powershell
kubectl get --raw "/api/v1/namespaces/default/services/prometheus:9090/proxy/api/v1/targets"
kubectl get --raw "/api/v1/namespaces/default/services/prometheus:9090/proxy/api/v1/query?query=cpu_util_percent"
kubectl get --raw "/api/v1/namespaces/default/services/prometheus:9090/proxy/api/v1/query?query=mem_util_percent"
kubectl get --raw "/api/v1/namespaces/default/services/prometheus:9090/proxy/api/v1/query?query=net_in_bps"
kubectl get --raw "/api/v1/namespaces/default/services/prometheus:9090/proxy/api/v1/query?query=net_out_bps"
kubectl get --raw "/api/v1/namespaces/default/services/prometheus:9090/proxy/api/v1/status/runtimeinfo"
```
Confirm `"storageRetention":"72h"` in `runtimeinfo` and `health: "up"` in `targets` (note: rate metrics `cpu_util_percent`, `net_in_bps`, `net_out_bps` appear after two 15s polling cycles, ~30s after startup).

### 3. Port-Forward Prometheus & Grafana for Host Collection / Visualization
```powershell
# Terminal 1: expose Prometheus for k8s_lstm.pipeline
kubectl port-forward -n default svc/prometheus 9090:9090

# Terminal 2 (optional): expose Grafana UI (http://localhost:3000)
kubectl port-forward -n default svc/grafana 3000:3000
```

### 4. Sample Grafana PromQL Queries
- **Container CPU Utilization (%)**: `cpu_util_percent{namespace="default"}`
- **Container Memory Utilization (%)**: `mem_util_percent{namespace="default"}`
- **Pod Network In (KB/s)**: `max by (namespace, pod) (net_in_bps{namespace="default"}) / 1024`
- **Pod Network Out (KB/s)**: `max by (namespace, pod) (net_out_bps{namespace="default"}) / 1024`
- **Exporter Health**: `k8s_exporter_up`

### 5. Run Standalone LSTM Pipeline (Once >= 2h / 72h Data Is Collected)
```powershell
python -m k8s_lstm.pipeline run --prometheus-url http://localhost:9090 --namespace default --hours 72
```
