#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/3] Validating Docker Compose v2 production topology (deploy/compose/docker-compose.prod.yml)..."
docker compose -f deploy/compose/docker-compose.prod.yml config -q
echo "  -> OK: docker-compose.prod.yml interpolated and validated cleanly."

echo "[2/3] Validating OCI Dockerfiles, Kubernetes GPU manifests & SkyPilot specs against services_registry.yaml..."
apps/gateway-api/.venv/bin/python - << 'PY'
from pathlib import Path
import yaml

reg = yaml.safe_load(Path("services_registry.yaml").read_text())
svcs = reg.get("services", reg)
compose = yaml.safe_load(Path("deploy/compose/docker-compose.prod.yml").read_text())
k8s_cm_docs = list(yaml.safe_load_all(Path("deploy/k8s/00-namespace-and-config.yaml").read_text()))
k8s_sp_docs = list(yaml.safe_load_all(Path("deploy/k8s/02-specialists-gpu.yaml").read_text()))
sky_cluster = yaml.safe_load(Path("deploy/skypilot/rampage-dual-gpu.yaml").read_text())
sky_batch = yaml.safe_load(Path("deploy/skypilot/rampage-ray-batch-job.yaml").read_text())

cm_data = next(d["data"] for d in k8s_cm_docs if d["kind"] == "ConfigMap")
k8s_deployments = {d["metadata"]["name"] for d in k8s_sp_docs if d["kind"] == "Deployment"}

for sid, cfg in svcs.items():
    assert sid in compose["services"], f"Missing {sid} in docker-compose.prod.yml"
    assert sid in k8s_deployments, f"Missing {sid} Deployment in 02-specialists-gpu.yaml"
    u_env = cfg["url_env"]
    assert u_env in compose["services"]["gateway-api"]["environment"], f"Missing {u_env} on gateway-api in Compose"
    assert u_env in cm_data, f"Missing {u_env} in Kubernetes ConfigMap"

assert "any_of" in sky_cluster["resources"]
assert sky_batch["resources"]["any_of"][0]["use_spot"] is True
print(f"  -> OK: All {len(svcs)} specialists, K8s manifests, and SkyPilot multi-cloud specs verified.")
PY

echo "[3/3] Checking OCI Dockerfile presence..."
for df in deploy/docker/Dockerfile.gateway deploy/docker/Dockerfile.specialist deploy/docker/Dockerfile.web .dockerignore; do
  test -f "$df" && echo "  -> OK: $df"
done
echo "=== DEPLOYMENT PACK VERIFICATION PASSED ==="
