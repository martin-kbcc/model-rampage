#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p .logs

set -a && source .env && set +a

echo "[1/5] Starting Docker infra + GPU-0 vLLM Concierge (${CONCIERGE_LLM_MODEL})..."
docker compose --env-file .env -f infra/docker-compose.local.yml --profile llm up -d

start_bg() {
  local name="$1" dir="$2" cmd="$3"
  if [ -f ".logs/${name}.pid" ] && kill -0 "$(cat ".logs/${name}.pid")" 2>/dev/null; then
    echo "  -> ${name} already running (PID $(cat ".logs/${name}.pid"))"
    return
  fi
  (cd "$dir" && eval "nohup $cmd > \"$ROOT_DIR/.logs/${name}.log\" 2>&1 & echo \$! > \"$ROOT_DIR/.logs/${name}.pid\"")
  echo "  -> started ${name} (PID $(cat ".logs/${name}.pid"))"
}

echo "[2/5] Starting GPU-1 Chronos-3 Forecasting Service (:3001)..."
start_bg "svc-forecasting" "services/svc-forecasting" \
  "CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3001"

echo "[3/5] Starting GPU-1 TabICLv2 Tabular Service (:3002)..."
start_bg "svc-tabular" "services/svc-tabular" \
  "CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3002"

echo "[4/5] Starting Concierge Gateway API (:8080)..."
start_bg "gateway-api" "apps/gateway-api" \
  "PYTHONPATH=. uv run uvicorn app.main:app --host 0.0.0.0 --port 8080"

echo "[5/5] Starting Next.js Split-Pane Web UI (:3000)..."
start_bg "web-chat" "apps/web-chat" "npm run start"

echo ""
echo "Waiting for HTTP services (:3001, :3002, :8080, :3000)..."
for port in 3001 3002 8080 3000; do
  for _ in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:${port}" >/dev/null 2>&1 || \
       curl -fsS "http://127.0.0.1:${port}/v1/capabilities" >/dev/null 2>&1 || \
       curl -fsS "http://127.0.0.1:${port}/healthz" >/dev/null 2>&1; then
      echo "  [OK] Port ${port} online"
      break
    fi
    sleep 1
  done
done

echo ""
echo "=================================================================="
echo " Web UI Ready -> http://localhost:3000"
echo " Gateway Health -> http://localhost:8080/healthz"
echo " GPU-0 vLLM Logs (first download takes ~1-2m): make logs-llm"
echo "=================================================================="
