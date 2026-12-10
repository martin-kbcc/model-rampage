#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p .logs

set -a && source .env && set +a

echo "[1/6] Starting Docker infra + GPU-0 vLLM Concierge (${CONCIERGE_LLM_MODEL})..."
docker compose --env-file .env -f infra/docker-compose.local.yml --profile llm up -d

start_bg() {
  local name="$1"
  local dir="$2"
  shift 2

  if [ -f ".logs/${name}.pid" ]; then
    local old_pid
    old_pid="$(cat ".logs/${name}.pid")"
    if kill -0 "$old_pid" 2>/dev/null; then
      echo "  -> ${name} already running (PID ${old_pid})"
      return
    fi
    rm -f ".logs/${name}.pid"
  fi

  (
    cd "$dir"
    nohup env "$@" > "$ROOT_DIR/.logs/${name}.log" 2>&1 &
    echo $! > "$ROOT_DIR/.logs/${name}.pid"
  )
  sleep 1
  local new_pid
  new_pid="$(cat ".logs/${name}.pid")"
  if kill -0 "$new_pid" 2>/dev/null; then
    echo "  -> started ${name} (PID ${new_pid})"
  else
    echo "  [ERROR] ${name} failed to start. Log output:"
    cat "$ROOT_DIR/.logs/${name}.log"
    exit 1
  fi
}

echo "[2/6] Starting GPU-1 Chronos-3 Forecasting Service (:3001)..."
start_bg "svc-forecasting" "services/svc-forecasting" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3001

echo "[3/6] Starting GPU-1 TabICLv2 Tabular Service (:3002)..."
start_bg "svc-tabular" "services/svc-tabular" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3002

echo "[4/6] Starting GPU-1 Docling Document-to-Parquet Service (:3003)..."
start_bg "svc-documents" "services/svc-documents" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3003

echo "[5/6] Starting Concierge Gateway API (:8080)..."
start_bg "gateway-api" "apps/gateway-api" \
  PYTHONPATH=. uv run uvicorn app.main:app --host 0.0.0.0 --port 8080

echo "[6/6] Starting Next.js Split-Pane Web UI (:3000)..."
start_bg "web-chat" "apps/web-chat" \
  ./node_modules/.bin/next start -p 3000

echo ""
echo "Waiting for HTTP endpoints (:3001, :3002, :3003, :8080, :3000)..."
check_endpoint() {
  local name="$1" url="$2"
  for _ in $(seq 1 30); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      echo "  [OK] ${name} (${url})"
      return 0
    fi
    sleep 1
  done
  echo "  [FAIL] ${name} did not respond at ${url}. Recent logs:"
  tail -n 25 ".logs/${name}.log" || true
  exit 1
}

check_endpoint "svc-forecasting" "http://127.0.0.1:3001/v1/capabilities"
check_endpoint "svc-tabular" "http://127.0.0.1:3002/v1/capabilities"
check_endpoint "svc-documents" "http://127.0.0.1:3003/v1/capabilities"
check_endpoint "gateway-api" "http://127.0.0.1:8080/healthz"
check_endpoint "web-chat" "http://127.0.0.1:3000"

echo ""
echo "=================================================================="
echo " All services online -> http://localhost:3000"
echo " GPU-0 vLLM status   -> make logs-llm"
echo "=================================================================="
