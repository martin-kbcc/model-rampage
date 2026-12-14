#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p .logs

set -a && source .env && set +a

echo "[1/18] Starting Docker infra + GPU-0 vLLM Concierge (${CONCIERGE_LLM_MODEL})..."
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

echo "[2/18] Starting GPU-1 Chronos-3 Forecasting Service (:3001)..."
start_bg "svc-forecasting" "services/svc-forecasting" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3001

echo "[3/18] Starting GPU-1 TabICLv2 Tabular Service (:3002)..."
start_bg "svc-tabular" "services/svc-tabular" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3002

echo "[4/18] Starting GPU-1 Docling Document-to-Parquet Service (:3003)..."
start_bg "svc-documents" "services/svc-documents" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3003

echo "[5/18] Starting GPU-1 Anomalib Visual Defect Service (:3004)..."
start_bg "svc-vision-anomaly" "services/svc-vision-anomaly" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3004

echo "[6/18] Starting GPU-1 Grounded SAM 2.1 Segmentation Service (:3005)..."
start_bg "svc-vision-segment" "services/svc-vision-segment" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3005

echo "[7/18] Starting GPU-1 Microsoft MoGe-2 Metric 3D Geometry Service (:3006)..."
start_bg "svc-geometry-3d" "services/svc-geometry-3d" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3006

echo "[8/18] Starting GPU-1 Datadog Toto Multivariate Telemetry Service (:3007)..."
start_bg "svc-telemetry" "services/svc-telemetry" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3007

echo "[9/18] Starting GPU-1 RelICL Multi-Table Relational Service (:3008)..."
start_bg "svc-relational" "services/svc-relational" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3008

echo "[10/18] Starting GPU-1 NASA/IBM Prithvi-EO-2.0 Multispectral Service (:3009)..."
start_bg "svc-eo-spectral" "services/svc-eo-spectral" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3009

echo "[11/18] Starting GPU-1 Whisper-v3-Turbo + CLAP Audio Service (:3010)..."
start_bg "svc-audio" "services/svc-audio" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3010

echo "[12/18] Starting GPU-1 SAM 2.1 + ByteTrack Video Service (:3011)..."
start_bg "svc-video-track" "services/svc-video-track" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3011

echo "[13/18] Starting HiGHS MILP Prescriptive Optimizer Service (:3012)..."
start_bg "svc-optimizer" "services/svc-optimizer" \
  PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3012

echo "[14/18] Starting GPU-1 CausalPFN Causal Uplift Service (:3013)..."
start_bg "svc-causal" "services/svc-causal" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3013

echo "[15/18] Starting GPU-1 Qwen3 Hybrid Citation RAG Service (:3014)..."
start_bg "svc-rag" "services/svc-rag" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3014

echo "[16/18] Starting GPU-1 Qwen3-Coder-30B-A3B 4-bit Engineering Studio (:3015)..."
start_bg "svc-coder" "services/svc-coder" \
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3015

echo "[17/18] Starting Concierge Gateway API (:8080)..."
start_bg "gateway-api" "apps/gateway-api" \
  PYTHONPATH=. uv run uvicorn app.main:app --host 0.0.0.0 --port 8080

echo "[18/18] Starting Next.js Split-Pane Web UI (:3000)..."
start_bg "web-chat" "apps/web-chat" \
  ./node_modules/.bin/next start -p 3000

echo ""
echo "Waiting for HTTP endpoints (:3001..:3015, :8080, :3000)..."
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
check_endpoint "svc-vision-anomaly" "http://127.0.0.1:3004/v1/capabilities"
check_endpoint "svc-vision-segment" "http://127.0.0.1:3005/v1/capabilities"
check_endpoint "svc-geometry-3d" "http://127.0.0.1:3006/v1/capabilities"
check_endpoint "svc-telemetry" "http://127.0.0.1:3007/v1/capabilities"
check_endpoint "svc-relational" "http://127.0.0.1:3008/v1/capabilities"
check_endpoint "svc-eo-spectral" "http://127.0.0.1:3009/v1/capabilities"
check_endpoint "svc-audio" "http://127.0.0.1:3010/v1/capabilities"
check_endpoint "svc-video-track" "http://127.0.0.1:3011/v1/capabilities"
check_endpoint "svc-optimizer" "http://127.0.0.1:3012/v1/capabilities"
check_endpoint "svc-causal" "http://127.0.0.1:3013/v1/capabilities"
check_endpoint "svc-rag" "http://127.0.0.1:3014/v1/capabilities"
check_endpoint "svc-coder" "http://127.0.0.1:3015/v1/capabilities"
check_endpoint "gateway-api" "http://127.0.0.1:8080/healthz"
check_endpoint "web-chat" "http://127.0.0.1:3000"

echo ""
echo "=================================================================="
echo " All 15 Foundation Specialists + Gateway + UI online -> http://localhost:3000"
echo " GPU-0 vLLM status                             -> make logs-llm"
echo "=================================================================="
