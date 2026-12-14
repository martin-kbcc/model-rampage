.RECIPEPREFIX = >
.PHONY: infra-up llm-up infra-down logs-llm test-all serve-forecast serve-tabular serve-documents serve-vision serve-segment serve-geometry serve-telemetry serve-relational serve-eo serve-audio serve-video serve-optimizer serve-causal serve-rag serve-coder serve-gateway serve-web app-up app-down

infra-up:
> docker compose --env-file .env -f infra/docker-compose.local.yml up -d

llm-up:
> docker compose --env-file .env -f infra/docker-compose.local.yml --profile llm up -d

infra-down:
> docker compose --env-file .env -f infra/docker-compose.local.yml --profile llm down

logs-llm:
> docker logs -f rampage-vllm-gpu0

serve-forecast:
> cd services/svc-forecasting && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3001

serve-tabular:
> cd services/svc-tabular && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3002

serve-documents:
> cd services/svc-documents && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3003

serve-vision:
> cd services/svc-vision-anomaly && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3004

serve-segment:
> cd services/svc-vision-segment && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3005

serve-geometry:
> cd services/svc-geometry-3d && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3006

serve-telemetry:
> cd services/svc-telemetry && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3007

serve-relational:
> cd services/svc-relational && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3008

serve-eo:
> cd services/svc-eo-spectral && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3009

serve-gateway:
> set -a && . ./.env && set +a && cd apps/gateway-api && PYTHONPATH=. uv run uvicorn app.main:app --host 0.0.0.0 --port 8080

serve-web:
> cd apps/web-chat && npm run dev

test-all:
> cd packages/shared-contracts && uv run pytest -v
> cd services/svc-forecasting && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run pytest -v
> cd services/svc-tabular && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run pytest -v
> cd services/svc-documents && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run pytest -v
> cd services/svc-vision-anomaly && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run pytest -v
> cd services/svc-vision-segment && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run pytest -v
> cd services/svc-geometry-3d && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run pytest -v
> cd services/svc-telemetry && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run pytest -v
> cd services/svc-relational && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run pytest -v
> cd services/svc-eo-spectral && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run pytest -v
> cd apps/gateway-api && PYTHONPATH=. uv run pytest -v

app-up:
> ./scripts/app-up.sh

app-down:
> ./scripts/app-down.sh

reset-workspace:
> ./scripts/reset-workspace.sh --all

serve-audio:
> cd services/svc-audio && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3010

serve-video:
> cd services/svc-video-track && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3011

serve-optimizer:
> cd services/svc-optimizer && PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3012

deploy-check:
> ./scripts/validate-deploy.sh

cloud-compose-config:
> docker compose -f deploy/compose/docker-compose.prod.yml config

cloud-up:
> sky launch -c model-rampage deploy/skypilot/rampage-dual-gpu.yaml

cloud-spot-batch:
> sky jobs launch deploy/skypilot/rampage-ray-batch-job.yaml

serve-causal:
> cd services/svc-causal && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3013

serve-rag:
> cd services/svc-rag && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3014

serve-coder:
> cd services/svc-coder && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run uvicorn service:rest_app --host 0.0.0.0 --port 3015
