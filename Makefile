.RECIPEPREFIX = >
.PHONY: infra-up llm-up infra-down logs-llm test-all serve-forecast serve-tabular serve-documents serve-gateway serve-web app-up app-down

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

serve-gateway:
> set -a && . ./.env && set +a && cd apps/gateway-api && PYTHONPATH=. uv run uvicorn app.main:app --host 0.0.0.0 --port 8080

serve-web:
> cd apps/web-chat && npm run dev

test-all:
> cd packages/shared-contracts && uv run pytest -v
> cd services/svc-forecasting && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run pytest -v
> cd services/svc-tabular && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run pytest -v
> cd services/svc-documents && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. uv run pytest -v
> cd apps/gateway-api && PYTHONPATH=. uv run pytest -v

app-up:
> ./scripts/app-up.sh

app-down:
> ./scripts/app-down.sh
