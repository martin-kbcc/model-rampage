#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PATH="$HOME/.local/bin:$PATH"

if [ -f .env ]; then
  set -a && source .env && set +a
fi

cd "$ROOT_DIR/apps/gateway-api"
PYTHONPATH=. uv run python -m app.mlops.workspace_reset "$@"
