#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

for pidfile in .logs/*.pid; do
  [ -e "$pidfile" ] || continue
  pid="$(cat "$pidfile")"
  name="$(basename "$pidfile" .pid)"
  pkill -P "$pid" 2>/dev/null || true
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null && echo "Stopped ${name} (PID ${pid})"
  fi
  rm -f "$pidfile"
done

for port in 3000 3001 3002 3003 8080; do
  pids="$(ss -H -lptn "sport = :${port}" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u || true)"
  if [ -n "$pids" ]; then
    echo "$pids" | xargs -r kill -9 2>/dev/null || true
    echo "Freed orphaned process on :${port} (PID ${pids})"
  elif [ -n "$(ss -H -ltn "sport = :${port}" 2>/dev/null)" ]; then
    echo "[WARN] Port :${port} is held by a root/Docker process. Run: sudo fuser -k ${port}/tcp"
  fi
done
sleep 1
