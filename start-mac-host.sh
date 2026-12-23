#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8787}"
HOST="${HOST:-127.0.0.1}"
UVICORN_BIN="$ROOT_DIR/backend/.venv/bin/uvicorn"

if [[ ! -x "$UVICORN_BIN" ]]; then
  echo "Error: backend virtualenv not found at $UVICORN_BIN"
  echo "Run: cd backend && uv venv --python 3.12 && uv sync"
  exit 1
fi

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "Error: cloudflared not found. Install with: brew install cloudflared"
  exit 1
fi

SERVER_PID=""
TUNNEL_PID=""
TUNNEL_LOG="$(mktemp -t vqart-tunnel.XXXXXX.log)"

cleanup() {
  echo ""
  echo "Stopping VQART Mac host..."
  if [[ -n "$TUNNEL_PID" ]] && kill -0 "$TUNNEL_PID" 2>/dev/null; then
    kill "$TUNNEL_PID" 2>/dev/null || true
    wait "$TUNNEL_PID" 2>/dev/null || true
  fi
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  rm -f "$TUNNEL_LOG"
  echo "Stopped cleanly."
}
trap cleanup EXIT INT TERM

echo "============================================================"
echo "  VQART — Mac Apple Silicon Host + Cloudflare Tunnel"
echo "============================================================"
echo "Starting FastAPI inference server on http://$HOST:$PORT ..."

PYTORCH_ENABLE_MPS_FALLBACK=1 \
  "$UVICORN_BIN" server:app \
  --app-dir "$ROOT_DIR/backend" \
  --host "$HOST" \
  --port "$PORT" \
  --log-level info &
SERVER_PID=$!

# Wait for /api/health
for i in $(seq 1 40); do
  if curl -sf "http://$HOST:$PORT/api/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "Server failed to start."
    exit 1
  fi
  sleep 0.5
done

if ! curl -sf "http://$HOST:$PORT/api/health" >/dev/null 2>&1; then
  echo "Timed out waiting for server health check."
  exit 1
fi

echo ""
echo "Local darkroom ready: http://$HOST:$PORT"
echo ""

if [[ -n "${CLOUDFLARED_TUNNEL_TOKEN:-}" ]]; then
  echo "Starting persistent Cloudflare named tunnel..."
  cloudflared tunnel --no-autoupdate run --token "$CLOUDFLARED_TUNNEL_TOKEN" >"$TUNNEL_LOG" 2>&1 &
  TUNNEL_PID=$!
  echo "Named tunnel running (logs: $TUNNEL_LOG)."
  echo "Press Ctrl+C to stop both server and tunnel."
  wait "$SERVER_PID"
else
  echo "Opening zero-config Cloudflare quick tunnel..."
  cloudflared tunnel --no-autoupdate --url "http://$HOST:$PORT" >"$TUNNEL_LOG" 2>&1 &
  TUNNEL_PID=$!

  TUNNEL_URL=""
  for i in $(seq 1 40); do
    if grep -qE "https://[a-zA-Z0-9-]+\.trycloudflare\.com" "$TUNNEL_LOG"; then
      TUNNEL_URL="$(grep -oE "https://[a-zA-Z0-9-]+\.trycloudflare\.com" "$TUNNEL_LOG" | head -n 1)"
      break
    fi
    if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
      echo "cloudflared exited unexpectedly:"
      cat "$TUNNEL_LOG"
      exit 1
    fi
    sleep 0.5
  done

  echo ""
  echo "============================================================"
  if [[ -n "$TUNNEL_URL" ]]; then
    echo "  LIVE PUBLIC TUNNEL URL:"
    echo "  $TUNNEL_URL"
    echo ""
    echo "  Option A (Instant): Open your Vercel site -> click the"
    echo "    Engine pill (top right) -> paste this URL."
    echo ""
    echo "  Option B (Server Proxy): Set BACKEND_URL=$TUNNEL_URL"
    echo "    in Vercel Project Settings -> Environment Variables."
  else
    echo "  Tunnel started — check $TUNNEL_LOG for the trycloudflare.com URL."
  fi
  echo "============================================================"
  echo "Keep this terminal open while generating. Press Ctrl+C to stop."
  wait "$SERVER_PID"
fi
