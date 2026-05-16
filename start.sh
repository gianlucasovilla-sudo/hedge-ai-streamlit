#!/bin/bash
# start.sh — Avvia sia il backend ML (Python FastAPI) che il frontend React
# Uso: ./start.sh

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "╔══════════════════════════════════════╗"
echo "║         HEDGE AI — AVVIO             ║"
echo "╚══════════════════════════════════════╝"

# 1. Backend Python API
echo ""
echo "▶ Avvio ML API (porta 8000) ..."
python3 api/app.py > /tmp/hedge_api.log 2>&1 &
API_PID=$!
echo "  PID: $API_PID  | Log: /tmp/hedge_api.log"

# Attendi che l'API sia pronta (max 15s)
for i in {1..15}; do
  sleep 1
  STATUS=$(curl -s http://localhost:8000/health 2>/dev/null | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('status',''))" 2>/dev/null)
  if [ "$STATUS" = "ok" ]; then
    echo "  ✓ ML API pronta (${i}s)"
    break
  fi
  echo "  ... attendo API ($i/15)"
done

# 2. Frontend React
echo ""
echo "▶ Avvio Frontend React (porta 5173) ..."
cd "$ROOT/hedge-ai" && npm run dev &
FE_PID=$!
echo "  PID: $FE_PID"

echo ""
echo "╔══════════════════════════════════════╗"
echo "║  Frontend  → http://localhost:5173   ║"
echo "║  ML API    → http://localhost:8000   ║"
echo "║  API Docs  → http://localhost:8000/docs ║"
echo "╚══════════════════════════════════════╝"
echo ""
echo "Premi Ctrl+C per fermare tutto."

# Trap per terminare entrambi i processi
trap "echo 'Stop...'; kill $API_PID $FE_PID 2>/dev/null; exit 0" INT TERM

wait
