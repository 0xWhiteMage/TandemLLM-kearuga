#!/bin/bash
# Start / stop / status for the TandemEngine on-demand OCR REST gateway (co-resident beside :8000).
# Usage:
#   ops/ocr-gateway.sh start   [extra args...]
#   ops/ocr-gateway.sh stop
#   ops/ocr-gateway.sh restart [extra args...]
#   ops/ocr-gateway.sh status
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
PY="${OCR_GW_PYTHON:-${PY:-python3}}"
HOST="${OCR_GW_HOST:-0.0.0.0}"
PORT="${OCR_GW_PORT:-8100}"
RUN_DIR="${OCR_GW_RUN_DIR:-$REPO/run/ocr-gateway}"
LOG_DIR="${OCR_GW_LOG_DIR:-$REPO/logs/ocr-gateway}"
PID_FILE="$RUN_DIR/gateway.pid"
LOG_FILE="$LOG_DIR/gateway.log"
mkdir -p "$RUN_DIR" "$LOG_DIR"

alive() {
    [ -f "$PID_FILE" ] || return 1
    local pid; pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

do_start() {
    if alive; then
        echo "[ocr-gw] already running (pid $(cat "$PID_FILE")) on $HOST:$PORT"
        return 0
    fi
    echo "[ocr-gw] starting on $HOST:$PORT (max_loaded=${OCR_MAX_LOADED:-2}, idle=${OCR_IDLE_TIMEOUT_S:-3600}s)"
    (
        cd "$REPO"
        export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
        exec setsid nohup "$PY" -u server/ocr_gateway.py --host "$HOST" --port "$PORT" --log-dir "$LOG_DIR" "$@" \
            >>"$LOG_FILE" 2>&1 < /dev/null
    ) &
    local pid=$!
    echo "$pid" > "$PID_FILE"
    for _ in $(seq 1 40); do
        if curl -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            echo "[ocr-gw] healthy (pid $pid) -> http://${HOST}:${PORT}"
            return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "[ocr-gw] failed to start; log tail:"
            tail -20 "$LOG_FILE"
            rm -f "$PID_FILE"
            return 1
        fi
        sleep 0.25
    done
    echo "[ocr-gw] timed out waiting for health on :$PORT"
    tail -20 "$LOG_FILE"
    return 1
}

do_stop() {
    if ! alive; then
        rm -f "$PID_FILE"
        echo "[ocr-gw] not running"
        return 0
    fi
    local pid; pid="$(cat "$PID_FILE")"
    echo "[ocr-gw] stopping pid $pid (and all peer OCR workers)"
    kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 40); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.5
    done
    if kill -0 "$pid" 2>/dev/null; then
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
    echo "[ocr-gw] stopped"
}

case "${1:-status}" in
    start) shift; do_start "$@" ;;
    stop) do_stop ;;
    restart) shift; do_stop; do_start "$@" ;;
    status)
        if alive; then
            echo "[ocr-gw] running pid=$(cat "$PID_FILE")"
            curl -s -m 3 "http://127.0.0.1:${PORT}/v1/ocr/status" | python3 -m json.tool 2>/dev/null || true
        else
            echo "[ocr-gw] stopped"
            exit 1
        fi
        ;;
    *) echo "usage: $0 {start|stop|restart|status}" >&2; exit 2 ;;
esac
