#!/usr/bin/env bash
# Crash-resilient background launcher for OpenGP Coordinator + libp2p Circuit Relay v2 on GCP VM.
# Uses nohup + auto-restart loops + persistent relay Ed25519 key so Peer ID never changes on restart.
#
# Usage:
#   ./gcp_start_services.sh --public-ip 104.197.42.164 [--opengp-dir ~/opengp_eval_support] [--coord-port 8765] [--relay-port 4001]
#   ./gcp_start_services.sh --status
#   ./gcp_start_services.sh --stop
set -euo pipefail

OPENGP_DIR="${HOME}/opengp_eval_support"
STATE_DIR="${HOME}/opengp_gcp_services"
RELAY_KEY="${STATE_DIR}/relay.key"
PUBLIC_IP=""
COORD_PORT=8765
RELAY_PORT=4001
PLANNER="base"
ACTION="start"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --opengp-dir) OPENGP_DIR="$2"; shift 2 ;;
    --state-dir)  STATE_DIR="$2"; shift 2 ;;
    --relay-key)  RELAY_KEY="$2"; shift 2 ;;
    --public-ip)  PUBLIC_IP="$2"; shift 2 ;;
    --coord-port) COORD_PORT="$2"; shift 2 ;;
    --relay-port) RELAY_PORT="$2"; shift 2 ;;
    --planner)    PLANNER="$2"; shift 2 ;;
    --status)     ACTION="status"; shift ;;
    --stop)       ACTION="stop"; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "${STATE_DIR}/logs"
RELAY_PID_FILE="${STATE_DIR}/relay_loop.pid"
COORD_PID_FILE="${STATE_DIR}/coord_loop.pid"
RELAY_LOG="${STATE_DIR}/logs/relay.log"
COORD_LOG="${STATE_DIR}/logs/coordinator.log"

stop_loop() {
  local pidfile="$1"
  local label="$2"
  if [[ -f "${pidfile}" ]]; then
    local pid
    pid="$(cat "${pidfile}")"
    if kill -0 "${pid}" 2>/dev/null; then
      echo "[stop] Stopping ${label} supervisor (pid=${pid}) and children..."
      pkill -TERM -P "${pid}" 2>/dev/null || true
      kill -TERM "${pid}" 2>/dev/null || true
      sleep 1
      pkill -KILL -P "${pid}" 2>/dev/null || true
      kill -KILL "${pid}" 2>/dev/null || true
    fi
    rm -f "${pidfile}"
  else
    echo "[stop] No pidfile for ${label}."
  fi
}

status_loop() {
  local pidfile="$1"
  local label="$2"
  if [[ -f "${pidfile}" ]] && kill -0 "$(cat "${pidfile}")" 2>/dev/null; then
    echo "[ok]   ${label} supervisor running (pid=$(cat "${pidfile}"))"
  else
    echo "[down] ${label} supervisor NOT running"
  fi
}

if [[ "${ACTION}" == "stop" ]]; then
  stop_loop "${RELAY_PID_FILE}" "relay"
  stop_loop "${COORD_PID_FILE}" "coordinator"
  exit 0
fi

if [[ "${ACTION}" == "status" ]]; then
  status_loop "${RELAY_PID_FILE}" "relay"
  status_loop "${COORD_PID_FILE}" "coordinator"
  echo "--- Last 10 relay log lines ---"
  tail -n 10 "${RELAY_LOG}" 2>/dev/null || true
  echo "--- Last 10 coordinator log lines ---"
  tail -n 10 "${COORD_LOG}" 2>/dev/null || true
  exit 0
fi

[[ -n "${PUBLIC_IP}" ]] || { echo "Error: --public-ip <GCP_PUBLIC_IP> is required for start" >&2; exit 2; }
[[ -d "${OPENGP_DIR}/vendor/libp2p_bridge" ]] || { echo "Error: ${OPENGP_DIR} not found" >&2; exit 2; }

# 1. Build relay binary (with persistent -key support)
RELAY_BIN="${STATE_DIR}/opengp_libp2p_relay"
echo "[1/3] Building persistent-identity relay -> ${RELAY_BIN}"
(cd "${OPENGP_DIR}/vendor/libp2p_bridge" && go build -o "${RELAY_BIN}" ./cmd/relay)

# 2. Ensure coordinator venv exists
COORD_DIR="${OPENGP_DIR}/coordinator"
COORD_PY="${COORD_DIR}/.venv/bin/python"
if [[ ! -x "${COORD_PY}" ]]; then
  echo "[2/3] Creating coordinator virtualenv..."
  python3 -m venv "${COORD_DIR}/.venv"
  "${COORD_DIR}/.venv/bin/pip" install -q -r "${COORD_DIR}/requirements.txt"
else
  echo "[2/3] Using existing coordinator venv: ${COORD_PY}"
fi

# Stop any prior supervisors cleanly before restarting
stop_loop "${RELAY_PID_FILE}" "relay"
stop_loop "${COORD_PID_FILE}" "coordinator"

# 3. Start auto-restarting nohup supervisors
echo "[3/3] Starting relay & coordinator under nohup auto-restart loops..."
nohup bash -c '
  set -u
  while true; do
    echo "[$(date -Is)] [supervisor] starting opengp_libp2p_relay" >> "'"${RELAY_LOG}"'"
    "'"${RELAY_BIN}"'" -port "'"${RELAY_PORT}"'" -public-ip "'"${PUBLIC_IP}"'" -key "'"${RELAY_KEY}"'" >> "'"${RELAY_LOG}"'" 2>&1
    rc=$?
    echo "[$(date -Is)] [supervisor] relay exited rc=${rc}; restarting in 3s" >> "'"${RELAY_LOG}"'"
    sleep 3
  done
' </dev/null >/dev/null 2>&1 &
echo $! > "${RELAY_PID_FILE}"

nohup bash -c '
  set -u
  cd "'"${COORD_DIR}"'"
  while true; do
    echo "[$(date -Is)] [supervisor] starting coordinator.py" >> "'"${COORD_LOG}"'"
    "'"${COORD_PY}"'" -u coordinator.py --host 0.0.0.0 --port "'"${COORD_PORT}"'" --planner "'"${PLANNER}"'" --tail-lm-head off >> "'"${COORD_LOG}"'" 2>&1
    rc=$?
    echo "[$(date -Is)] [supervisor] coordinator exited rc=${rc}; restarting in 3s" >> "'"${COORD_LOG}"'"
    sleep 3
  done
' </dev/null >/dev/null 2>&1 &
echo $! > "${COORD_PID_FILE}"

sleep 2
status_loop "${RELAY_PID_FILE}" "relay"
status_loop "${COORD_PID_FILE}" "coordinator"
echo ""
echo "=== Persistent Relay Multiaddrs (saved key: ${RELAY_KEY}) ==="
grep -E "Peer ID|\"/ip4/" "${RELAY_LOG}" | tail -n 6 || true
echo ""
echo "Logs: ${RELAY_LOG}  |  ${COORD_LOG}"
echo "Check anytime: $0 --status"
