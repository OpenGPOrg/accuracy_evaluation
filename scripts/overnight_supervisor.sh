#!/usr/bin/env bash
# Resilient overnight supervisor for distributed OpenGP evaluation runs (`--online-forced`).
# Features:
#   - Verifies GCP Coordinator TCP reachability before each attempt
#   - Starts/restarts the Head executor automatically if it dies or hits HTTP 500 session_faulted_
#   - Retries `opengp_eval run --online-forced --retry-failed` with bounded exponential backoff
#   - Never infinite-loops on "Attempt limit reached" or manifest mismatches
#   - Optionally syncs artifacts to a backup dir and calls `colab stop -s <session>` on exit
#
# Example:
#   nohup ./scripts/overnight_supervisor.sh \
#     --experiment ornith-full-v1 --backend dist-B-fp32-zstd \
#     --eval-dir ~/fyp/accuracy_evaluation \
#     --head-cmd "/path/to/opengp_executor --config ... --role server ..." \
#     --gcp-host 104.197.42.164 --gcp-port 8765 \
#     --backup-dir /content/drive/MyDrive/opengp_eval/runs \
#     --max-restarts 8 --colab-stop "eval-head,eval-worker" \
#     > /tmp/overnight_B.log 2>&1 &
set -euo pipefail

EXPERIMENT=""
BACKEND=""
EVAL_DIR="$(pwd)"
HEAD_URL="http://127.0.0.1:18082/health"
HEAD_CMD=""
GCP_HOST=""
GCP_PORT=8765
BACKUP_DIR=""
MAX_RESTARTS=8
COLAB_STOP=""
SUITE=""
PY_BIN=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --experiment)   EXPERIMENT="$2"; shift 2 ;;
    --backend)      BACKEND="$2"; shift 2 ;;
    --eval-dir)     EVAL_DIR="$2"; shift 2 ;;
    --head-url)     HEAD_URL="$2"; shift 2 ;;
    --head-cmd)     HEAD_CMD="$2"; shift 2 ;;
    --gcp-host)     GCP_HOST="$2"; shift 2 ;;
    --gcp-port)     GCP_PORT="$2"; shift 2 ;;
    --backup-dir)   BACKUP_DIR="$2"; shift 2 ;;
    --max-restarts) MAX_RESTARTS="$2"; shift 2 ;;
    --colab-stop)   COLAB_STOP="$2"; shift 2 ;;
    --suite)        SUITE="$2"; shift 2 ;;
    --python)       PY_BIN="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "${EXPERIMENT}" && -n "${BACKEND}" ]] || { echo "Error: --experiment and --backend required" >&2; exit 2; }
[[ -n "${PY_BIN}" ]] || PY_BIN="${EVAL_DIR}/venv/bin/python"
[[ -x "${PY_BIN}" ]] || PY_BIN="python3"

HEAD_PID=""
HEAD_LOG="/tmp/overnight_head_${BACKEND}.log"
RUN_LOG="/tmp/overnight_run_${BACKEND}.log"

cleanup() {
  if [[ -n "${HEAD_PID}" ]] && kill -0 "${HEAD_PID}" 2>/dev/null; then
    echo "[$(date -Is)] [cleanup] Stopping Head pid=${HEAD_PID}"
    kill -TERM "${HEAD_PID}" 2>/dev/null || true
    sleep 1
    kill -KILL "${HEAD_PID}" 2>/dev/null || true
  fi
  if [[ -n "${COLAB_STOP}" ]] && command -v colab >/dev/null 2>&1; then
    IFS=',' read -r -a SESSIONS <<< "${COLAB_STOP}"
    for s in "${SESSIONS[@]}"; do
      s="$(echo "${s}" | xargs)"
      [[ -n "${s}" ]] && { echo "[$(date -Is)] [cleanup] colab stop -s ${s}"; colab stop -s "${s}" || true; }
    done
  fi
}
trap cleanup EXIT

wait_for_gcp() {
  [[ -n "${GCP_HOST}" ]] || return 0
  for i in $(seq 1 30); do
    if python3 -c "import socket; s=socket.create_connection(('${GCP_HOST}', ${GCP_PORT}), timeout=5); s.close()" 2>/dev/null; then
      return 0
    fi
    echo "[$(date -Is)] [wait] GCP ${GCP_HOST}:${GCP_PORT} unreachable (try ${i}/30)..."
    sleep 5
  done
  echo "[$(date -Is)] [error] GCP ${GCP_HOST}:${GCP_PORT} still unreachable" >&2
  return 1
}

wait_for_head() {
  for i in $(seq 1 60); do
    if curl -fsS "${HEAD_URL}" >/dev/null 2>&1; then
      return 0
    fi
    if [[ -n "${HEAD_PID}" ]] && ! kill -0 "${HEAD_PID}" 2>/dev/null; then
      echo "[$(date -Is)] [error] Head exited early — check ${HEAD_LOG}" >&2
      return 1
    fi
    sleep 2
  done
  echo "[$(date -Is)] [error] Head health timed out: ${HEAD_URL}" >&2
  return 1
}

restart_head() {
  [[ -n "${HEAD_CMD}" ]] || return 0
  if [[ -n "${HEAD_PID}" ]] && kill -0 "${HEAD_PID}" 2>/dev/null; then
    echo "[$(date -Is)] [head] Stopping stale Head pid=${HEAD_PID}..."
    kill -TERM "${HEAD_PID}" 2>/dev/null || true
    sleep 2
    kill -KILL "${HEAD_PID}" 2>/dev/null || true
  fi
  echo "[$(date -Is)] [head] Launching Head -> ${HEAD_LOG}"
  bash -c "${HEAD_CMD}" >> "${HEAD_LOG}" 2>&1 &
  HEAD_PID=$!
  wait_for_head
}

sync_backup() {
  [[ -n "${BACKUP_DIR}" ]] || return 0
  local src="${EVAL_DIR}/runs/${EXPERIMENT}"
  if [[ -d "${src}" ]]; then
    mkdir -p "${BACKUP_DIR}/${EXPERIMENT}"
    cp -ru "${src}/." "${BACKUP_DIR}/${EXPERIMENT}/" 2>/dev/null || true
  fi
}

cd "${EVAL_DIR}"
SUITE_ARGS=()
[[ -n "${SUITE}" ]] && SUITE_ARGS=(--suite "${SUITE}")

attempt=0
backoff=5
while true; do
  attempt=$((attempt + 1))
  echo "[$(date -Is)] [run] Attempt ${attempt}/${MAX_RESTARTS} for ${EXPERIMENT} / ${BACKEND}"

  wait_for_gcp || true
  if [[ -n "${HEAD_CMD}" ]]; then
    if [[ -z "${HEAD_PID}" ]] || ! kill -0 "${HEAD_PID}" 2>/dev/null || ! curl -fsS "${HEAD_URL}" >/dev/null 2>&1; then
      restart_head || {
        echo "[$(date -Is)] [warn] Head failed to start; backing off ${backoff}s"
        if [[ "${attempt}" -ge "${MAX_RESTARTS}" ]]; then exit 1; fi
        sleep "${backoff}"
        backoff=$(( backoff < 60 ? backoff * 2 : 60 ))
        continue
      }
    fi
  fi

  RETRY_FLAG=()
  [[ "${attempt}" -gt 1 ]] && RETRY_FLAG=(--retry-failed)

  set +e
  "${PY_BIN}" -m opengp_eval run "${EXPERIMENT}" --backend "${BACKEND}" \
    --online-forced "${SUITE_ARGS[@]}" "${RETRY_FLAG[@]}" 2>&1 | tee -a "${RUN_LOG}"
  rc=${PIPESTATUS[0]}
  set -e

  sync_backup

  if [[ "${rc}" -eq 0 ]]; then
    echo "[$(date -Is)] [DONE] ${EXPERIMENT} / ${BACKEND} completed cleanly!"
    exit 0
  fi

  # Abort immediately on non-transient configuration/integrity errors
  if tail -n 20 "${RUN_LOG}" | grep -qE "Attempt limit reached|manifest changed|GGUF digest mismatch|vocab_sha256 mismatch|Corrupt response"; then
    echo "[$(date -Is)] [FATAL] Non-retryable error detected — stopping supervisor." >&2
    exit "${rc}"
  fi

  if [[ "${attempt}" -ge "${MAX_RESTARTS}" ]]; then
    echo "[$(date -Is)] [FATAL] Reached MAX_RESTARTS=${MAX_RESTARTS} for ${BACKEND}." >&2
    exit "${rc}"
  fi

  echo "[$(date -Is)] [warn] Runner exited rc=${rc}; restarting Head and retrying in ${backoff}s..."
  [[ -n "${HEAD_CMD}" ]] && restart_head || true
  sleep "${backoff}"
  backoff=$(( backoff < 60 ? backoff * 2 : 60 ))
done
