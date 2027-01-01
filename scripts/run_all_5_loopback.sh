#!/usr/bin/env bash
# All-in-one 1-VM (Tesla T4, 15 GB VRAM) overnight distributed matrix runner:
# Runs variants A -> B -> C -> D -> E sequentially over ipv4_tcp loopback with distinct
# activation_host_ids (so split_zstd negotiates identically to multi-node WAN runs),
# backs up every variant + wire traces to Google Drive, and writes ALL_5_DONE when finished.
set -euo pipefail

DRIVE_ROOT="/content/drive/MyDrive/opengp_eval"
CACHE_DIR="${DRIVE_ROOT}/bin/sm_75"
OPENGP_DIR="/content/opengp_eval_support"
BIN_DIR="${OPENGP_DIR}/build-eval"
EVAL_DIR="/content/accuracy_evaluation"
BACKUP_DIR="${DRIVE_ROOT}/runs"
EXP="ornith-overnight-v1"
COORD_PORT=18765
HEAD_HTTP_PORT=18082
HEAD_P2P_PORT=19001
WORKER_P2P_PORT=19002

mkdir -p "${BIN_DIR}" /content/models "${BACKUP_DIR}" "${DRIVE_ROOT}/traces" /content/loopback_cfg

echo "[$(date -Is)] [setup] Restoring cached sm_75 binaries, repos & model..."
if [[ ! -f "${OPENGP_DIR}/coordinator/coordinator.py" ]]; then
  tar -xzf "${DRIVE_ROOT}/opengp_eval_support.tar.gz" -C /content
fi
cp -n "${CACHE_DIR}/opengp_executor" "${CACHE_DIR}/libopengp_libp2p.so" "${BIN_DIR}/"
chmod +x "${BIN_DIR}/opengp_executor"
cp -n "${DRIVE_ROOT}/models/Ornith-1.5-9B-Q4_K_M.gguf" /content/models/

if [[ ! -d "${EVAL_DIR}" ]]; then
  tar -xzf "${DRIVE_ROOT}/accuracy_evaluation.tar.gz" -C /content
fi
cp -f /content/ornith_overnight.yaml "${EVAL_DIR}/ornith_overnight.yaml"
cp -f "${DRIVE_ROOT}/cases/"*.jsonl "${EVAL_DIR}/cases/"

apt-get update -qq && apt-get install -y -qq libzstd1 zlib1g curl >/dev/null
python3 -c "import websockets, yaml, numpy" 2>/dev/null || pip install -q websockets PyYAML numpy

# Ensure distinct activation_host_ids so coordinator negotiates split_zstd even on loopback
cat > /content/loopback_cfg/head.json <<EOF
{
  "coordinator": { "ws_url": "ws://127.0.0.1:${COORD_PORT}", "heartbeat_interval_sec": 5.0, "reconnect_backoff_ms": 1000 },
  "node": {
    "activation_host_id": "colab-head-host",
    "models_dir": "/content/models",
    "device": "gpu",
    "gpu_id": 0,
    "threads": 0,
    "vram_contribution_pct": 0.48,
    "kv_precision": "f16",
    "lm_head_device": "gpu"
  },
  "communicator": {
    "transport": "ipv4_tcp",
    "activation_dtype": "fp32",
    "final_hidden_dtype": "fp32",
    "listen_host": "127.0.0.1",
    "listen_port": ${HEAD_P2P_PORT},
    "connect_timeout_ms": 15000,
    "io_timeout_ms": 600000,
    "tcp_nodelay": true,
    "max_message_mb": 128
  },
  "fault_detection": {
    "peer_ping_enabled": false,
    "ack_timeout_ms": 60000
  }
}
EOF

cat > /content/loopback_cfg/worker.json <<EOF
{
  "coordinator": { "ws_url": "ws://127.0.0.1:${COORD_PORT}", "heartbeat_interval_sec": 5.0, "reconnect_backoff_ms": 1000 },
  "node": {
    "activation_host_id": "colab-worker-host",
    "models_dir": "/content/models",
    "device": "gpu",
    "gpu_id": 0,
    "threads": 0,
    "vram_contribution_pct": 0.48,
    "kv_precision": "f16",
    "lm_head_device": "gpu"
  },
  "communicator": {
    "transport": "ipv4_tcp",
    "activation_dtype": "fp32",
    "final_hidden_dtype": "fp32",
    "listen_host": "127.0.0.1",
    "listen_port": ${WORKER_P2P_PORT},
    "connect_timeout_ms": 15000,
    "io_timeout_ms": 600000,
    "tcp_nodelay": true,
    "max_message_mb": 128
  },
  "fault_detection": {
    "peer_ping_enabled": false,
    "ack_timeout_ms": 60000
  }
}
EOF

export PYTHONPATH="${EVAL_DIR}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${BIN_DIR}:${LD_LIBRARY_PATH:-}"
cd "${EVAL_DIR}"

if [[ -d "${BACKUP_DIR}/${EXP}" && ! -d "${EVAL_DIR}/runs/${EXP}" ]]; then
  mkdir -p "${EVAL_DIR}/runs"
  cp -a "${BACKUP_DIR}/${EXP}" "${EVAL_DIR}/runs/"
fi
if [[ ! -f "${EVAL_DIR}/runs/${EXP}/manifest.json" ]]; then
  python3 -m opengp_eval prepare "${EVAL_DIR}/ornith_overnight.yaml"
fi

# Start local coordinator (no GCP dependency)
pkill -f "coordinator.py.*${COORD_PORT}" 2>/dev/null || true
python3 -u "${OPENGP_DIR}/coordinator/coordinator.py" \
  --host 127.0.0.1 --port "${COORD_PORT}" --planner base --tail-lm-head off \
  > /tmp/loopback_coord.log 2>&1 &
COORD_PID=$!

cleanup() {
  pkill -f "opengp_executor.*loopback_cfg" 2>/dev/null || true
  kill "${COORD_PID}" 2>/dev/null || true
}
trap cleanup EXIT

for i in $(seq 1 20); do
  if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', ${COORD_PORT}), 1); s.close()" 2>/dev/null; then
    break
  fi
  sleep 0.5
done

run_variant() {
  local VARIANT="$1" WIRE="$2" FINAL="$3" CODEC="$4"
  if [[ -f "${BACKUP_DIR}/DONE_${VARIANT}" ]]; then
    echo "[$(date -Is)] [skip] ${VARIANT} already DONE on Drive."
    return 0
  fi

  echo "================================================================="
  echo "[$(date -Is)] [START] ${VARIANT} (wire=${WIRE} final=${FINAL} codec=${CODEC})"
  echo "================================================================="

  pkill -f "opengp_executor.*loopback_cfg" 2>/dev/null || true
  sleep 1

  local COMP_FLAG="" WIRE_TRACE=""
  if [[ "${CODEC}" == "raw" ]]; then
    COMP_FLAG="--no-activation-compression"
  else
    WIRE_TRACE="--trace-wire"
  fi

  local W_TRACE="/content/traces/${VARIANT}_worker"
  local H_TRACE="/content/traces/${VARIANT}_head"
  mkdir -p "${W_TRACE}" "${H_TRACE}"

  # Start Worker first
  "${BIN_DIR}/opengp_executor" \
    --config /content/loopback_cfg/worker.json \
    --role worker --models-dir /content/models \
    --advertise-host 127.0.0.1 --listen-port "${WORKER_P2P_PORT}" \
    --device gpu --gpu-id 0 --kv-precision f16 \
    --wire-dtype "${WIRE}" --final-dtype "${FINAL}" \
    --eval-mode --trace-dir "${W_TRACE}" \
    ${COMP_FLAG} ${WIRE_TRACE} > "/tmp/loopback_worker_${VARIANT}.log" 2>&1 &
  local W_PID=$!
  sleep 3

  # Start Head server
  "${BIN_DIR}/opengp_executor" \
    --config /content/loopback_cfg/head.json \
    --role server --models-dir /content/models \
    --model Ornith-1.5-9B-Q4_K_M.gguf --ctx-size 1024 --min-nodes 2 \
    --advertise-host 127.0.0.1 --listen-port "${HEAD_P2P_PORT}" \
    --device gpu --gpu-id 0 --kv-precision f16 \
    --host 127.0.0.1 --port "${HEAD_HTTP_PORT}" \
    --no-prefix-cache --eval-mode \
    --wire-dtype "${WIRE}" --final-dtype "${FINAL}" \
    --trace-dir "${H_TRACE}" \
    ${COMP_FLAG} ${WIRE_TRACE} > "/tmp/loopback_head_${VARIANT}.log" 2>&1 &
  local H_PID=$!

  local READY=0
  for i in $(seq 1 90); do
    if curl -fsS "http://127.0.0.1:${HEAD_HTTP_PORT}/health" >/dev/null 2>&1; then
      READY=1; break
    fi
    if ! kill -0 "${H_PID}" 2>/dev/null; then
      echo "[error] Head died early for ${VARIANT} — tail log:" >&2
      tail -n 20 "/tmp/loopback_head_${VARIANT}.log" >&2 || true
      kill "${W_PID}" 2>/dev/null || true
      return 1
    fi
    sleep 2
  done
  if [[ "${READY}" -ne 1 ]]; then
    echo "[error] Head health timed out for ${VARIANT}" >&2
    kill "${H_PID}" "${W_PID}" 2>/dev/null || true
    return 1
  fi

  local RC=0
  for ATT in 1 2 3; do
    RETRY_FLAG=()
    [[ "${ATT}" -gt 1 ]] && RETRY_FLAG=(--retry-failed)
    set +e
    python3 -m opengp_eval run "${EXP}" --backend "${VARIANT}" --online-forced "${RETRY_FLAG[@]}"
    RC=$?
    set -e
    [[ "${RC}" -eq 0 ]] && break
    echo "[$(date -Is)] [warn] ${VARIANT} attempt ${ATT} rc=${RC}; retrying in 5s..."
    sleep 5
  done

  kill "${H_PID}" "${W_PID}" 2>/dev/null || true
  wait "${H_PID}" "${W_PID}" 2>/dev/null || true

  # Backup run state & wire traces to Drive
  mkdir -p "${BACKUP_DIR}/${EXP}"
  cp -ru "${EVAL_DIR}/runs/${EXP}/." "${BACKUP_DIR}/${EXP}/"
  if [[ "${CODEC}" == "split_zstd" ]]; then
    [[ -d "${H_TRACE}/wire" ]] && tar -czf "${DRIVE_ROOT}/traces/loopback_head_wire_${VARIANT}.tar.gz" -C "${H_TRACE}" wire
    [[ -d "${W_TRACE}/wire" ]] && tar -czf "${DRIVE_ROOT}/traces/loopback_worker_wire_${VARIANT}.tar.gz" -C "${W_TRACE}" wire
  fi

  if [[ "${RC}" -eq 0 ]]; then
    echo "[$(date -Is)] DONE_${VARIANT}" > "${BACKUP_DIR}/DONE_${VARIANT}"
    echo "[$(date -Is)] [DONE] ${VARIANT}"
  else
    echo "[$(date -Is)] [FAIL] ${VARIANT} rc=${RC}" >&2
    return "${RC}"
  fi
}

# Run the full 5-variant matrix sequentially
run_variant "dist-A-fp32-raw"  fp32 fp32 raw
run_variant "dist-B-fp32-zstd" fp32 fp32 split_zstd
run_variant "dist-C-fp16-fp32" fp16 fp32 raw
run_variant "dist-D-fp16-fp16" fp16 fp16 raw
run_variant "dist-E-fp16-zstd" fp16 fp16 split_zstd

echo "[$(date -Is)] ALL_5_DONE" > "${BACKUP_DIR}/ALL_5_DONE"
echo "[$(date -Is)] ALL 5 VARIANTS COMPLETE!"
