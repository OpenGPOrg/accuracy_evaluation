#!/usr/bin/env bash
# End-to-end distributed accuracy matrix runner (variants A, B, C, D, E) on CUDA or Vulkan/CPU.
# Runs one deployment at a time on a single GPU (2-stage loopback cluster) with cold-cache resets,
# automatic /eval/manifest verification, forced-token teacher forcing, and lossless wire auditing.
#
# Usage:
#   ./scripts/run_distributed_matrix.sh \
#     --model /path/to/model.gguf \
#     --cases cases/parity.jsonl \
#     --experiment qwen25-matrix \
#     --device gpu \
#     --ctx-size 1024 \
#     --tensors embedding,block_0,block_13,block_27,final_norm,logits
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
FYP_ROOT="$(cd "${EVAL_DIR}/.." && pwd)"
OPENGP_DIR="${OPENGP_DIR:-${FYP_ROOT}/opengp_eval_support}"
OPENGP_BIN="${OPENGP_DIR}/build-eval/opengp_executor"
COORD_PY="${OPENGP_DIR}/coordinator/coordinator.py"
COORD_PY_BIN="${COORD_PY_BIN:-python3}"
if ! "${COORD_PY_BIN}" -c "import websockets" >/dev/null 2>&1; then
    for cand in "${FYP_ROOT}/agentic-adapter/.venv/bin/python3" "${OPENGP_DIR}/coordinator/.venv/bin/python3"; do
        if [[ -x "${cand}" ]] && "${cand}" -c "import websockets" >/dev/null 2>&1; then
            COORD_PY_BIN="${cand}"
            break
        fi
    done
fi
LLAMA_EXP="${EVAL_DIR}/native/build/llama_eval_exporter"
OGP_EXP="${EVAL_DIR}/native/build/opengp_eval_exporter"
PY="${EVAL_DIR}/venv/bin/python"

MODEL=""
CASES=""
EXPERIMENT="matrix-v2"
DEVICE="gpu"
CTX_SIZE=1024
KV_DTYPE="f16"
TENSORS="embedding,final_norm,logits"
TRANSPORT="ipv4_tcp"
COORD_PORT=18765
HEAD_HTTP_PORT=18082
HEAD_P2P_PORT=19001
WORKER_P2P_PORT=19002
VRAM_PCT="0.40"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)      MODEL="$2"; shift 2 ;;
        --cases)      CASES="$2"; shift 2 ;;
        --experiment) EXPERIMENT="$2"; shift 2 ;;
        --device)     DEVICE="$2"; shift 2 ;;
        --ctx-size)   CTX_SIZE="$2"; shift 2 ;;
        --kv-dtype)   KV_DTYPE="$2"; shift 2 ;;
        --tensors)    TENSORS="$2"; shift 2 ;;
        --transport)  TRANSPORT="$2"; shift 2 ;;
        --vram-pct)   VRAM_PCT="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "${MODEL}" || -z "${CASES}" ]]; then
    echo "Usage: $0 --model <model.gguf> --cases <forced_cases.jsonl> [--experiment name] [--device gpu|cpu]" >&2
    exit 1
fi

MODEL_ABS="$(realpath "${MODEL}")"
MODELS_DIR="$(dirname "${MODEL_ABS}")"
MODEL_NAME="$(basename "${MODEL_ABS}")"
CASES_ABS="$(realpath "${CASES}")"
WORK_DIR="${EVAL_DIR}/runs/${EXPERIMENT}_work"
mkdir -p "${WORK_DIR}"

NGL=99
[[ "${DEVICE}" == "cpu" ]] && NGL=0

# Generate experiment YAML covering L, S, A, B, C, D, E
YAML_PATH="${WORK_DIR}/experiment.yaml"
TENSORS_YAML="[$(echo "${TENSORS}" | sed 's/,/, /g')]"
cat > "${YAML_PATH}" <<EOF
version: 2
experiment: ${EXPERIMENT}
reference: llama-cpp
model:
  gguf: ${MODEL_ABS}
  context_tokens: ${CTX_SIZE}
  kv_dtype: ${KV_DTYPE}
  thinking: false
generation:
  temperature: 0
  top_p: 1.0
  top_k: 1
  min_p: 0.0
  repeat_penalty: 1.0
  seed: 42
  max_tokens: 64
  stream: false
runner:
  output_dir: ${EVAL_DIR}/runs
  concurrency: 1
  timeout_seconds: 300
  max_attempts: 2
  cache_policy: cold
  artifact_storage: external
suites:
  - name: parity
    source: ${CASES_ABS}
    mode: forced_tokens
    tensors: ${TENSORS_YAML}
backends:
  - name: llama-cpp
    adapter: llama_cpp
    url: http://127.0.0.1:18080/v1/chat/completions
    model_id: ${MODEL_NAME}
  - name: opengp-single
    adapter: opengp
    url: http://127.0.0.1:18081/v1/chat/completions
    model_id: ${MODEL_NAME}
  - name: dist-A-fp32-raw
    adapter: opengp
    url: http://127.0.0.1:${HEAD_HTTP_PORT}/v1/chat/completions
    model_id: ${MODEL_NAME}
    deployment: {stages: 2, lm_head: head, wire: fp32, final: fp32, codec: raw}
  - name: dist-B-fp32-zstd
    adapter: opengp
    url: http://127.0.0.1:${HEAD_HTTP_PORT}/v1/chat/completions
    model_id: ${MODEL_NAME}
    deployment: {stages: 2, lm_head: head, wire: fp32, final: fp32, codec: split_zstd}
  - name: dist-C-fp16-fp32
    adapter: opengp
    url: http://127.0.0.1:${HEAD_HTTP_PORT}/v1/chat/completions
    model_id: ${MODEL_NAME}
    deployment: {stages: 2, lm_head: head, wire: fp16, final: fp32, codec: raw}
  - name: dist-D-fp16-fp16
    adapter: opengp
    url: http://127.0.0.1:${HEAD_HTTP_PORT}/v1/chat/completions
    model_id: ${MODEL_NAME}
    deployment: {stages: 2, lm_head: head, wire: fp16, final: fp16, codec: raw}
  - name: dist-E-fp16-zstd
    adapter: opengp
    url: http://127.0.0.1:${HEAD_HTTP_PORT}/v1/chat/completions
    model_id: ${MODEL_NAME}
    deployment: {stages: 2, lm_head: head, wire: fp16, final: fp16, codec: split_zstd}
comparisons:
  - [llama-cpp, opengp-single]
  - [opengp-single, dist-A-fp32-raw]
  - [dist-A-fp32-raw, dist-B-fp32-zstd]
  - [dist-A-fp32-raw, dist-C-fp16-fp32]
  - [dist-C-fp16-fp32, dist-D-fp16-fp16]
  - [dist-D-fp16-fp16, dist-E-fp16-zstd]
decision:
  bootstrap_replicates: 5000
  seed: 42
  max_relative_ppl_increase: 0.005
EOF

"${PY}" -m opengp_eval prepare "${YAML_PATH}"

# 1. Run L (llama.cpp native exporter)
echo "=== [L] Running llama_eval_exporter ==="
"${LLAMA_EXP}" --model "${MODEL_ABS}" --cases "${CASES_ABS}" --out-dir "${WORK_DIR}/traces_L" \
    --suite parity --mode forced_tokens --ctx-size "${CTX_SIZE}" --n-gpu-layers "${NGL}" \
    --kv-dtype "${KV_DTYPE}" --tensors "${TENSORS}"
"${PY}" -m opengp_eval run "${EXPERIMENT}" --backend llama-cpp --traces "${WORK_DIR}/traces_L"

# 2. Run S (OpenGP single-node native exporter)
echo "=== [S] Running opengp_eval_exporter ==="
"${OGP_EXP}" --model "${MODEL_ABS}" --cases "${CASES_ABS}" --out-dir "${WORK_DIR}/traces_S" \
    --suite parity --mode forced_tokens --ctx-size "${CTX_SIZE}" --device "${DEVICE}" \
    --kv-dtype "${KV_DTYPE}" --tensors "${TENSORS}" --verify-argmax-parity
"${PY}" -m opengp_eval run "${EXPERIMENT}" --backend opengp-single --traces "${WORK_DIR}/traces_S"

# Helper to run one distributed variant sequentially on 1 GPU
run_dist_variant() {
    local bname="$1"
    local wire="$2"
    local final="$3"
    local comp_flag="$4" # "" or "--no-activation-compression"
    local audit_wire="$5" # 0 or 1

    local tdir="${WORK_DIR}/dist_${bname}"
    mkdir -p "${tdir}/head" "${tdir}/worker"
    echo "=== [${bname}] wire=${wire} final=${final} comp=${comp_flag:-enabled} ==="

    # Distinct activation_host_id allows testing real split_zstd compression on single-host loopback
    printf '{"node":{"activation_host_id":"eval-head-host"}}\n' > "${tdir}/head_cfg.json"
    printf '{"node":{"activation_host_id":"eval-worker-host"}}\n' > "${tdir}/worker_cfg.json"

    "${COORD_PY_BIN}" "${COORD_PY}" --host 127.0.0.1 --port "${COORD_PORT}" --planner base --tail-lm-head off \
        > "${tdir}/coordinator.log" 2>&1 &
    local pid_coord=$!
    sleep 1

    local extra_args=()
    [[ -n "${comp_flag}" ]] && extra_args+=("${comp_flag}")
    [[ "${audit_wire}" -eq 1 ]] && extra_args+=(--trace-wire)

    "${OPENGP_BIN}" --config "${tdir}/worker_cfg.json" --role worker --coordinator "ws://127.0.0.1:${COORD_PORT}" \
        --models-dir "${MODELS_DIR}" --listen-port "${WORKER_P2P_PORT}" \
        --transport "${TRANSPORT}" --device "${DEVICE}" --vram-pct "${VRAM_PCT}" \
        --kv-precision "${KV_DTYPE}" --wire-dtype "${wire}" --final-dtype "${final}" \
        --eval-mode --trace-dir "${tdir}/worker" "${extra_args[@]}" \
        > "${tdir}/worker.log" 2>&1 &
    local pid_worker=$!
    sleep 1

    "${OPENGP_BIN}" --config "${tdir}/head_cfg.json" --role server --coordinator "ws://127.0.0.1:${COORD_PORT}" \
        --models-dir "${MODELS_DIR}" --listen-port "${HEAD_P2P_PORT}" \
        --transport "${TRANSPORT}" --device "${DEVICE}" --vram-pct "${VRAM_PCT}" \
        --kv-precision "${KV_DTYPE}" --wire-dtype "${wire}" --final-dtype "${final}" \
        --model "${MODEL_NAME}" --ctx-size "${CTX_SIZE}" --min-nodes 2 \
        --host 127.0.0.1 --port "${HEAD_HTTP_PORT}" --no-think --no-prefix-cache \
        --eval-mode --trace-dir "${tdir}/head" "${extra_args[@]}" \
        > "${tdir}/head.log" 2>&1 &
    local pid_head=$!

    trap 'kill "${pid_head}" "${pid_worker}" "${pid_coord}" 2>/dev/null || true' RETURN

    # Wait for Head HTTP /health readiness
    for _ in $(seq 1 120); do
        if curl -sf "http://127.0.0.1:${HEAD_HTTP_PORT}/health" >/dev/null 2>&1; then
            break
        fi
        sleep 0.5
    done

    "${PY}" -m opengp_eval run "${EXPERIMENT}" --backend "${bname}" --online-forced

    kill "${pid_head}" "${pid_worker}" "${pid_coord}" 2>/dev/null || true
    wait "${pid_head}" "${pid_worker}" "${pid_coord}" 2>/dev/null || true
    trap - RETURN

    if [[ "${audit_wire}" -eq 1 ]]; then
        "${PY}" -m opengp_eval merge-wire \
            --wire-dirs "${tdir}/head/wire" "${tdir}/worker/wire" \
            --out "${tdir}/packets.jsonl"
        "${PY}" -m opengp_eval audit-wire "${tdir}/packets.jsonl"
    fi
}

run_dist_variant dist-A-fp32-raw  fp32 fp32 "--no-activation-compression" 0
run_dist_variant dist-B-fp32-zstd fp32 fp32 ""                            1
run_dist_variant dist-C-fp16-fp32 fp16 fp32 "--no-activation-compression" 0
run_dist_variant dist-D-fp16-fp16 fp16 fp16 "--no-activation-compression" 0
run_dist_variant dist-E-fp16-zstd fp16 fp16 ""                            1

"${PY}" -m opengp_eval report "${EXPERIMENT}"
