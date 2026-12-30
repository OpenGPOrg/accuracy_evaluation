#!/usr/bin/env bash
# Build OpenGP (ext/accuracy_evaluation_support) + native diagnostic exporters on CUDA or Vulkan/CPU.
# Usage:
#   ./scripts/build_eval_stack.sh [--cuda | --vulkan | --cpu] [--with-libp2p] [--also-prod]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
FYP_ROOT="$(cd "${EVAL_DIR}/.." && pwd)"

OPENGP_DIR="${OPENGP_DIR:-${FYP_ROOT}/opengp_eval_support}"
LLAMA_DIR="${LLAMA_DIR:-${FYP_ROOT}/others/llama_cpp}"
LLAMA_BUILD="${LLAMA_BUILD:-${LLAMA_DIR}/build}"

BACKEND="auto"
LIBP2P="AUTO"
ALSO_PROD=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cuda)        BACKEND="cuda"; shift ;;
        --vulkan)      BACKEND="vulkan"; shift ;;
        --cpu)         BACKEND="cpu"; shift ;;
        --with-libp2p) LIBP2P="ON"; shift ;;
        --no-libp2p)   LIBP2P="OFF"; shift ;;
        --also-prod)   ALSO_PROD=1; shift ;;
        *) echo "Unknown flag: $1" >&2; exit 1 ;;
    esac
done

CMAKE_BACKEND_FLAGS=()
case "${BACKEND}" in
    cuda)
        CMAKE_BACKEND_FLAGS+=(-DOPENGP_CUDA=ON -DOPENGP_VULKAN=OFF)
        ;;
    vulkan)
        CMAKE_BACKEND_FLAGS+=(-DOPENGP_CUDA=OFF -DOPENGP_VULKAN=ON)
        ;;
    cpu)
        CMAKE_BACKEND_FLAGS+=(-DOPENGP_CUDA=OFF -DOPENGP_VULKAN=OFF)
        ;;
    auto)
        if command -v nvcc >/dev/null 2>&1; then
            echo "[build_eval_stack] Detected nvcc — enabling CUDA"
            CMAKE_BACKEND_FLAGS+=(-DOPENGP_CUDA=ON -DOPENGP_VULKAN=OFF)
        fi
        ;;
esac

GEN_FLAGS=()
if command -v ninja >/dev/null 2>&1; then
    GEN_FLAGS+=(-G Ninja)
fi

echo "[1/3] Building OpenGP diagnostics build (${OPENGP_DIR}/build-eval)..."
cmake -S "${OPENGP_DIR}" -B "${OPENGP_DIR}/build-eval" "${GEN_FLAGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DOPENGP_ENABLE_DIAGNOSTICS=ON \
    -DOPENGP_BUILD_TESTS=ON \
    -DOPENGP_LIBP2P="${LIBP2P}" \
    "${CMAKE_BACKEND_FLAGS[@]}"
cmake --build "${OPENGP_DIR}/build-eval" -j
ctest --test-dir "${OPENGP_DIR}/build-eval" --output-on-failure

if [[ "${ALSO_PROD}" -eq 1 ]]; then
    echo "[1b/3] Building OpenGP production build (${OPENGP_DIR}/build-prod) for observer-effect check..."
    cmake -S "${OPENGP_DIR}" -B "${OPENGP_DIR}/build-prod" "${GEN_FLAGS[@]}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DOPENGP_ENABLE_DIAGNOSTICS=OFF \
        -DOPENGP_BUILD_TESTS=ON \
        -DOPENGP_LIBP2P="${LIBP2P}" \
        "${CMAKE_BACKEND_FLAGS[@]}"
    cmake --build "${OPENGP_DIR}/build-prod" -j
    ctest --test-dir "${OPENGP_DIR}/build-prod" --output-on-failure
fi

echo "[2/3] Building native exporters (${EVAL_DIR}/native/build)..."
cmake -S "${EVAL_DIR}/native" -B "${EVAL_DIR}/native/build" "${GEN_FLAGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CPP_DIR="${LLAMA_DIR}" \
    -DLLAMA_CPP_BUILD_DIR="${LLAMA_BUILD}" \
    -DOPENGP_DIR="${OPENGP_DIR}" \
    -DOPENGP_BUILD_DIR="${OPENGP_DIR}/build-eval"
cmake --build "${EVAL_DIR}/native/build" -j

echo "[3/3] Verifying llama.cpp remains strictly unmodified..."
if [[ -n "$(git -C "${LLAMA_DIR}" status --porcelain)" ]]; then
    echo "ERROR: ${LLAMA_DIR} has local modifications!" >&2
    exit 1
fi
echo "[build_eval_stack] Done. Binaries ready:"
ls -lh "${OPENGP_DIR}/build-eval/opengp_server" "${OPENGP_DIR}/build-eval/opengp_executor" \
       "${EVAL_DIR}/native/build/llama_eval_exporter" "${EVAL_DIR}/native/build/opengp_eval_exporter" 2>/dev/null || true
