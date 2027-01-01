#!/usr/bin/env bash
# Headless bootstrap script for a fresh Google Colab GPU VM (driven via `colab ssh -s <name> -- bash`).
# Installs deps (including Go 1.26+), fetches/verifies Ornith GGUF (cached in Drive if mounted),
# builds/caches OpenGP (CUDA + diagnostics + libp2p), and for --role single also builds
# unmodified llama.cpp (pinned 76559a2ae) + native exporters.
#
# Usage (inside Colab VM):
#   bash colab_bootstrap.sh --role single|worker|head [--drive-root /content/drive/MyDrive/opengp_eval] \
#     [--model-url <RESOLVE_URL>] [--model-sha256 <SHA256>] [--llama-commit 76559a2ae]
set -euo pipefail

ROLE="worker"
DRIVE_ROOT="/content/drive/MyDrive/opengp_eval"
MODEL_NAME="Ornith-1.5-9B-Q4_K_M.gguf"
MODEL_URL="https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF/resolve/main/Ornith-1.5-9B-Q4_K_M.gguf"
MODEL_SHA256="70c112196e0b7023803c9762752e46d29e612a92c83f995bc3ba1ceb07e8fab6"
LLAMA_COMMIT="76559a2ae"
WORK_ROOT="/content"
OPENGP_TAR="${DRIVE_ROOT}/opengp_eval_support.tar.gz"
EVAL_TAR="${DRIVE_ROOT}/accuracy_evaluation.tar.gz"
OPENGP_BRANCH="ext/accuracy_evaluation_support"
EVAL_BRANCH="feat/v2-evaluation-framework"
FORCE_REBUILD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --role)          ROLE="$2"; shift 2 ;;
    --drive-root)    DRIVE_ROOT="$2"; shift 2 ;;
    --model-name)    MODEL_NAME="$2"; shift 2 ;;
    --model-url)     MODEL_URL="$2"; shift 2 ;;
    --model-sha256)  MODEL_SHA256="$2"; shift 2 ;;
    --llama-commit)  LLAMA_COMMIT="$2"; shift 2 ;;
    --opengp-tar)    OPENGP_TAR="$2"; shift 2 ;;
    --eval-tar)      EVAL_TAR="$2"; shift 2 ;;
    --force-rebuild) FORCE_REBUILD=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "${ROLE}" in
  single|worker|head) ;;
  *) echo "Error: --role must be single|worker|head" >&2; exit 2 ;;
esac

USE_DRIVE=0
if [[ -d "${DRIVE_ROOT}" || -d "/content/drive/MyDrive" ]]; then
  USE_DRIVE=1
  mkdir -p "${DRIVE_ROOT}/models" "${DRIVE_ROOT}/bin" "${DRIVE_ROOT}/traces" "${DRIVE_ROOT}/cases"
fi

echo "[1/5] Installing system deps + Go 1.26+..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq build-essential cmake ninja-build libzstd-dev zlib1g-dev curl git pkg-config jq python3-venv

if ! /usr/local/go/bin/go version 2>/dev/null | grep -qE "go1\.(26|27|28|29)"; then
  GO_VER="1.26.0"
  curl -fsSL "https://go.dev/dl/go${GO_VER}.linux-amd64.tar.gz" -o /tmp/go.tar.gz
  rm -rf /usr/local/go
  tar -C /usr/local -xzf /tmp/go.tar.gz
  rm -f /tmp/go.tar.gz
fi
export PATH="/usr/local/go/bin:${PATH}"
go version

CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')"
echo "[gpu] Detected sm_${CUDA_ARCH} ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1))"
CACHE_DIR="${DRIVE_ROOT}/bin/sm_${CUDA_ARCH}"
[[ "${USE_DRIVE}" -eq 1 ]] && mkdir -p "${CACHE_DIR}"

echo "[2/5] Preparing model ${MODEL_NAME}..."
mkdir -p "${WORK_ROOT}/models"
LOCAL_MODEL="${WORK_ROOT}/models/${MODEL_NAME}"
DRIVE_MODEL="${DRIVE_ROOT}/models/${MODEL_NAME}"

if [[ ! -f "${LOCAL_MODEL}" ]]; then
  if [[ "${USE_DRIVE}" -eq 1 && -f "${DRIVE_MODEL}" ]]; then
    echo "  Copying from Drive cache -> local SSD..."
    cp "${DRIVE_MODEL}" "${LOCAL_MODEL}"
  else
    echo "  Downloading model from ${MODEL_URL}..."
    curl -fL -o "${LOCAL_MODEL}" "${MODEL_URL}"
    if [[ "${USE_DRIVE}" -eq 1 ]]; then
      cp "${LOCAL_MODEL}" "${DRIVE_MODEL}"
    fi
  fi
fi

ACTUAL_SHA="$(sha256sum "${LOCAL_MODEL}" | awk '{print $1}')"
if [[ -n "${MODEL_SHA256}" && "${ACTUAL_SHA}" != "${MODEL_SHA256}" ]]; then
  echo "ERROR: Model SHA-256 mismatch! Got ${ACTUAL_SHA}, expected ${MODEL_SHA256}" >&2
  exit 1
fi
echo "  [ok] Model verified: ${ACTUAL_SHA}"

echo "[3/5] Unpacking OpenGP (${OPENGP_BRANCH})..."
if [[ -f "${OPENGP_TAR}" ]]; then
  rm -rf "${WORK_ROOT}/opengp_eval_support"
  tar -xzf "${OPENGP_TAR}" -C "${WORK_ROOT}"
elif [[ ! -d "${WORK_ROOT}/opengp_eval_support/.git" ]]; then
  git clone --branch "${OPENGP_BRANCH}" --depth 1 \
    https://github.com/OpenGPOrg/OpenGP_DIS.git "${WORK_ROOT}/opengp_eval_support"
fi

OPENGP_DIR="${WORK_ROOT}/opengp_eval_support"
if [[ "${ROLE}" != "single" && "${FORCE_REBUILD}" -eq 0 && "${USE_DRIVE}" -eq 1 && -f "${CACHE_DIR}/opengp_executor" && -f "${CACHE_DIR}/libopengp_libp2p.so" ]]; then
  echo "[4/5] Restoring cached opengp_executor + libopengp_libp2p.so (sm_${CUDA_ARCH})..."
  mkdir -p "${OPENGP_DIR}/build-eval"
  cp "${CACHE_DIR}/opengp_executor" "${CACHE_DIR}/libopengp_libp2p.so" "${OPENGP_DIR}/build-eval/"
  chmod +x "${OPENGP_DIR}/build-eval/opengp_executor"
else
  echo "[4/5] Building OpenGP (CUDA sm_${CUDA_ARCH} + diagnostics + libp2p)..."
  cmake -S "${OPENGP_DIR}" -B "${OPENGP_DIR}/build-eval" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DOPENGP_CUDA=ON \
    -DOPENGP_VULKAN=OFF \
    -DOPENGP_ENABLE_DIAGNOSTICS=ON \
    -DOPENGP_BUILD_TESTS=ON \
    -DOPENGP_LIBP2P=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"
  cmake --build "${OPENGP_DIR}/build-eval" -j"$(nproc)"
  ctest --test-dir "${OPENGP_DIR}/build-eval" --output-on-failure
  if [[ "${USE_DRIVE}" -eq 1 ]]; then
    cp "${OPENGP_DIR}/build-eval/opengp_executor" "${OPENGP_DIR}/build-eval/libopengp_libp2p.so" "${CACHE_DIR}/"
  fi
fi

if [[ "${ROLE}" == "single" ]]; then
  echo "[5/5] Building unmodified llama.cpp (${LLAMA_COMMIT}) + native exporters..."
  if [[ -f "${EVAL_TAR}" ]]; then
    rm -rf "${WORK_ROOT}/accuracy_evaluation"
    tar -xzf "${EVAL_TAR}" -C "${WORK_ROOT}"
  elif [[ ! -d "${WORK_ROOT}/accuracy_evaluation/.git" ]]; then
    git clone --branch "${EVAL_BRANCH}" --depth 1 \
      https://github.com/OpenGPOrg/accuracy_evaluation.git "${WORK_ROOT}/accuracy_evaluation"
  fi

  LLAMA_DIR="${WORK_ROOT}/llama_cpp"
  if [[ ! -d "${LLAMA_DIR}/.git" ]]; then
    git clone https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
    git -C "${LLAMA_DIR}" checkout "${LLAMA_COMMIT}"
  fi
  cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_TESTS=OFF
  cmake --build "${LLAMA_DIR}/build" -j"$(nproc)" --target llama llama-common llama-perplexity

  cmake -S "${WORK_ROOT}/accuracy_evaluation/native" -B "${WORK_ROOT}/accuracy_evaluation/native/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CPP_DIR="${LLAMA_DIR}" \
    -DLLAMA_CPP_BUILD_DIR="${LLAMA_DIR}/build" \
    -DOPENGP_DIR="${OPENGP_DIR}" \
    -DOPENGP_BUILD_DIR="${OPENGP_DIR}/build-eval"
  cmake --build "${WORK_ROOT}/accuracy_evaluation/native/build" -j"$(nproc)"

  # Install minimal Python package for validation/reporting on Colab (fallback to system python if ensurepip is absent)
  if python3 -m venv "${WORK_ROOT}/accuracy_evaluation/venv" 2>/dev/null; then
    "${WORK_ROOT}/accuracy_evaluation/venv/bin/pip" install -q -e "${WORK_ROOT}/accuracy_evaluation[replay,plots]"
  else
    echo "[warn] python3 -m venv unavailable (missing ensurepip); installing lightweight deps globally"
    pip install -q PyYAML numpy matplotlib zstandard
  fi
  echo "[done] Single-node exporters ready:"
  ls -lh "${WORK_ROOT}/accuracy_evaluation/native/build/"{llama_eval_exporter,opengp_eval_exporter} \
         "${LLAMA_DIR}/build/bin/llama-perplexity"
else
  echo "[5/5] Role=${ROLE} bootstrap complete!"
fi
