# Google Colab Pro Worker Guide (CUDA + libp2p + Evaluation Diagnostics)

Complete notebook-ready guide for running a **Google Colab Pro GPU VM** as a reliable, failure-resistant distributed worker for [smoke_experiment.md](file:///home/pratheep/Projects/fyp/accuracy_evaluation/scripts/smoke_experiment.md).

---

## 0. Before Starting Your Colab Runtime

- **Runtime → Change runtime type → GPU:**
  - **Best:** `L4` (24 GB VRAM) or `A100` (40 GB VRAM) — easily holds all `Ornith-1.5-9B-Q4_K_M` layers (~5.8 GB) + KV cache with headroom.
  - **Also works:** `T4` (15 GB VRAM) — fits `Ornith-1.5-9B-Q4_K_M` at `ctx=1024–4096` comfortably.
- **Oracle VM must already be running** `coordinator.py` (`:8765`) and `opengp_libp2p_relay` (`:4001`), with the fresh `/p2p/<PEER_ID>` multiaddr ready.
- **Upload these small files to Google Drive** once (`MyDrive/opengp_eval/`):
  - `opengp_eval_support.tar.gz` *(if not cloning from GitHub)*
  - `eval_worker_colab.json` *(or create it in Cell 5 below)*
  - Optional: `cases/parity_pilot.jsonl` & `cases/wikitext2_pilot.jsonl` *(only if running the optional `S_colab` control)*

---

## Cell 1 — Verify GPU & Mount Google Drive (Persistent Cache)

Mounting Drive lets you **cache the GGUF model and compiled CUDA binary**, so if Colab disconnects or restarts you recover in ~15 seconds instead of rebuilding for 5+ minutes.

```python
from google.colab import drive
drive.mount('/content/drive')

!mkdir -p /content/drive/MyDrive/opengp_eval/models
!mkdir -p /content/drive/MyDrive/opengp_eval/bin
!mkdir -p /content/drive/MyDrive/opengp_eval/traces
!nvidia-smi
!df -h /content
!free -h
```

---

## Cell 2 — Install System Dependencies (`libzstd-dev`, `zlib1g-dev`, `ninja`, **Go 1.26+**)

> **Critical:** `vendor/libp2p_bridge/go.mod` requires **`go 1.26.0`**. Colab's default `apt` Go is too old — install the official Go tarball directly into `/usr/local/go`.

```bash
%%bash
set -euo pipefail

# 1. C++ / compression / build deps (libzstd-dev + zlib1g-dev are MANDATORY for split_zstd!)
apt-get update -qq
apt-get install -y -qq build-essential cmake ninja-build libzstd-dev zlib1g-dev curl git pkg-config jq

# 2. Install Go 1.26+ into /usr/local/go (skips if already >= 1.26)
if ! /usr/local/go/bin/go version 2>/dev/null | grep -qE "go1\.(26|27|28|29)"; then
    GO_VER="1.26.0"
    curl -fsSL "https://go.dev/dl/go${GO_VER}.linux-amd64.tar.gz" -o /tmp/go.tar.gz
    rm -rf /usr/local/go
    tar -C /usr/local -xzf /tmp/go.tar.gz
    rm -f /tmp/go.tar.gz
fi
/usr/local/go/bin/go version
which nvcc && nvcc --version | head -n 4
cmake --version | head -n 1
```

---

## Cell 3 — Fetch `Ornith-1.5-9B-Q4_K_M.gguf` (Cached in Drive)

Store the model once in Google Drive so future sessions just copy or symlink it into local fast SSD (`/content/models/`).

```bash
%%bash
set -euo pipefail
mkdir -p /content/models
DRIVE_MODEL="/content/drive/MyDrive/opengp_eval/models/Ornith-1.5-9B-Q4_K_M.gguf"
LOCAL_MODEL="/content/models/Ornith-1.5-9B-Q4_K_M.gguf"

if [[ -f "${DRIVE_MODEL}" ]]; then
    echo "[ok] Found cached model in Drive — copying to fast local SSD..."
    cp -n "${DRIVE_MODEL}" "${LOCAL_MODEL}"
else
    echo "[!] Model not in Drive yet! Option A: upload it to ${DRIVE_MODEL}"
    echo "    Option B: download with curl / huggingface_hub (set MODEL_URL below):"
    # Example (uncomment and set exact Hugging Face raw URL matching your laptop's file):
    # curl -fL -o "${DRIVE_MODEL}" "<DIRECT_HF_DOWNLOAD_URL>"
    # cp "${DRIVE_MODEL}" "${LOCAL_MODEL}"
fi

if [[ -f "${LOCAL_MODEL}" ]]; then
    ls -lh "${LOCAL_MODEL}"
    echo "SHA-256 (MUST match Laptop & University GPU server):"
    sha256sum "${LOCAL_MODEL}"
fi
```

> **Verify the SHA-256 matches your Laptop's hash** (expected from previous manifest: `70c112196e0b7023803c9762752e46d29e612a92c83f995bc3ba1ceb07e8fab6`). Even a 1-byte difference causes `/eval/manifest` to reject the run.

---

## Cell 4 — Get Code & Build `opengp_executor` (CUDA + Diagnostics + libp2p)

### 4a. Unpack or clone `ext/accuracy_evaluation_support`

```bash
%%bash
set -euo pipefail
cd /content

if [[ -f /content/drive/MyDrive/opengp_eval/opengp_eval_support.tar.gz ]]; then
    rm -rf /content/opengp_eval_support
    tar -xzf /content/drive/MyDrive/opengp_eval/opengp_eval_support.tar.gz -C /content
else
    # Use this if you pushed ext/accuracy_evaluation_support to GitHub (private repo needs PAT)
    rm -rf /content/opengp_eval_support
    git clone --branch ext/accuracy_evaluation_support --depth 1 \
        https://github.com/OpenGPOrg/OpenGP_DIS.git /content/opengp_eval_support
fi
ls -la /content/opengp_eval_support
```

### 4b. Compile (or restore cached binary from Drive)

> **Build time:** First CUDA + `go-libp2p` compile takes ~3–6 min on Colab. We save `opengp_executor` + `libopengp_libp2p.so` to Drive right after building!

```bash
%%bash
set -euo pipefail
export PATH="/usr/local/go/bin:${PATH}"
cd /content/opengp_eval_support

CACHE_DIR="/content/drive/MyDrive/opengp_eval/bin"

# To force a fresh rebuild (e.g. after updating code), run: rm -f "${CACHE_DIR}/opengp_executor"
if [[ -f "${CACHE_DIR}/opengp_executor" && -f "${CACHE_DIR}/libopengp_libp2p.so" ]]; then
    echo "[ok] Restoring cached CUDA + libp2p build from Google Drive..."
    mkdir -p build-eval
    cp "${CACHE_DIR}/opengp_executor" "${CACHE_DIR}/libopengp_libp2p.so" build-eval/
    chmod +x build-eval/opengp_executor
else
    # Detect GPU compute arch automatically so ggml-cuda compiles fast for JUST this GPU!
    CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')"
    echo "[build] Compiling for CUDA compute capability sm_${CUDA_ARCH}"

    cmake -S . -B build-eval -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DOPENGP_CUDA=ON \
        -DOPENGP_VULKAN=OFF \
        -DOPENGP_ENABLE_DIAGNOSTICS=ON \
        -DOPENGP_BUILD_TESTS=ON \
        -DOPENGP_LIBP2P=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"

    cmake --build build-eval -j"$(nproc)"
    ctest --test-dir build-eval --output-on-failure

    # Cache for future Colab restarts
    cp build-eval/opengp_executor build-eval/libopengp_libp2p.so "${CACHE_DIR}/"
fi

# Verify RPATH / shared library resolves libopengp_libp2p.so
ldd build-eval/opengp_executor | grep -E "libp2p|zstd|cuda|cublas" || true
```

**Verify these lines appeared during CMake configure (do NOT skip):**
- `OpenGP: Evaluation diagnostics ENABLED (OPENGP_ENABLE_DIAGNOSTICS=ON)`
- `OpenGP: Go found (/usr/local/go/bin/go) — enabling libp2p transport`
- `OpenGP: lossless activation compression available`

---

## Cell 5 — Write Worker Config (Colab-Safe IPv4 + Relay Settings)

> **Critical Colab Networking Fix:**
> The repo's default `config/executor_config.json` has `"enable_ipv4": false` and `"strict_direct_udp": true`.
> Colab VMs are behind NAT and **often lack public IPv6**, so leaving those defaults causes silent libp2p failures. Always set `"enable_ipv4": true` and `"strict_direct_udp": false`!

Replace `<ORACLE_COORD_IP>`, `<ORACLE_RELAY_IP>`, and `<RELAY_PEER_ID>` with the values printed by your Oracle VM:

```python
import json
from pathlib import Path

ORACLE_COORD_IP = "<ORACLE_COORD_IP>"   # e.g. "129.159.229.155"
ORACLE_RELAY_IP = "<ORACLE_RELAY_IP>"   # e.g. "140.245.231.0"
RELAY_PEER_ID   = "<RELAY_PEER_ID>"     # printed by opengp_libp2p_relay

cfg = {
    "coordinator": {
        "ws_url": f"ws://{ORACLE_COORD_IP}:8765",
        "heartbeat_interval_sec": 5.0,
        "reconnect_backoff_ms": 2000,
    },
    "node": {
        "activation_host_id": "colab-cuda-worker",
        "models_dir": "/content/models",
        "device": "gpu",
        "gpu_id": 0,
        "threads": 0,
        "vram_contribution_pct": 0.85,
        "kv_precision": "f16",
        "lm_head_device": "gpu",
    },
    "communicator": {
        "transport": "libp2p",
        "activation_dtype": "fp32",
        "final_hidden_dtype": "fp32",
        "listen_host": "0.0.0.0",
        "listen_port": 9002,
        "connect_timeout_ms": 30000,
        "io_timeout_ms": 600000,
        "tcp_nodelay": True,
        "max_message_mb": 128,
        "libp2p": {
            "listen_addrs": [],
            "relay_addrs": [
                f"/ip4/{ORACLE_RELAY_IP}/udp/4001/quic-v1/p2p/{RELAY_PEER_ID}",
                f"/ip4/{ORACLE_RELAY_IP}/tcp/4001/p2p/{RELAY_PEER_ID}",
            ],
            "enable_hole_punching": True,
            "allow_loopback": False,
            "enable_ipv4": True,
            "enable_ipv6": True,
            "force_relay": False,      # Flip to True if direct UDP stalls!
            "strict_direct_udp": False,
            "force_dcutr": False,
        },
    },
}

out = Path("/content/eval_worker_colab.json")
out.write_text(json.dumps(cfg, indent=2) + "\n")
print("Wrote", out)
```

---

## Cell 6 — Quick Network Sanity Check (Run Before Launching Worker)

Confirm Colab can reach Oracle's Coordinator (`TCP 8765`) and Relay (`TCP 4001`):

```bash
%%bash
set -euo pipefail
ORACLE_COORD_IP="<ORACLE_COORD_IP>"
ORACLE_RELAY_IP="<ORACLE_RELAY_IP>"

python3 - <<PYEOF
import socket
for host, port in [("${ORACLE_COORD_IP}", 8765), ("${ORACLE_RELAY_IP}", 4001)]:
    s = socket.socket()
    s.settimeout(5)
    try:
        s.connect((host, port))
        print(f"OK   TCP {host}:{port}")
    except Exception as e:
        print(f"FAIL TCP {host}:{port} -> {e}")
    finally:
        s.close()
PYEOF
```

If either prints `FAIL`, fix OCI Security List / firewall rules before running the worker.

---

## Cell 7 — Run One Matrix Variant (`A, B, C, D, E`)

Change `VARIANT`, `WIRE`, `FINAL`, `COMP_FLAG`, and `WIRE_TRACE` per run — stop the cell (Interrupt) cleanly between variants before starting the next!

```bash
%%bash
set -euo pipefail

# ---- Edit these 5 lines per variant ----
VARIANT="dist-B-fp32-zstd"     # dist-A-fp32-raw | dist-B-fp32-zstd | dist-C-fp16-fp32 | dist-D-fp16-fp16 | dist-E-fp16-zstd
WIRE="fp32"                    # fp32 | fp16
FINAL="fp32"                   # fp32 | fp16
COMP_FLAG=""                   # "" (enabled for B, E) or "--no-activation-compression" (for A, C, D)
WIRE_TRACE="--trace-wire"      # "--trace-wire" (for B, E) or "" (for A, C, D)
# ----------------------------------------

TRACE_DIR="/content/traces/${VARIANT}"
mkdir -p "${TRACE_DIR}"

export LD_LIBRARY_PATH="/content/opengp_eval_support/build-eval:${LD_LIBRARY_PATH:-}"

/content/opengp_eval_support/build-eval/opengp_executor \
  --config /content/eval_worker_colab.json \
  --role worker \
  --models-dir /content/models \
  --device gpu --gpu-id 0 --kv-precision f16 \
  --wire-dtype "${WIRE}" --final-dtype "${FINAL}" \
  --eval-mode --trace-dir "${TRACE_DIR}" \
  ${COMP_FLAG} ${WIRE_TRACE}
```

Wait until you see:
- `[Executor] Registered as node_id='...'`
- `[Worker] Ready for P2P activations from '...' -> forwarding to '...'`

Then start the **Laptop Head** and run `opengp_eval run ... --online-forced` (see Step 5 of [smoke_experiment.md](file:///home/pratheep/Projects/fyp/accuracy_evaluation/scripts/smoke_experiment.md)).

### Save `wire/` Captures to Google Drive (After Variants `B` and `E`)

```bash
%%bash
set -euo pipefail
for V in dist-B-fp32-zstd dist-E-fp16-zstd; do
    if [[ -d "/content/traces/${V}/wire" ]]; then
        tar -czf "/content/drive/MyDrive/opengp_eval/traces/worker_wire_${V}.tar.gz" \
            -C "/content/traces/${V}" wire
        ls -lh "/content/drive/MyDrive/opengp_eval/traces/worker_wire_${V}.tar.gz"
    fi
done
```

Download `worker_wire_*.tar.gz` from Drive to your Laptop, extract to `/tmp/eval_worker_<V>/wire`, and run `merge-wire` + `audit-wire`!

---

## Optional Cell 8 — Unconfounded `S_colab` Single-Node Control

To separate **distributed partitioning** (`A vs S_colab`) from **hardware differences** (University GPU vs Colab GPU), run `opengp_eval_exporter` directly on Colab (takes < 30s on GPU). Note: this requires the static libraries under `build-eval/` (`libopengp_{perception,reasoner,responder}_core.a` + `vendor/ggml/*.a`), so run Cell 4b **without** restoring only the single `opengp_executor` binary from cache (or also build/cache `opengp_eval_exporter` in Drive).

```bash
%%bash
set -euo pipefail
# Requires accuracy_evaluation synced into /content/accuracy_evaluation,
# static libs present in /content/opengp_eval_support/build-eval/,
# and frozen cases/parity_pilot.jsonl + cases/wikitext2_pilot.jsonl uploaded to Drive!
cmake -S /content/accuracy_evaluation/native -B /content/accuracy_evaluation/native/build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_LLAMA_EXPORTER=OFF \
    -DOPENGP_DIR=/content/opengp_eval_support \
    -DOPENGP_BUILD_DIR=/content/opengp_eval_support/build-eval
cmake --build /content/accuracy_evaluation/native/build -j

/content/accuracy_evaluation/native/build/opengp_eval_exporter \
    --model /content/models/Ornith-1.5-9B-Q4_K_M.gguf \
    --cases /content/drive/MyDrive/opengp_eval/cases/parity_pilot.jsonl \
    --out-dir /content/drive/MyDrive/opengp_eval/traces/traces_S_colab \
    --suite parity --mode forced_tokens --ctx-size 1024 --device gpu --lm-head gpu \
    --kv-dtype f16 --tensors embedding,block_0,final_norm,logits --verify-argmax-parity
```

---

## Failure-Prevention & Troubleshooting Tips for Colab

1. **Prevent idle tab disconnect:** Keep the Colab tab open in the foreground during runs; run only the tiny pilot first so a whole variant finishes in 1–3 minutes.
2. **Always copy model to `/content/models/`** rather than mmap'ing directly from `/content/drive/...` (Google Drive FUSE mmap is ~10× slower and can throw I/O errors during weight load).
3. **Libp2p connection stalls after `ASSIGN_STAGE`:**
   - First check Cell 6 TCP reachability.
   - Then set `"force_relay": true` in **both** `/content/eval_worker_colab.json` and Laptop's `config/eval_head_colab.json` (Colab blocks most inbound UDP hole-punching).
   - Confirm Oracle's **UDP 4001 and TCP 4001** are open in the OCI Security List *and* host firewall (`iptables`/`ufw`).
4. **CUDA OOM or slow fallback to CPU:**
   - Check `nvidia-smi` for leftover `opengp_executor` processes (`pkill -9 opengp_executor || true`).
   - Verify startup log says `[Executor] Hardware : CUDA` (not `CPU` or `Vulkan`).
   - For Ornith-1.5-9B on T4 (15 GB), lower `--ctx-size` to `1024` or `2048` and keep `vram_contribution_pct: 0.85`.
5. **Rebuild takes forever:** Cell 4b passes `-DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"` so it compiles only one arch (T4=`75`, L4=`89`, A100=`80`) and caches the binaries in Drive.
6. **`libopengp_libp2p.so: cannot open shared object file`:** Ensure `export LD_LIBRARY_PATH="/content/opengp_eval_support/build-eval:${LD_LIBRARY_PATH:-}"` is set (already in Cell 7).
7. **Always check `split_zstd` negotiated:** During variant `B` or `E`, watch the Laptop Head log for:
   `[Activation] Prefill payload ... -> ... bytes`
   If you don't see that line, double-check that `libzstd-dev` was installed before building on **both** Laptop and Colab and that `activation_host_id` differs between the two configs.
8. **Stop runtime when done:** Once `worker_wire_*.tar.gz` (and optional `traces_S_colab`) are in Drive, disconnect & delete the Colab runtime so you don't burn Pro compute units!
