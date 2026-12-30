# Smoke / Pilot Experiment Setup Guide (Phases 1–4)

Active, step-by-step runbook for running the **Ornith-1.5-9B-Q4_K_M** evaluation pilot across your exact 4-node setup:

```text
  [University GPU Server]               [Oracle Public VM]
   L: llama_eval_exporter                coordinator.py (:8765)
   S: opengp_eval_exporter               opengp_libp2p_relay (:4001)
   (unconfounded S vs L)                    ▲            ▲
           │                                │            │
     copy traces_L/S                  WebSocket       libp2p
     (NPZ + JSONL)                    control      Circuit Relay v2
           ▼                                │            │
      [Your Laptop] ◄─────── Head (:18082) ─┘            └─ Worker [Google Colab Pro GPU]
   opengp_executor (Head)                                    opengp_executor (Worker, CUDA)
   opengp_eval CLI (controller)                              (plus optional S_colab control)
```

> **Colab-specific instructions** (Drive mounting, Go 1.26 install, CUDA build caching, model download, NAT/IPv4/disconnect troubleshooting) live in [colab_worker_guide.md](file:///home/pratheep/Projects/fyp/accuracy_evaluation/scripts/colab_worker_guide.md).

---

## Key Rules Before You Start

1. **Same GGUF everywhere:** Verify identical `sha256sum` on University server, Laptop, and Colab.
   - Expected file: `Ornith-1.5-9B-Q4_K_M.gguf` (~5.4 GiB; previous manifest digest in `runs/current-deployment.json` was `70c112196e0b7023803c9762752e46d29e612a92c83f995bc3ba1ceb07e8fab6` — always re-verify with `sha256sum`).
2. **Keep `others/llama_cpp` strictly unmodified** on both Laptop and University server.
3. **Keep `--tail-lm-head off` for `/eval/forced_tokens`:** The distributed teacher-forced endpoint requires the LM head on the Head node (Laptop).
4. **Avoid hardware confounding:**
   - **S vs L:** Run both on the **University GPU server** (same GPU/driver).
   - **A vs S:** Optionally run a small **`S_colab`** trace on Colab single-node (see [colab_worker_guide.md](file:///home/pratheep/Projects/fyp/accuracy_evaluation/scripts/colab_worker_guide.md)) so partitioning isn't mixed with Uni-GPU vs Colab-GPU differences.
   - **B vs A, C vs A, D vs C, E vs D:** All run on the **same Laptop + Colab + Oracle** topology, so every delta is unconfounded.
5. **Pilot size first:** Keep the pilot tiny (20 smoke + 5–10 parity + 16–32 WikiText-2 windows) before running large benchmarks.

---

## Master Per-Node Checklist

### Node 1 — Your Laptop (Source of Truth + Head + Controller)
- [ ] Commit & push (or tar/rsync) both local branches:
  - OpenGP: `/home/pratheep/Projects/fyp/opengp_eval_support` (`ext/accuracy_evaluation_support`)
  - Eval framework: `/home/pratheep/Projects/fyp/accuracy_evaluation` (`feat/v2-evaluation-framework`)
- [ ] Frozen dataset files created once on Laptop:
  - `datasets/wikitext-2-raw-test.txt`
  - `cases/smoke.jsonl` (already exists — 20 prompts)
  - `cases/parity_pilot.jsonl` (5–10 forced-token prompts)
  - `cases/wikitext2_pilot.jsonl` (16–32 WikiText-2 windows, `ctx=512, stride=256`)
- [ ] Laptop OpenGP rebuilt **with libp2p** (`./scripts/build_eval_stack.sh --vulkan --with-libp2p` or `--cpu --with-libp2p`).
- [ ] `Ornith-1.5-9B-Q4_K_M.gguf` accessible in `opengp_eval_support/models/` (symlink or copy from `opengp_dis_libp2p/models/`).
- [ ] `libzstd-dev` / `zlib` present (`CMake` prints `OpenGP: lossless activation compression available`).
- [ ] `go version` >= `1.26.0` (verified: Laptop has `go1.27.5`).
- [ ] `curl`, `rsync`, and `accuracy_evaluation/venv` working.
- [ ] Head config JSON created (`config/eval_head_colab.json`) with Oracle coordinator IP + **fresh** relay multiaddr + `enable_ipv4: true`.

### Node 2 — Oracle Public VM (Coordinator + libp2p Relay)
- [ ] Firewall / OCI Security List ingress rules open:
  - `TCP 8765` (Coordinator WebSocket)
  - `TCP 4001` and `UDP 4001` (libp2p Circuit Relay v2 + QUIC)
- [ ] `opengp_eval_support` synced (only `coordinator/` + `vendor/libp2p_bridge/` needed).
- [ ] Python venv with `websockets>=10.0` installed.
- [ ] Go >= `1.26.0` installed and `opengp_libp2p_relay` binary built.
- [ ] No GPU and **no model file** needed on Oracle.

### Node 3 — University GPU Server (Single-Node `L` and `S` Reference)
- [ ] `opengp_eval_support` (`ext/accuracy_evaluation_support`) and `accuracy_evaluation` (`feat/v2-evaluation-framework`) synced.
- [ ] `others/llama_cpp` cloned at pinned commit `76559a2ae` (**unmodified**) and built with CUDA (`libllama.so`, `libllama-common.so`, `llama-perplexity`).
- [ ] `nvcc` (CUDA Toolkit), `cmake`, `ninja` (or `make`), `libzstd-dev`, `zlib1g-dev` available.
- [ ] `Ornith-1.5-9B-Q4_K_M.gguf` present with matching `sha256sum`.
- [ ] Frozen `cases/smoke.jsonl`, `cases/parity_pilot.jsonl`, `cases/wikitext2_pilot.jsonl` copied from Laptop.
- [ ] Built with `./scripts/build_eval_stack.sh --cuda --no-libp2p` (no Go/libp2p needed here!).
- [ ] Outputs `traces_L/`, `traces_S/`, `tok_L/`, `tok_S/` copied back to Laptop.

### Node 4 — Google Colab Pro GPU VM (Distributed CUDA Worker)
- [ ] Follow full walkthrough in [colab_worker_guide.md](file:///home/pratheep/Projects/fyp/accuracy_evaluation/scripts/colab_worker_guide.md).
- [ ] GPU runtime selected (L4 24GB or A100 40GB preferred; T4 15GB works for Ornith-1.5-9B Q4_K_M).
- [ ] Google Drive mounted for binary/model/wire caching.
- [ ] `libzstd-dev`, `zlib1g-dev`, and **Go >= 1.26.0** installed.
- [ ] `opengp_eval_support` (`ext/accuracy_evaluation_support`) copied/cloned and built with CUDA + diagnostics + libp2p.
- [ ] `Ornith-1.5-9B-Q4_K_M.gguf` downloaded/copied with matching `sha256sum`.
- [ ] Worker config JSON (`eval_worker_colab.json`) pointing to Oracle VM + fresh relay multiaddr + `enable_ipv4: true`.
- [ ] Wire capture logs (`wire/recv_packets.jsonl` + `wire/recv/*.bin`) copied back to Laptop after variants `B` and `E`.

---

## Step 1 — Transfer Code & Freeze Pilot Datasets (On Laptop)

> Right now, changes in `opengp_eval_support` (`ext/accuracy_evaluation_support`) and `accuracy_evaluation` (`feat/v2-evaluation-framework`) are **uncommitted locally**. Either commit & push them to GitHub (recommended) or pack tarballs with `tar`.

### Option A: Commit & push branches (recommended)
```bash
# OpenGP branch
git -C /home/pratheep/Projects/fyp/opengp_eval_support status
git -C /home/pratheep/Projects/fyp/opengp_eval_support add -A
git -C /home/pratheep/Projects/fyp/opengp_eval_support commit -m "feat(eval): add diagnostics, runtime manifest, wire tap, and forced_tokens support"
git -C /home/pratheep/Projects/fyp/opengp_eval_support push -u origin ext/accuracy_evaluation_support

# accuracy_evaluation branch
git -C /home/pratheep/Projects/fyp/accuracy_evaluation status
git -C /home/pratheep/Projects/fyp/accuracy_evaluation add -A
git -C /home/pratheep/Projects/fyp/accuracy_evaluation commit -m "feat(eval-v2): add native exporters, numerical metrics, perplexity, and stats"
git -C /home/pratheep/Projects/fyp/accuracy_evaluation push -u origin feat/v2-evaluation-framework
```

### Option B: Pack tarballs (no GitHub push needed)
```bash
mkdir -p /tmp/eval_bundle
tar --exclude='build*' --exclude='models/*.gguf' --exclude='.git' \
  -czf /tmp/eval_bundle/opengp_eval_support.tar.gz \
  -C /home/pratheep/Projects/fyp opengp_eval_support
tar --exclude='venv' --exclude='.venv' --exclude='runs' --exclude='native/build' --exclude='__pycache__' \
  -czf /tmp/eval_bundle/accuracy_evaluation.tar.gz \
  -C /home/pratheep/Projects/fyp accuracy_evaluation
ls -lh /tmp/eval_bundle/
```

### Freeze the Pilot Datasets Once (On Laptop)
```bash
cd /home/pratheep/Projects/fyp/accuracy_evaluation
MODEL=/home/pratheep/Projects/fyp/opengp_dis_libp2p/models/Ornith-1.5-9B-Q4_K_M.gguf
L_EXP=native/build/llama_eval_exporter
PY=venv/bin/python

# 1. Verify Ornith GGUF SHA-256 (record this exact hash!)
sha256sum "$MODEL"

# 2. Download WikiText-2 test split once into datasets/
"$PY" scripts/prepare_datasets.py --datasets wikitext2-test

# 3. Freeze 32 WikiText-2 windows (ctx=512, stride=256, NO full logits -> tiny files)
"$PY" scripts/prepare_datasets.py \
  --datasets wikitext2-test --freeze-ppl \
  --exporter "$L_EXP" --model "$MODEL" \
  --ctx-size 512 --stride 256 --max-windows 32 \
  --out cases/wikitext2_pilot.jsonl

# 4. Tokenize smoke.jsonl with llama.cpp and freeze 5 parity prompts (5 positions each)
"$L_EXP" --model "$MODEL" --cases cases/smoke.jsonl --out-dir /tmp/ornith_tok_L --mode tokenize --no-think
"$PY" - <<'PYEOF'
import json
from pathlib import Path
rows = [json.loads(l) for l in Path("/tmp/ornith_tok_L/tokenization.jsonl").read_text().splitlines() if l.strip()]
cases = []
for r in rows[:5]:
    ids = r["token_ids"]
    n = len(ids) - 1
    pos = sorted(set([0, n // 4, n // 2, (3 * n) // 4, n - 1]))
    cases.append({
        "id": r["id"],
        "ids": ids,
        "positions": pos,
        "vocab_sha256": r["vocab_sha256"],
    })
Path("cases/parity_pilot.jsonl").write_text("\n".join(json.dumps(c) for c in cases) + "\n")
print("Wrote", len(cases), "parity cases, vocab_sha256 =", rows[0]["vocab_sha256"])
PYEOF
```

### Build Laptop Head **with libp2p**
Remember: our earlier local verification built Laptop `build-eval` with `-DOPENGP_LIBP2P=OFF`. Rebuild it **with libp2p** before talking to Colab:

```bash
cd /home/pratheep/Projects/fyp/accuracy_evaluation
ln -sf /home/pratheep/Projects/fyp/opengp_dis_libp2p/models/Ornith-1.5-9B-Q4_K_M.gguf \
       /home/pratheep/Projects/fyp/opengp_eval_support/models/Ornith-1.5-9B-Q4_K_M.gguf
./scripts/build_eval_stack.sh --cpu --with-libp2p
# (Use --vulkan --with-libp2p if you want Vulkan iGPU on Laptop, or --cpu for deterministic Head)
```

Confirm CMake prints **both**:
- `OpenGP: Evaluation diagnostics ENABLED (OPENGP_ENABLE_DIAGNOSTICS=ON)`
- `OpenGP: Go found (...) — enabling libp2p transport`
- `OpenGP: lossless activation compression available`

---

## Step 2 — Oracle Public VM Setup (Coordinator + libp2p Relay)

Copy `opengp_eval_support` (or clone branch `ext/accuracy_evaluation_support`) to Oracle VM:

```bash
# Install Go >= 1.26 if not already installed, then:
cd ~/opengp_eval_support

# Terminal 1: Build & run Circuit Relay v2
cd vendor/libp2p_bridge
go build -o ~/opengp_libp2p_relay ./cmd/relay
# Replace <ORACLE_PUBLIC_IP> with Oracle's real public IPv4 (e.g. 140.245.231.0)
~/opengp_libp2p_relay -port 4001 -public-ip <ORACLE_PUBLIC_IP>
```

**Copy the printed multiaddrs** (both `/udp/4001/quic-v1/p2p/<PEER_ID>` and `/tcp/4001/p2p/<PEER_ID>`).

```bash
# Terminal 2: Run Coordinator (--tail-lm-head off is required for /eval/forced_tokens!)
cd ~/opengp_eval_support/coordinator
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 coordinator.py --host 0.0.0.0 --port 8765 --planner base --tail-lm-head off
```

Verify both ports are reachable from outside (`TCP 8765`, `TCP/UDP 4001` in OCI Security List + `ufw`/`iptables`).

---

## Step 3 — University GPU Server (`L` and `S` Reference)

Copy to the University server:
- `opengp_eval_support` (`ext/accuracy_evaluation_support`)
- `accuracy_evaluation` (`feat/v2-evaluation-framework`)
- Frozen cases from Laptop: `cases/smoke.jsonl`, `cases/parity_pilot.jsonl`, `cases/wikitext2_pilot.jsonl`
- Verify `others/llama_cpp` is **unmodified** at commit `76559a2ae` and built with CUDA.

```bash
# Copy frozen cases from Laptop -> Uni server
scp /home/pratheep/Projects/fyp/accuracy_evaluation/cases/{smoke,parity_pilot,wikitext2_pilot}.jsonl \
    <USER>@<UNI_SERVER>:~/fyp/accuracy_evaluation/cases/
```

On the University GPU server:
```bash
cd ~/fyp/accuracy_evaluation
MODEL=~/fyp/opengp_dis_libp2p/models/Ornith-1.5-9B-Q4_K_M.gguf
sha256sum "$MODEL"   # MUST match Laptop!

# 1. Build OpenGP (CUDA + diagnostics, NO libp2p needed) + native exporters
./scripts/build_eval_stack.sh --cuda --no-libp2p

L_EXP=native/build/llama_eval_exporter
O_EXP=native/build/opengp_eval_exporter
OUT=~/fyp/eval_uni_out
mkdir -p "$OUT"

# 2. Check vocab_sha256 matches identically
"$L_EXP" --model "$MODEL" --mode vocab_hash
"$O_EXP" --model "$MODEL" --mode vocab_hash

# 3. Tokenization parity check on Ornith-1.5-9B
"$L_EXP" --model "$MODEL" --cases cases/smoke.jsonl --out-dir "$OUT/tok_L" --mode tokenize --no-think
"$O_EXP" --model "$MODEL" --cases cases/smoke.jsonl --out-dir "$OUT/tok_S" --mode tokenize --no-think
./venv/bin/python -m opengp_eval compare-tokenization "$OUT/tok_L/tokenization.jsonl" "$OUT/tok_S/tokenization.jsonl" || true

# 4. Forced-token layer parity (L vs S)
TENSORS="embedding,block_0,final_norm,logits"
"$L_EXP" --model "$MODEL" --cases cases/parity_pilot.jsonl --out-dir "$OUT/traces_L" \
  --suite parity --mode forced_tokens --ctx-size 1024 --n-gpu-layers 99 --kv-dtype f16 --tensors "$TENSORS"
"$O_EXP" --model "$MODEL" --cases cases/parity_pilot.jsonl --out-dir "$OUT/traces_S" \
  --suite parity --mode forced_tokens --ctx-size 1024 --device gpu --lm-head gpu --kv-dtype f16 \
  --tensors "$TENSORS" --verify-argmax-parity

# 5. WikiText-2 pilot perplexity (target_logprobs only — no full logits!)
"$L_EXP" --model "$MODEL" --cases cases/wikitext2_pilot.jsonl --out-dir "$OUT/traces_L" \
  --suite ppl --mode forced_tokens --ctx-size 1024 --n-gpu-layers 99 --kv-dtype f16 --tensors ""
"$O_EXP" --model "$MODEL" --cases cases/wikitext2_pilot.jsonl --out-dir "$OUT/traces_S" \
  --suite ppl --mode forced_tokens --ctx-size 1024 --device gpu --lm-head gpu --kv-dtype f16 --tensors ""
```

> **Note:** Check Ornith's layer count before adding middle layers to `TENSORS` (e.g., if `n_layers=32`, you can also capture `block_15,block_31`). Always pass identical `--tensors` to both `L_EXP` and `O_EXP`.

### Copy `traces_L/` and `traces_S/` back to Laptop
```bash
# Run on Laptop
mkdir -p /home/pratheep/Projects/fyp/accuracy_evaluation/runs/ornith_pilot_traces
rsync -avz <USER>@<UNI_SERVER>:~/fyp/eval_uni_out/ \
  /home/pratheep/Projects/fyp/accuracy_evaluation/runs/ornith_pilot_traces/
```

*(You can stop the University GPU server now — `L` and `S` are frozen on disk!)*

---

## Step 4 — Prepare Experiment YAML on Laptop

Create `/home/pratheep/Projects/fyp/accuracy_evaluation/ornith_pilot.yaml` and prepare it:

```yaml
version: 2
experiment: ornith-pilot-v1
reference: llama-cpp
model:
  gguf: ../opengp_dis_libp2p/models/Ornith-1.5-9B-Q4_K_M.gguf
  context_tokens: 1024
  kv_dtype: fp16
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
  output_dir: runs
  concurrency: 1
  timeout_seconds: 600
  max_attempts: 2
  cache_policy: cold
  artifact_storage: external
suites:
  - name: parity
    source: cases/parity_pilot.jsonl
    mode: forced_tokens
    tensors: [embedding, block_0, final_norm, logits]
  - name: ppl
    source: cases/wikitext2_pilot.jsonl
    mode: forced_tokens
    tensors: []
backends:
  - name: llama-cpp
    adapter: llama_cpp
    url: http://127.0.0.1:18080/v1/chat/completions
    model_id: Ornith-1.5-9B-Q4_K_M.gguf
  - name: opengp-single
    adapter: opengp
    url: http://127.0.0.1:18081/v1/chat/completions
    model_id: Ornith-1.5-9B-Q4_K_M.gguf
  - name: dist-A-fp32-raw
    adapter: opengp
    url: http://127.0.0.1:18082/v1/chat/completions
    model_id: Ornith-1.5-9B-Q4_K_M.gguf
    deployment: {stages: 2, lm_head: head, wire: fp32, final: fp32, codec: raw}
  - name: dist-B-fp32-zstd
    adapter: opengp
    url: http://127.0.0.1:18082/v1/chat/completions
    model_id: Ornith-1.5-9B-Q4_K_M.gguf
    deployment: {stages: 2, lm_head: head, wire: fp32, final: fp32, codec: split_zstd}
  - name: dist-C-fp16-fp32
    adapter: opengp
    url: http://127.0.0.1:18082/v1/chat/completions
    model_id: Ornith-1.5-9B-Q4_K_M.gguf
    deployment: {stages: 2, lm_head: head, wire: fp16, final: fp32, codec: raw}
  - name: dist-D-fp16-fp16
    adapter: opengp
    url: http://127.0.0.1:18082/v1/chat/completions
    model_id: Ornith-1.5-9B-Q4_K_M.gguf
    deployment: {stages: 2, lm_head: head, wire: fp16, final: fp16, codec: raw}
  - name: dist-E-fp16-zstd
    adapter: opengp
    url: http://127.0.0.1:18082/v1/chat/completions
    model_id: Ornith-1.5-9B-Q4_K_M.gguf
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
```

Prepare & import `L` and `S`:
```bash
cd /home/pratheep/Projects/fyp/accuracy_evaluation
PY=venv/bin/python

"$PY" -m opengp_eval prepare ornith_pilot.yaml
"$PY" -m opengp_eval run ornith-pilot-v1 --backend llama-cpp --traces runs/ornith_pilot_traces/traces_L
"$PY" -m opengp_eval run ornith-pilot-v1 --backend opengp-single --traces runs/ornith_pilot_traces/traces_S
"$PY" -m opengp_eval report ornith-pilot-v1 --partial
```

*(Right here you already get your full **L vs S** Ornith-1.5-9B CUDA report before even turning on Colab!)*

---

## Step 5 — Run Distributed Variants `A, B, C, D, E` (Laptop Head + Colab Worker + Oracle)

Create `/home/pratheep/Projects/fyp/opengp_eval_support/config/eval_head_colab.json` on your Laptop (replace `<ORACLE_COORD_IP>`, `<ORACLE_RELAY_IP>`, and `<RELAY_PEER_ID>` with the values printed in Step 2):

```json
{
  "coordinator": {
    "ws_url": "ws://<ORACLE_COORD_IP>:8765",
    "heartbeat_interval_sec": 5.0,
    "reconnect_backoff_ms": 2000
  },
  "node": {
    "activation_host_id": "laptop-head",
    "models_dir": "./models",
    "device": "cpu",
    "threads": 0,
    "vram_contribution_pct": 0.5,
    "kv_precision": "f16",
    "lm_head_device": "cpu"
  },
  "communicator": {
    "transport": "libp2p",
    "activation_dtype": "fp32",
    "final_hidden_dtype": "fp32",
    "listen_host": "0.0.0.0",
    "listen_port": 9001,
    "connect_timeout_ms": 30000,
    "io_timeout_ms": 600000,
    "max_message_mb": 128,
    "libp2p": {
      "relay_addrs": [
        "/ip4/<ORACLE_RELAY_IP>/udp/4001/quic-v1/p2p/<RELAY_PEER_ID>",
        "/ip4/<ORACLE_RELAY_IP>/tcp/4001/p2p/<RELAY_PEER_ID>"
      ],
      "enable_hole_punching": true,
      "allow_loopback": false,
      "enable_ipv4": true,
      "enable_ipv6": true,
      "force_relay": false,
      "strict_direct_udp": false,
      "force_dcutr": false
    }
  }
}
```

> **If direct UDP hole-punching stalls on Colab/home Wi-Fi**, set `"force_relay": true` in **both** Head and Worker configs so traffic rides reliably over Oracle's Circuit Relay v2.

### Matrix Loop (run one variant at a time)

Start the **Colab Worker** first (exact cell in [colab_worker_guide.md](file:///home/pratheep/Projects/fyp/accuracy_evaluation/scripts/colab_worker_guide.md)), then start the **Laptop Head** and run `opengp-eval`:

| Variant | Worker & Head flags | `--trace-wire`? |
|---|---|---|
| `dist-A-fp32-raw` | `--wire-dtype fp32 --final-dtype fp32 --no-activation-compression` | No |
| `dist-B-fp32-zstd` | `--wire-dtype fp32 --final-dtype fp32` | **Yes** |
| `dist-C-fp16-fp32` | `--wire-dtype fp16 --final-dtype fp32 --no-activation-compression` | No |
| `dist-D-fp16-fp16` | `--wire-dtype fp16 --final-dtype fp16 --no-activation-compression` | No |
| `dist-E-fp16-zstd` | `--wire-dtype fp16 --final-dtype fp16` | **Yes** |

**Laptop Head command (example for `dist-B-fp32-zstd`):**
```bash
cd /home/pratheep/Projects/fyp/opengp_eval_support
BNAME=dist-B-fp32-zstd
./build-eval/opengp_executor \
  --config config/eval_head_colab.json \
  --role server \
  --model Ornith-1.5-9B-Q4_K_M.gguf \
  --ctx-size 1024 --min-nodes 2 \
  --wire-dtype fp32 --final-dtype fp32 \
  --host 127.0.0.1 --port 18082 \
  --no-think --no-prefix-cache \
  --eval-mode --trace-dir "/tmp/eval_head_${BNAME}" --trace-wire
```

Wait until you see `[Distributed Server] ... Listening at http://127.0.0.1:18082/v1`, then in another Laptop terminal:
```bash
cd /home/pratheep/Projects/fyp/accuracy_evaluation
venv/bin/python -m opengp_eval run ornith-pilot-v1 --backend dist-B-fp32-zstd --online-forced
```

Stop both Head and Worker before starting the next variant (`A → B → C → D → E`). Check `GET http://127.0.0.1:18082/eval/manifest` if unsure which variant is running (`opengp_eval` also checks it automatically and refuses mismatches!).

---

## Step 6 — Wire Audit & Final Report (On Laptop)

For lossless variants **`B`** and **`E`**, copy `<colab_wire_dir>/wire/` from Google Drive (or Colab download) to `/tmp/eval_worker_<BNAME>/wire/`, then verify 0 byte mismatches:

```bash
cd /home/pratheep/Projects/fyp/accuracy_evaluation
PY=venv/bin/python

for BNAME in dist-B-fp32-zstd dist-E-fp16-zstd; do
  "$PY" -m opengp_eval merge-wire \
    --wire-dirs "/tmp/eval_head_${BNAME}/wire" "/tmp/eval_worker_${BNAME}/wire" \
    --out "/tmp/packets_${BNAME}.jsonl"
  "$PY" -m opengp_eval audit-wire "/tmp/packets_${BNAME}.jsonl"
done

# Generate full unified matrix report
"$PY" -m opengp_eval report ornith-pilot-v1
cat runs/ornith-pilot-v1/reports/_all/report.md
```

---

## Quick Failure Reference

| Symptom | Cause | Fix |
|---|---|---|
| `OpenGP: missing Zstd or zlib development files` | Missing dev headers | `sudo apt install -y libzstd-dev zlib1g-dev` on **both** Laptop & Colab |
| `vocab_sha256 mismatch` | Different GGUF file across nodes | Re-check `sha256sum` of `Ornith-1.5-9B-Q4_K_M.gguf` on every node |
| `Backend evidence or runtime manifest changed` | Switched variant without changing `--backend` name or forgot `--wire-dtype`/`--final-dtype` | Match flags to backend row in `ornith_pilot.yaml` |
| `/eval/forced_tokens currently requires --tail-lm-head off` | Coordinator ran with `--tail-lm-head auto` or `on` | Restart Coordinator with `--tail-lm-head off` |
| `Distributed deployment.codec mismatch` | `split_zstd` didn't negotiate | Confirm distinct `activation_host_id`, both built with Zstd, and `--no-activation-compression` omitted |
| `No compressed packets captured` in `audit-wire` | Sequences too short (`< 4096` bytes) or raw fallback | Use `parity_pilot` / `wikitext2_pilot` (`n_tokens >= 2`, prefill `step_id=0`) |
| `HTTP timeout` on long prefill | Relay throughput slow for 512-tok return batch | Increase `timeout_seconds` in YAML and `io_timeout_ms: 600000` in executor JSON |
