# Overnight Headless Experiment Runbook (GCP VM + `google-colab-cli`)

Crash-resistant, **browser-free** overnight plan using:
- **GCP VM** (`nohup` auto-restart loops + persistent relay key `-key ~/opengp_gcp_services/relay.key`)
- **Google Colab CLI (`colab`)** for **both** single-node `L`/`S` AND distributed `A`–`E` (no University GPU server, no browser tab required, and running **both** Head and Worker inside Colab removes home-ISP jitter!)
- **Resilient supervisor** ([overnight_supervisor.sh](file:///home/pratheep/Projects/fyp/accuracy_evaluation/scripts/overnight_supervisor.sh)) with per-item SQLite checkpoints, automatic Head restart, Drive backups, and automatic `colab stop` on completion.

---

## Phase 0 — Local Preflight on Laptop (5 min)

### 0.1 Verify `colab` CLI auth & compute credits
```bash
colab --auth=oauth2 sessions
colab --auth=oauth2 usage
```
*(If `adc` is configured with all 4 scopes from `colab skill`, you can omit `--auth=oauth2`.)*

### 0.2 Freeze all datasets once locally (no GPU needed)
```bash
cd /home/pratheep/Projects/fyp/accuracy_evaluation
MODEL=/home/pratheep/Projects/fyp/opengp_dis_libp2p/models/Ornith-1.5-9B-Q4_K_M.gguf
L_EXP=native/build/llama_eval_exporter
PY=venv/bin/python

# WikiText-2 (choose 128 windows for overnight, or omit --max-windows for full test split)
"$PY" scripts/prepare_datasets.py \
  --datasets wikitext2-test --freeze-ppl \
  --exporter "$L_EXP" --model "$MODEL" \
  --ctx-size 512 --stride 256 --max-windows 128 \
  --out cases/wikitext2_overnight.jsonl

# EleutherAI lm-eval benchmarks (use --tier quick=100 or pilot=500)
for TASK in arc_easy arc_challenge hellaswag piqa winogrande; do
  "$PY" -m opengp_eval freeze-harness "$TASK" --tier quick \
    --out "cases/${TASK}_quick.jsonl" --exporter "$L_EXP" --model "$MODEL"
  "$PY" -m opengp_eval expand-loglikelihood "cases/${TASK}_quick.jsonl" \
    --out "cases/${TASK}_quick_choices.jsonl"
done
```

### 0.3 Pack updated code tarballs (includes relay `-key` fix & `2b18229`)
```bash
mkdir -p /tmp/eval_bundle
tar --exclude='build*' --exclude='models/*.gguf' --exclude='.git' \
  -czf /tmp/eval_bundle/opengp_eval_support.tar.gz \
  -C /home/pratheep/Projects/fyp opengp_eval_support
tar --exclude='venv' --exclude='runs' --exclude='native/build' --exclude='__pycache__' \
  -czf /tmp/eval_bundle/accuracy_evaluation.tar.gz \
  -C /home/pratheep/Projects/fyp accuracy_evaluation
```
Upload `opengp_eval_support.tar.gz` and `accuracy_evaluation.tar.gz` (and `cases/*.jsonl` if not mounted via Drive) to `MyDrive/opengp_eval/` once.

---

## Phase 1 — GCP VM: Persistent Coordinator + Relay (`nohup`)

1. **Firewall rules in GCP Console:** allow ingress on `TCP 8765`, `TCP 4001`, `UDP 4001` (ideally restrict `TCP 8765` to avoid internet scanner `426` spam, or leave open for dynamic Colab IPs).
2. **Copy `opengp_eval_support.tar.gz` & `gcp_start_services.sh` to GCP VM**, unpack, and launch:
```bash
ssh <USER>@<GCP_PUBLIC_IP>
tar -xzf opengp_eval_support.tar.gz -C ~
chmod +x ~/gcp_start_services.sh

# Starts BOTH relay (with persistent Ed25519 key) and coordinator under nohup auto-restart loops!
~/gcp_start_services.sh --public-ip <GCP_PUBLIC_IP>
```
3. **Verify status & copy the printed Relay Peer ID (it now stays identical across restarts!):**
```bash
~/gcp_start_services.sh --status
```
*(To stop cleanly after the experiment: `~/gcp_start_services.sh --stop`.)*

---

## Phase 2 — Single-Node `L` & `S` on Colab (`eval-single`, L4 GPU)

No home ISP involved, no browser tab needed!

```bash
# 1. Allocate L4 GPU (use T4 if L4 quota unavailable)
colab --auth=oauth2 new -s eval-single --gpu L4

# 2. Optional (recommended for overnight): mount Drive ONCE interactively for model/bin cache & backups
colab drivemount -s eval-single

# 3. Upload bootstrap + frozen cases (if not already in Drive)
colab upload -s eval-single scripts/colab_bootstrap.sh /content/colab_bootstrap.sh

# 4. Run full single-node bootstrap (builds llama.cpp@76559a2ae + OpenGP + native exporters)
colab ssh -s eval-single -- 'bash /content/colab_bootstrap.sh --role single'
```

Now run `validate-ppl`, `L`, and `S` directly on `eval-single` (writes straight to Drive if mounted):
```bash
colab ssh -s eval-single -- 'nohup bash -lc "
  set -euo pipefail
  MODEL=/content/models/Ornith-1.5-9B-Q4_K_M.gguf
  OUT=/content/drive/MyDrive/opengp_eval/traces/single_node
  mkdir -p \"\$OUT\"
  L_EXP=/content/accuracy_evaluation/native/build/llama_eval_exporter
  O_EXP=/content/accuracy_evaluation/native/build/opengp_eval_exporter
  CASES=/content/accuracy_evaluation/cases

  # Independent llama-perplexity check
  /content/llama_cpp/build/bin/llama-perplexity -m \"\$MODEL\" \
    -f /content/accuracy_evaluation/datasets/wikitext-2-raw-test.txt \
    -c 512 -ngl 99 --chunks 32 > \"\$OUT/llama_perplexity.log\" 2>&1

  # Parity + WikiText-2
  for PAIR in \"parity:parity_pilot.jsonl:embedding,block_0,final_norm,logits\" \"ppl:wikitext2_overnight.jsonl:\"; do
    IFS=: read -r SUITE FILE TENS <<< \"\$PAIR\"
    [[ -f \"\$CASES/\$FILE\" ]] || continue
    \"\$L_EXP\" --model \"\$MODEL\" --cases \"\$CASES/\$FILE\" --out-dir \"\$OUT/traces_L\" \
      --suite \"\$SUITE\" --mode forced_tokens --ctx-size 1024 --n-gpu-layers 99 --kv-dtype f16 --tensors \"\$TENS\"
    \"\$O_EXP\" --model \"\$MODEL\" --cases \"\$CASES/\$FILE\" --out-dir \"\$OUT/traces_S\" \
      --suite \"\$SUITE\" --mode forced_tokens --ctx-size 1024 --device gpu --lm-head gpu --kv-dtype f16 --tensors \"\$TENS\"
  done

  # EleutherAI lm-eval flattened choices
  for TASK in arc_easy arc_challenge hellaswag piqa winogrande; do
    FILE=\"\$CASES/\${TASK}_quick_choices.jsonl\"
    [[ -f \"\$FILE\" ]] || continue
    \"\$L_EXP\" --model \"\$MODEL\" --cases \"\$FILE\" --out-dir \"\$OUT/traces_L\" \
      --suite \"\$TASK\" --mode forced_tokens --ctx-size 1024 --n-gpu-layers 99 --kv-dtype f16 --tensors \"\"
    \"\$O_EXP\" --model \"\$MODEL\" --cases \"\$FILE\" --out-dir \"\$OUT/traces_S\" \
      --suite \"\$TASK\" --mode forced_tokens --ctx-size 1024 --device gpu --lm-head gpu --kv-dtype f16 --tensors \"\"
  done
  echo DONE_SINGLE_NODE > \"\$OUT/DONE\"
" > /tmp/single_node.log 2>&1 &'
```

Check progress anytime without a browser:
```bash
colab ssh -s eval-single -- 'tail -n 20 /tmp/single_node.log; ls -la /content/drive/MyDrive/opengp_eval/traces/single_node/DONE 2>/dev/null || true'
```
When `DONE` appears, download `single_node/` (if not pulling from Drive) and release the GPU immediately:
```bash
colab stop -s eval-single
```

---

## Phase 3 — Overnight Distributed Matrix (`A`–`E`) via **Two Colab VMs** (Recommended)

Putting **both** `eval-head` and `eval-worker` on Colab (coordinated by your GCP VM) eliminates home-ISP jitter and keeps your laptop completely out of the critical path overnight!

1. **Provision 2 sessions** (use `T4` for both, or `L4` for faster `lm_head` on Head!):
   ```bash
   colab --auth=oauth2 new -s eval-head --gpu T4
   colab --auth=oauth2 new -s eval-worker --gpu T4
   colab drivemount -s eval-head     # optional interactive mount for backups
   colab drivemount -s eval-worker   # optional interactive mount for cache/wire logs
   ```
2. **Bootstrap both in parallel** (restores cached `opengp_executor` + `libopengp_libp2p.so` in ~15s if Drive already has `sm_75`):
   ```bash
   colab upload -s eval-head scripts/colab_bootstrap.sh /content/colab_bootstrap.sh
   colab upload -s eval-worker scripts/colab_bootstrap.sh /content/colab_bootstrap.sh
   colab ssh -s eval-head -- 'bash /content/colab_bootstrap.sh --role head'
   colab ssh -s eval-worker -- 'bash /content/colab_bootstrap.sh --role worker'
   ```
3. **Write head & worker configs** using your **persistent GCP Relay Peer ID** with:
   - `"enable_ipv4": true`, `"strict_direct_udp": false`, `"force_relay": true`
   - `"fault_detection": {"peer_ping_enabled": false, "ack_timeout_ms": 60000}`
   - Distinct `activation_host_id` (`"colab-head"` vs `"colab-worker"`) so `split_zstd` negotiates!
4. **In your overnight YAML** (`ornith_overnight.yaml`), set:
   - `runner.artifact_storage: external`
   - `runner.max_attempts: 10`
   - `runner.cache_policy: cold`
5. **Launch Worker via `nohup`** on `eval-worker`:
   ```bash
   colab ssh -s eval-worker -- 'nohup bash -lc "
     export LD_LIBRARY_PATH=/content/opengp_eval_support/build-eval:\${LD_LIBRARY_PATH:-}
     /content/opengp_eval_support/build-eval/opengp_executor \
       --config /content/eval_worker_colab.json --role worker \
       --models-dir /content/models --device gpu --gpu-id 0 --kv-precision f16 \
       --wire-dtype fp32 --final-dtype fp32 --eval-mode \
       --trace-dir /content/traces/dist-B-fp32-zstd --trace-wire
   " > /tmp/worker.log 2>&1 &'
   ```
6. **Launch Supervisor via `nohup`** inside `eval-head` (so even closing your laptop won't stop it!):
   ```bash
   colab upload -s eval-head scripts/overnight_supervisor.sh /content/overnight_supervisor.sh
   colab ssh -s eval-head -- 'chmod +x /content/overnight_supervisor.sh && nohup /content/overnight_supervisor.sh \
     --experiment ornith-overnight-v1 --backend dist-B-fp32-zstd \
     --eval-dir /content/accuracy_evaluation \
     --head-cmd "LD_LIBRARY_PATH=/content/opengp_eval_support/build-eval /content/opengp_eval_support/build-eval/opengp_executor --config /content/eval_head_colab.json --role server --models-dir /content/models --device gpu --gpu-id 0 --http-host 127.0.0.1 --http-port 18082 --no-prefix-cache --eval-mode --wire-dtype fp32 --final-dtype fp32 --trace-dir /content/traces/dist-B-fp32-zstd --trace-wire" \
     --gcp-host <GCP_PUBLIC_IP> --gcp-port 8765 \
     --backup-dir /content/drive/MyDrive/opengp_eval/runs \
     --max-restarts 10 \
     > /tmp/supervisor_B.log 2>&1 &'
   ```
   *(If you instead run the supervisor from your Laptop inside `tmux`, pass `--colab-stop "eval-head,eval-worker"` so VMs auto-release when finished.)*

---

## Phase 4 — Morning Verification Checklist

1. **Check no Colab VMs are still burning credits:**
   ```bash
   colab --auth=oauth2 sessions
   colab --auth=oauth2 usage
   ```
   Run `colab stop -s <name>` on anything still alive, and `~/gcp_start_services.sh --stop` on GCP VM.
2. **Pull logs/artifacts** from Drive (`MyDrive/opengp_eval/runs/` and `traces/`).
3. **Audit lossless wire round-trip (variants `B` and `E`):**
   ```bash
   venv/bin/python -m opengp_eval merge-wire \
     --wire-dirs /tmp/eval_head_B/wire /tmp/eval_worker_B/wire \
     --out /tmp/wire_B/packets.jsonl
   venv/bin/python -m opengp_eval audit-wire /tmp/wire_B/packets.jsonl
   ```
4. **Generate full matrix report, replay table, & publication plots:**
   ```bash
   venv/bin/python -m opengp_eval replay-compression \
     runs/ornith-overnight-v1/artifacts/llama-cpp/r0/parity \
     --tensors block_0,final_norm --out runs/ornith-overnight-v1/replay.json
   venv/bin/python -m opengp_eval report ornith-overnight-v1 \
     --plots --replay-json runs/ornith-overnight-v1/replay.json --partition-cuts 2
   ```
5. **Quick sanity checks on `report.md`:**
   - All `coverage` counts 100% `ok` (zero `INVALID` verdicts).
   - `traces_L/llama_perplexity.log` agrees with `L` PPL in `report.md`.
   - Confirm `git status` on `others/llama_cpp` is clean.
