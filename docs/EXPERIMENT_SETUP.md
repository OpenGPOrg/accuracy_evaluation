# Experiment Setup & Provenance

All experiments used strictly pinned weights, unmodified reference code, cold KV/recurrent caches, and verified runtime manifests.

---

## 1. Model Under Test

| Property | Value |
|---|---|
| Checkpoint | `Ornith-1.5-9B-Q4_K_M.gguf` |
| Architecture | `qwen35` (hybrid SSM / Gated DeltaNet; `full_attention_interval = 4`) |
| Layers | `32` compute layers (`block_count = 33` including `nextn_predict_layers = 1`) |
| Dimensions | `d_model = 4096`, `ffn = 12288`, `n_head = 16`, `n_head_kv = 4`, `n_vocab = 248320` |
| Size | `5,780,090,816` bytes (~5.4 GiB) |
| `gguf_sha256` | `70c112196e0b7023803c9762752e46d29e612a92c83f995bc3ba1ceb07e8fab6` |
| `vocab_sha256` (`opengp-vocab-v2`) | `c03c30d79e4d23b43dfbfce62b1cbd0a944852f22d9742ecee59f730a7949e53` |
| Special tokens | `eos_id = 248046` (`<\|im_end\|>`), `bos_id` absent in GGUF (`llama.cpp` defaults `11`; OpenGP `-1`) |
| Precision / Context | `kv_dtype = f16`, `ctx_size = 1024`, `thinking = false`, `cache_policy = cold` |

---

## 2. Software & Branch Pins

| Repository | Branch / Commit | Role |
|---|---|---|
| `others/llama_cpp` | `master` @ **`76559a2ae`** (strictly unmodified) | Ground-truth reference engine (`llama_eval_exporter`, `llama-perplexity`) |
| `OpenGP_DIS` (`opengp_eval_support`) | `ext/accuracy_evaluation_support` @ **`999aacb`** | OpenGP engine with `-DOPENGP_ENABLE_DIAGNOSTICS=ON`, `opengp-vocab-v2`, libp2p mid-frame activity refresh, `RECONNECT_PEER` fault recovery, and persistent relay `-key` |
| `accuracy_evaluation` | `feat/v2-evaluation-framework` | Python controller, native exporters, `lm-eval 0.4.13`, `matplotlib 3.11.2`, `zstandard 0.26.0`, overnight scripts |

Key OpenGP build options:
- CUDA builds: `-DOPENGP_CUDA=ON -DOPENGP_VULKAN=OFF -DOPENGP_ENABLE_DIAGNOSTICS=ON -DOPENGP_LIBP2P=ON -DCMAKE_CUDA_ARCHITECTURES=<sm_arch>`
- `flash_attn = true`, `swiglu_fused = true`, `set_rows = true`, `prefix_cache_enabled = false`

---

## 3. Experimental Runs & Hardware Environments

### Run A — Primary Controlled Matrix (`ornith-overnight-v1`)
- **Platform:** Google Colab Pro **Tesla T4** (`15,360 MiB` VRAM, `sm_75`, `2` vCPU cores), CUDA Toolkit `13.0.88`.
- **Single-node (`L` & `S`):** Both `llama_eval_exporter` and `opengp_eval_exporter` ran natively on the same T4 GPU (`eval-single`), plus independent `llama-perplexity` (`32` chunks, `ctx=512`).
- **Distributed (`A`–`E`):** 2-stage pipeline inside `eval-worker` (Tesla T4, `vram_contribution_pct = 0.48` per process, **5,343 / 15,360 MiB** peak VRAM used), `ipv4_tcp` loopback with **distinct `activation_host_id`s** (`colab-head-host` vs `colab-worker-host`) so the Coordinator negotiated real `split_zstd` compression identically to multi-node WAN runs:
  - **Head (`node-02`):** `layers [0..16)`, `lm_head = head` (`CUDA Tesla T4`)
  - **Worker (`node-01`):** `layers [16..32)` (`CUDA Tesla T4`)
- **Suites (633 items / backend, 4,431 total scored items):**
  - `parity`: 5 prompts (`sum`, `capital`, `unicode`, `code`, `json`), 5 positions each, tensors `[embedding, block_0, final_norm, logits]`
  - `ppl`: 128 WikiText-2 test windows (`ctx=512`, `stride=256`, target logprobs only)
  - `arc_easy`, `arc_challenge`, `hellaswag`, `piqa`, `winogrande`: 100 items each (`quick` tier, `1,600` choice rows total, `metric: acc_norm`)
- **Why 1-VM T4 loopback for `A`–`E`?** Colab Pro limits accounts to 1 concurrent GPU session, and running both stages on the exact same T4 hardware as `L` and `S` eliminates hardware/ISP confounding while running **~28× faster** (`5.06s` vs `~140s` per 512-token window).

### Run B — University GPU Server Single-Node Pilot
- **Platform:** `NVIDIA GeForce RTX 4070 Ti SUPER` (CUDA `12.0.140`).
- **Scope:** Tokenization parity (`20` chat prompts), `parity` (`5` cases), and WikiText-2 pilot (`32` windows, `8,845` tokens) comparing `L` vs `S`.

### Run C — Live WAN Heterogeneous `CPU → GPU` Pilot (`ornith-pilot-v1`)
- **Head:** Laptop CPU (`2` threads, `layers [0..2)`, `lm_head = head`)
- **Worker:** Colab **Tesla T4** (`layers [2..32)`)
- **Coordinator & Relay:** GCP public VM (`104.197.42.164`, Coordinator `:8765`, libp2p Circuit Relay v2 `:4001`, `force_relay: true`, `split_zstd`)
- **Scope:** `dist-B-fp32-zstd` on `parity` (`5/5`) and WikiText-2 pilot (`32/32`, `8,845` tokens).

---

## 4. Deployment Matrix Definitions

| Backend | Stages | `wire` (Fwd) | `final` (Return) | Codec | Purpose |
|---|---:|---|---|---|---|
| `llama-cpp` (`L`) | 1 | — | — | — | Unmodified ground-truth reference |
| `opengp-single` (`S`) | 1 | — | — | — | Isolates engine correctness (`L → S`) |
| `dist-A-fp32-raw` (`A`) | 2 | `fp32` | `fp32` | `raw` | Isolates partitioning overhead (`S → A`) |
| `dist-B-fp32-zstd` (`B`) | 2 | `fp32` | `fp32` | `split_zstd` | Proves lossless FP32 compression (`A → B`) |
| `dist-C-fp16-fp32` (`C`) | 2 | `fp16` | `fp32` | `raw` | Isolates forward FP16 activation cast (`A → C`) |
| `dist-D-fp16-fp16` (`D`) | 2 | `fp16` | `fp16` | `raw` | Isolates return FP16 hidden cast (`C → D`) |
| `dist-E-fp16-zstd` (`E`) | 2 | `fp16` | `fp16` | `split_zstd` | Proves lossless FP16 compression (`D → E`) and end-to-end vs `L` |

---

## 5. Reproducing the Full Experiment

### Prepare datasets & benchmarks locally
```bash
cd accuracy_evaluation
MODEL=/path/to/Ornith-1.5-9B-Q4_K_M.gguf
L_EXP=native/build/llama_eval_exporter
PY=venv/bin/python

"$PY" scripts/prepare_datasets.py --datasets wikitext2-test --freeze-ppl \
  --exporter "$L_EXP" --model "$MODEL" --ctx-size 512 --stride 256 --max-windows 128 \
  --out cases/wikitext2_overnight.jsonl

for TASK in arc_easy arc_challenge hellaswag piqa winogrande; do
  "$PY" -m opengp_eval freeze-harness "$TASK" --tier quick \
    --out "cases/${TASK}_quick.jsonl" --exporter "$L_EXP" --model "$MODEL"
  "$PY" -m opengp_eval expand-loglikelihood "cases/${TASK}_quick.jsonl" \
    --out "cases/${TASK}_quick_choices.jsonl"
done
```

### Run on Colab CLI (`scripts/`)
1. **Single-node `L` & `S`:** Provision `eval-single` (`--gpu T4`), mount Drive (`colab drivemount`), run `scripts/colab_bootstrap.sh --role single`, and cache `bin/sm_75/`.
2. **Distributed `A`–`E`:** Launch `scripts/run_all_5_loopback.sh` under `setsid nohup` on `eval-worker` and monitor with `python3 scripts/colab_watch.py eval-worker 60` (also keeps the Colab Jupyter kernel alive).
3. **Offline analysis (no GPU):**
   ```bash
   "$PY" -m opengp_eval run ornith-overnight-v1 --backend llama-cpp --traces runs/single_node_t4/traces_L
   "$PY" -m opengp_eval run ornith-overnight-v1 --backend opengp-single --traces runs/single_node_t4/traces_S
   "$PY" -m opengp_eval merge-wire --wire-dirs <head_wire> <worker_wire> --out packets.jsonl
   "$PY" -m opengp_eval audit-wire packets.jsonl
   "$PY" -m opengp_eval replay-compression runs/ornith-overnight-v1/artifacts/llama-cpp/r0/parity \
     --tensors block_0,final_norm --out runs/ornith-overnight-v1/replay.json
   "$PY" -m opengp_eval report ornith-overnight-v1 \
     --plots --replay-json runs/ornith-overnight-v1/replay.json --partition-cuts 16
   ```

> **Heavy artifacts** (raw `.npz` traces, SQLite DBs, and 4 GB wire captures) are stored in Google Drive (`MyDrive/opengp_eval/`) and excluded from git. Lightweight outputs live in [results/ornith-overnight-v1/](results/ornith-overnight-v1/).
