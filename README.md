# OpenGP Accuracy Evaluation (v2)

Research-grade, reproducible evaluation framework for comparing **OpenGP** (single-node and distributed pipeline-parallel deployments with activation compression) against **unmodified `llama.cpp`**.

> **Verified results (Ornith-1.5-9B, Tesla T4, 4,431 scored items across `L`, `S`, `A`–`E`):**
> - OpenGP `dist-E-fp16-zstd` vs `llama.cpp`: **`+0.001%` ΔPPL** (WikiText-2, 128 windows), **`68.20% → 68.20%` (`+0.00 pp`)** across 500 pooled EleutherAI items, **`53.55%` total wire savings (`2.15×`)**, and **`0` byte mismatches across `3,466` packets**.
> - Partitioning (`S → A`) and lossless `split_zstd` (`A → B`, `D → E`): **`0` KL, `0.000%` ΔPPL, and `0/0` flips**.
> - Full report & charts: **[docs/RESULTS.md](docs/RESULTS.md)** · Methodology: **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)** · Setup: **[docs/EXPERIMENT_SETUP.md](docs/EXPERIMENT_SETUP.md)**.

---

## Documentation Index

- **[docs/README.md](docs/README.md)** — Documentation overview
- **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)** — Phases 0–6, metrics, statistical tests, and interpretation
- **[docs/EXPERIMENT_SETUP.md](docs/EXPERIMENT_SETUP.md)** — Model/branch pins, hardware, matrix definitions, and reproduction steps
- **[docs/RESULTS.md](docs/RESULTS.md)** — Full Ornith-1.5-9B results, embedded plots, wire audit, compression replay, and findings
- **[DIAGNOSTICS.md](DIAGNOSTICS.md)** — Low-level trace & wire JSONL formats

## Key Capabilities

- **Zero-modification `llama.cpp` baseline** (`others/llama_cpp` pinned at `76559a2ae`) via standalone `native/llama_eval_exporter` and `native/opengp_eval_exporter` (sharing `opengp-vocab-v2` hashing).
- **Teacher-forced numerical parity:** `embedding`, `block_i`, `final_norm`, `logits` with MAE, RMSE, relative L2, cosine, KL/JS, top-1/5/10, and first-divergence detection.
- **Perplexity:** Sliding-window WikiText-2 (`prepare-corpus`, `validate-ppl` cross-check against `llama-perplexity`).
- **Academic benchmarks (`lm-eval`):** `freeze-harness` (supports standard and inverted tasks like `winogrande`), `expand-loglikelihood`, and live `OpenGPEvalLM` adapter with `acc` / `acc_norm`, exact McNemar, Tango score CI, document-clustered bootstrap, and Holm–Bonferroni correction.
- **Lossless wire auditing:** `merge-wire` + `audit-wire` proving packet completeness and bit-exact round-trips across distributed edges.
- **Offline compression replay & plots:** `replay-compression` (11 codecs including `split_zstd`, INT8/INT4, and outlier-aware FP16+INT8) and `report --plots`.
- **Cloud-ready automation:** Headless `google-colab-cli` + GCP `nohup` scripts under [`scripts/`](scripts/).

---

## Quick Start

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -e ".[benchmarks,replay,plots]"
python -m unittest discover -s tests -v
```

### Build Native Exporters + OpenGP Diagnostics
```bash
./scripts/build_eval_stack.sh --cuda --no-libp2p   # or --cpu --with-libp2p
```

### Freeze Datasets & Benchmarks
```bash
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

### Run Offline Analysis, Wire Audit, Replay & Plots
```bash
"$PY" -m opengp_eval prepare ornith_overnight.yaml
"$PY" -m opengp_eval run ornith-overnight-v1 --backend llama-cpp     --traces runs/single_node_t4/traces_L
"$PY" -m opengp_eval run ornith-overnight-v1 --backend opengp-single --traces runs/single_node_t4/traces_S
"$PY" -m opengp_eval run ornith-overnight-v1 --backend dist-E-fp16-zstd --online-forced

"$PY" -m opengp_eval merge-wire --wire-dirs <head_wire> <worker_wire> --out packets.jsonl
"$PY" -m opengp_eval audit-wire packets.jsonl

"$PY" -m opengp_eval replay-compression runs/ornith-overnight-v1/artifacts/llama-cpp/r0/parity \
  --tensors block_0,final_norm --out runs/ornith-overnight-v1/replay.json
"$PY" -m opengp_eval report ornith-overnight-v1 \
  --plots --replay-json runs/ornith-overnight-v1/replay.json --partition-cuts 16
```

## Automation Scripts (`scripts/`)

| Script / Guide | Purpose |
|---|---|
| [scripts/run_all_5_loopback.sh](scripts/run_all_5_loopback.sh) | Sequential 1-VM T4 runner for `A → B → C → D → E` with Drive backups & resume |
| [scripts/colab_watch.py](scripts/colab_watch.py) | Live progress poller + Colab Jupyter kernel keepalive |
| [scripts/colab_bootstrap.sh](scripts/colab_bootstrap.sh) | Headless Colab VM bootstrap (CUDA + Go 1.26+ + `llama.cpp` + OpenGP) |
| [scripts/gcp_start_services.sh](scripts/gcp_start_services.sh) | GCP Coordinator + persistent-key Relay under `nohup` auto-restart |
| [scripts/overnight_supervisor.sh](scripts/overnight_supervisor.sh) | Retry/restart supervisor for `--online-forced` runs |
| [scripts/overnight_experiment.md](scripts/overnight_experiment.md) | Full headless overnight runbook |
| [scripts/smoke_experiment.md](scripts/smoke_experiment.md) · [scripts/colab_worker_guide.md](scripts/colab_worker_guide.md) | Pilot & notebook worker guides |

> Raw `.npz` traces, SQLite DBs, `.zip`/`.tar.gz` archives, and downloaded datasets are gitignored. Lightweight summary outputs and plots for the verified Ornith-1.5-9B campaign are committed under [docs/](docs/).
