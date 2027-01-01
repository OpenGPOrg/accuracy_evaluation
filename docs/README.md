# OpenGP Accuracy Evaluation (v2) — Documentation

Complete documentation of the research-grade evaluation framework, experimental setup, Ornith-1.5-9B verification results, plots, and reproducible automation scripts.

## Contents

| Document | Description |
|---|---|
| [METHODOLOGY.md](METHODOLOGY.md) | What we built (Phases 0–6), what each test measures, mathematical metrics, statistical tests, and how to interpret verdicts |
| [EXPERIMENT_SETUP.md](EXPERIMENT_SETUP.md) | Model provenance, repository/branch pins, hardware/software environments, evaluation matrix (`L`, `S`, `A`–`E`), and reproducible run commands |
| [RESULTS.md](RESULTS.md) | Complete verified results for **Ornith-1.5-9B-Q4_K_M** (Tesla T4 controlled matrix, lossless wire audit, offline compression replay, university RTX 4070 Ti S check, and live WAN `CPU → GPU` smoke run), embedded plots, and interpretation |
| [results/ornith-overnight-v1/](results/ornith-overnight-v1/) | Lightweight machine-readable outputs (`report.md`, `summary.json`, `replay.json`, `wire_audit_dist-E.json`, `llama_perplexity.log`) — heavy `.npz` traces and raw wire archives stay archived in Google Drive |
| [plots/](plots/) | Publication-ready PNG charts (`layer_divergence.png`, `context_scaling.png`, `compression_pareto.png`, `stage_accumulation.png`) |

## Operational Guides & Automation (`scripts/`)

- [`scripts/run_all_5_loopback.sh`](../scripts/run_all_5_loopback.sh) — All-in-one 1-VM Tesla T4 runner for variants `A → B → C → D → E` with Drive caching/backups and automatic resume
- [`scripts/colab_watch.py`](../scripts/colab_watch.py) — Live progress watcher and Colab Jupyter kernel keepalive via `colab exec`
- [`scripts/colab_bootstrap.sh`](../scripts/colab_bootstrap.sh) — Headless Colab CUDA + Go 1.26+ + unmodified `llama.cpp` bootstrap
- [`scripts/gcp_start_services.sh`](../scripts/gcp_start_services.sh) — Persistent-identity relay (`-key`) + Coordinator `nohup` auto-restart launcher
- [`scripts/overnight_supervisor.sh`](../scripts/overnight_supervisor.sh) — Bounded-retry distributed runner supervisor
- [`scripts/overnight_experiment.md`](../scripts/overnight_experiment.md) — Browser-free GCP + `google-colab-cli` runbook
- [`scripts/smoke_experiment.md`](../scripts/smoke_experiment.md) · [`scripts/colab_worker_guide.md`](../scripts/colab_worker_guide.md) — Pilot & manual Colab notebook guides
