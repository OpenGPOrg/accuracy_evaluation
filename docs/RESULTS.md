# Experiment Results — Ornith-1.5-9B-Q4_K_M

All 7 backends (`L`, `S`, `A`, `B`, `C`, `D`, `E`) achieved **100% coverage (`633/633 ok` each = `4,431` scored items)** with zero non-finite tensors and zero integrity failures.

Machine-readable outputs: [report.md](results/ornith-overnight-v1/report.md) · [summary.json](results/ornith-overnight-v1/summary.json) · [replay.json](results/ornith-overnight-v1/replay.json) · [wire_audit_dist-E.json](results/ornith-overnight-v1/wire_audit_dist-E.json) · [llama_perplexity.log](results/ornith-overnight-v1/llama_perplexity.log)

---

## 1. Unified Evaluation Matrix (Tesla T4, vs unmodified `llama.cpp`)

| Metric | `llama-cpp` | `opengp-single` | `dist-A-fp32-raw` | `dist-B-fp32-zstd` | `dist-C-fp16-fp32` | `dist-D-fp16-fp16` | `dist-E-fp16-zstd` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Embedding cosine | Reference | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` |
| Final hidden RMSE | Reference | `0.10774` | `0.10774` | `0.10774` | `0.10239` | `0.10239` | `0.10239` |
| Logit KL (nats) | Reference | `0.0017417` | `0.0017417` | `0.0017417` | `0.0017301` | `0.0017320` | `0.0017320` |
| Logit JS (nats) | Reference | `0.0004511` | `0.0004511` | `0.0004511` | `0.0004224` | `0.0004226` | `0.0004226` |
| Top-1 agreement | Reference | `96.00%` | `96.00%` | `96.00%` | `96.00%` | `96.00%` | `96.00%` |
| Top-5 overlap | Reference | `96.00%` | `96.00%` | `96.00%` | `94.40%` | `94.40%` | `94.40%` |
| Top-10 overlap | Reference | `97.20%` | `97.20%` | `97.20%` | `97.20%` | `97.20%` | `97.20%` |
| WikiText-2 PPL (128 win) | `8.750` | `8.750` | `8.750` | `8.750` | `8.750` | `8.750` | `8.750` |
| Relative PPL increase | Reference | `+0.008%` | `+0.008%` | `+0.008%` | `+0.001%` | `+0.001%` | `+0.001%` |
| Task accuracy (pooled, `n=500`) | `68.20%` | `67.80%` | `67.80%` | `67.80%` | `68.20%` | `68.20%` | `68.20%` |
| Accuracy delta (pp) | Reference | `-0.40 pp` | `-0.40 pp` | `-0.40 pp` | `+0.00 pp` | `+0.00 pp` | `+0.00 pp` |
| First divergence | Reference | `final_norm` | `final_norm` | `final_norm` | `final_norm` | `final_norm` | `final_norm` |

Independent `llama-perplexity` reference (32 chunks, `ctx=512`): **`7.6544 ± 0.2233`**.

![Layer-wise divergence across embedding, block_0, final_norm, and logits](plots/layer_divergence.png)

---

## 2. Isolated Factor Comparisons

| Isolation Pair | Research Question | `final_norm` RMSE | Logit KL | Top-1 | WikiText-2 ΔPPL (90% CI) | Pooled ΔAcc (90% CI, `n=500`) | Flips (+/-) |
|---|---|---:|---:|---:|---|---|---:|
| **`L → S`** | Engine correctness | `1.077e-1` | `1.742e-3` | `96.0%` | **`+0.008%`** `[-0.036%, +0.088%]` **PASS** | `-0.40 pp` `[-1.42, +0.50]` (`p=0.69`) | `+2 / -4` |
| **`S → A`** | 2-stage partitioning | **`0.000e+0`** | **`0`** | **`100.0%`** | **`+0.000%`** `[0.000%, 0.000%]` **PASS** | **`+0.00 pp`** `[-0.54, +0.54]` (`p=1`) | **`+0 / -0`** |
| **`A → B`** | Lossless `fp32` `split_zstd` | **`0.000e+0`** | **`0`** | **`100.0%`** | **`+0.000%`** `[0.000%, 0.000%]` **PASS** | **`+0.00 pp`** `[-0.54, +0.54]` (`p=1`) | **`+0 / -0`** |
| **`A → C`** | Forward `fp32 → fp16` cast | `4.707e-2` | `6.942e-4` | **`100.0%`** | **`-0.008%`** `[-0.027%, +0.007%]` **PASS** | `+0.40 pp` `[-0.35, +1.32]` (`p=0.63`) | `+3 / -1` |
| **`C → D`** | Return `fp32 → fp16` cast | `4.166e-4` | `2.219e-6` | **`100.0%`** | **`+0.000%`** `[-0.002%, +0.003%]` **PASS** | **`+0.00 pp`** `[-0.54, +0.54]` (`p=1`) | **`+0 / -0`** |
| **`D → E`** | Lossless `fp16` `split_zstd` | **`0.000e+0`** | **`0`** | **`100.0%`** | **`+0.000%`** `[0.000%, 0.000%]` **PASS** | **`+0.00 pp`** `[-0.54, +0.54]` (`p=1`) | **`+0 / -0`** |
| **`L → E`** | Full stack vs `llama.cpp` | `1.024e-1` | `1.732e-3` | `96.0%` | **`+0.001%`** `[-0.040%, +0.067%]` **PASS** | **`+0.00 pp`** `[-0.97, +0.97]` (`p=1`) | `+3 / -3` |

![Numerical error vs sequence length](plots/context_scaling.png)

### Per-Task Academic Benchmark Accuracy (`acc_norm`, 100 items each)

| Benchmark | `L` (`llama.cpp`) | `S` (OpenGP) | `A` (`fp32 raw`) | `B` (`fp32 zstd`) | `C` (`fp16/fp32`) | `D` (`fp16/fp16`) | `E` (`fp16 zstd`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arc_easy` | `66.0%` | `67.0%` | `67.0%` | `67.0%` | `67.0%` | `67.0%` | `67.0%` |
| `arc_challenge` | `48.0%` | `47.0%` | `47.0%` | `47.0%` | `48.0%` | `48.0%` | `48.0%` |
| `hellaswag` | `74.0%` | `75.0%` | `75.0%` | `75.0%` | `75.0%` | `75.0%` | `75.0%` |
| `piqa` | `77.0%` | `75.0%` | `75.0%` | `75.0%` | `75.0%` | `75.0%` | `75.0%` |
| `winogrande` | `76.0%` | `75.0%` | `75.0%` | `75.0%` | `76.0%` | `76.0%` | `76.0%` |
| **Pooled (`n=500`)** | **`68.2%`** | **`67.8%`** | **`67.8%`** | **`67.8%`** | **`68.2%`** | **`68.2%`** | **`68.2%`** |

![Error vs distributed stage count](plots/stage_accumulation.png)

---

## 3. Lossless Wire Audit (`dist-E-fp16-zstd`)

Audited from captured sender/receiver binary dumps across all 633 cases (`1,733` forward + `1,733` return packets):

| Path | Edge | Packets | Original Bytes | Payload Bytes | Savings | Ratio | Mismatches |
|---|---|---:|---:|---:|---:|---:|---:|
| Forward (`split_zstd`) | `L16-T1` | `1,733` | `1,114,226,688` | `955,834,154` | **`14.22%`** | `1.166×` | **`0`** |
| Return (raw FP16) | `L32-T6` | `1,733` | `1,114,226,688` | `1,114,226,688` | `0.00%` | `1.000×` | **`0`** |
| **Total vs FP16 raw** | Both | **`3,466`** | `2,228,453,376` | `2,070,060,842` | **`7.11%`** | `1.077×` | **`0`** |
| **Total vs FP32 raw** | Both | **`3,466`** | `4,456,906,752` | `2,070,060,842` | **`53.55%`** | **`2.153×`** | **`0`** |

Unmatched sends: **`0`** · Unmatched recvs: **`0`** · Byte mismatches: **`0`**.

---

## 4. Offline Activation Compression Replay (`block_0`, `final_norm`)

Evaluated across all 5 `parity` cases (`110` codec×tensor records, `zstandard 0.26.0`):

| Codec | Savings | Ratio | Mean RMSE | Mean Cosine | Outlier p99 MAE |
|---|---:|---:|---:|---:|---:|
| `split_zstd_fp32` | `8.62%` | `1.09×` | `0.000e+0` | `1.000000` | `0.000e+0` |
| `fp16` | `50.00%` | `2.00×` | `2.210e-4` | `1.000000` | `8.159e-4` |
| `split_zstd_fp16` | `53.36%` | `2.14×` | `2.210e-4` | `1.000000` | `8.159e-4` |
| `int8_per_token` | `74.98%` | `4.00×` | `3.861e-2` | `0.995767` | `3.567e-2` |
| `int8_per_group_g64` | `74.22%` | `3.88×` | `1.069e-2` | `0.999915` | `4.601e-3` |
| `int8_per_group_g128` | `74.61%` | `3.94×` | `1.368e-2` | `0.999834` | `6.912e-3` |
| **`outlier_aware_int8_p1`** | **`74.53%`** | **`3.93×`** | **`9.267e-3`** | **`0.999975`** | **`4.589e-3`** |
| **`outlier_aware_int8_p5`** | **`72.72%`** | **`3.67×`** | **`5.625e-3`** | **`0.999989`** | **`8.159e-4`** |
| `int4_per_group_g32` | `85.94%` | `7.11×` | `1.378e-1` | `0.995039` | `4.504e-2` |
| `int4_per_group_g64` | `86.72%` | `7.53×` | `1.738e-1` | `0.992216` | `6.751e-2` |
| `int4_per_group_g128` | `87.11%` | `7.76×` | `2.182e-1` | `0.987871` | `1.118e-1` |

![Activation compression Pareto frontier](plots/compression_pareto.png)

---

## 5. Additional Cross-Hardware & Live WAN Verification Runs

### University GPU Server Single-Node Pilot (`RTX 4070 Ti SUPER`)
- Tokenization parity (`20` chat prompts): **`19/20` exact matches** (only multi-turn `turns` differs due to `<think>\n\n</think>\n\n` history formatting).
- Forced-token parity (`5/5`): `embedding` bit-exact (`cos=1.000000`, `max_abs=0.0`), `block_0` `cos=1.000000`, `final_norm` `cos=0.9975–0.9992`, `logits` `cos=0.9994–0.9999`, `top1=1.00` on 4/5 cases (`sum.npz` `pos=6` razor-thin tie: `11.748` vs `11.657`).
- WikiText-2 pilot (`32` windows, `8,845` tok): `L = 9.822211`, `S = 9.805875` (**`Δ = -0.1663%`**).

### Live WAN Heterogeneous `CPU → GPU` (`ornith-pilot-v1`)
- Topology: Laptop 2-thread CPU Head (`layers [0..2)`) ↔ Colab Tesla T4 Worker (`layers [2..32)`) over GCP Circuit Relay v2 (`libp2p` + `split_zstd`, `force_relay: true`).
- Parity (`5/5` vs `S` on RTX 4070 Ti SUPER): **`top1 = 1.00` on all 5 cases** (`KL = 4.33e-4` to `5.09e-3`).
- WikiText-2 pilot (`32` windows, `8,845` tok): `B = 9.803104` (**`Δ = -0.0283%` vs `S`**, **`-0.1945%` vs `L`**).

---

## 6. What These Results Mean

1. **OpenGP matches unmodified `llama.cpp` faithfully on a hybrid SSM model (`qwen35`):** Embedding lookup is bit-exact (`cos=1.000000`). Minor floating-point drift accumulates across 32 DeltaNet/attention blocks (`final_norm RMSE = 0.108`), yet WikiText-2 perplexity differs by only **`+0.008%`**, and pooled 500-item EleutherAI accuracy differs by only `-0.40 pp` (`p = 0.69`, statistically indistinguishable from zero).
2. **Pipeline partitioning is exact:** `S → A` produces **`0.0` hidden RMSE, `0` KL, `100.0%` top-1/5/10 agreement, `+0.000%` ΔPPL, and `0/0` flips across all 500 benchmark items**.
3. **Lossless `split_zstd` is bit-exact in production:** Both `A → B` and `D → E` produce zero numerical or task change, and `audit-wire` independently confirmed **`0` byte mismatches across `3,466` captured packets** (saving `14.22%` on the forward FP16 edge).
4. **FP16 wire + return casting (`dist-E-fp16-zstd`) is the recommended default:** Compared to `FP32 raw`, it cuts **total bidirectional traffic by `53.55%` (`2.153×`)** with `+0.001%` ΔPPL and **`68.20% → 68.20%` (`+0.00 pp`, 90% CI `[-0.97, +0.97] pp`)** vs unmodified `llama.cpp`.
5. **Next major bandwidth win is outlier-aware INT8:** Keeping just **1% outlier channels in FP16** (`outlier_aware_int8_p1`) achieves **`74.53%` savings (`3.93×`)** while cutting plain per-token INT8 RMSE by **4.2×** (`3.86e-2 → 9.27e-3`, `cos = 0.999975`). Keeping **5% outliers** cuts outlier p99 error by **43.7×** (`3.57e-2 → 8.16e-4`).
