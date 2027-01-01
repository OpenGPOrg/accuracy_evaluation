# Evaluation Methodology

The OpenGP Accuracy Evaluation Framework (v2) replaces the original 20-prompt chat smoke test with a reproducible, paired, multi-level evaluation pipeline designed to isolate **three independent research questions**:

1. **Engine Correctness (`L → S`):** How closely does OpenGP single-node match unmodified `llama.cpp` on identical weights, prompts, token IDs, and GPU hardware?
2. **Distributed Execution Parity (`S → A`, `A → C`, `C → D`):** Does splitting layers across stages and casting forward/return boundary activations to FP16 degrade numerical outputs, perplexity, or downstream accuracy?
3. **Activation Compression Trade-offs (`A → B`, `D → E`, offline replay):** Does OpenGP's lossless `split_zstd` byte-plane codec change outputs by even a single bit? And how do candidate lossy codecs (INT8, INT4, outlier-aware FP16+INT8) trade bandwidth savings against reconstruction error?

---

## Architecture & What We Built (Phases 0–6)

| Phase | Component | Purpose |
|---|---|---|
| **0** | Isolated branches (`ext/accuracy_evaluation_support`, `feat/v2-evaluation-framework`), `OPENGP_ENABLE_DIAGNOSTICS` gate | Zero-overhead opt-in instrumentation; keeps `others/llama_cpp` strictly unmodified at `76559a2ae` |
| **1** | Runtime manifests (`/eval/manifest`), cold-cache reset (`/eval/reset`, `--no-prefix-cache`), SQLite replicates, external NPZ store | Prevents stale configs, cache leakage across prompts, and SQLite blob bloat; verifies `gguf_sha256` & `vocab_sha256` automatically |
| **2** | Native C++ exporters (`llama_eval_exporter`, `opengp_eval_exporter`) sharing `eval_io` (`opengp-vocab-v2`) | Identical-schema teacher-forced `.npz` capture (`embedding`, `block_i`, `final_norm`, `logits`, `target_logprobs`) without GGML symbol collisions |
| **3** | Distributed instrumentation (`WireAuditTap`, `ACT_EVAL_FINAL_BATCH`, `/eval/forced_tokens`) + relay/recovery fixes | Fast teacher-forced batch scoring across pipeline stages, pre/post-compression wire dumps, persistent relay Ed25519 `-key`, mid-frame activity refresh, and `RECONNECT_PEER` fault recovery |
| **4** | Numerical metrics, WikiText-2 sliding-window perplexity, wire audit, confirmatory statistics | Computes MAE, RMSE, relative L2, cosine, KL/JS, top-1/5/10, first divergence, exact McNemar, Tango score CI, document-clustered bootstrap, Holm–Bonferroni, and 4-state verdicts |
| **5** | EleutherAI `lm-evaluation-harness` integration (`mode: loglikelihood`, `freeze-harness`, `expand-loglikelihood`, `OpenGPEvalLM`) | Freezes official benchmark prompts & continuations (including inverted tasks like WinoGrande) tokenized via `llama.cpp` |
| **6** | Offline compression replay (`replay.py`) and automated plotting (`plots.py`) | Evaluates 11 activation codecs (`fp16`, `split_zstd`, INT8/INT4 group/token, outlier-aware FP16+INT8) and emits thesis-ready PNG charts |

---

## What Each Test Measures (and Why It Matters)

### 1. Vocabulary & Tokenization Parity
- **`vocab_sha256` (`opengp-vocab-v2`):** SHA-256 over the ordered token piece table (`n_vocab` + length-prefixed UTF-8 pieces). Deliberately excludes engine-defaulted `bos_id`/`eos_id` because `llama.cpp` defaults missing `tokenizer.ggml.bos_token_id` to `11` on BPE models like `Ornith-1.5-9B`, while OpenGP returns `-1`.
- **Tokenization parity (`compare-tokenization`):** Compares rendered chat prompts and exact token ID arrays across both engines. Catches template mismatches before they masquerade as math bugs.

### 2. Forced-Token Layer Parity (`suite: parity`)
- Feeds **identical frozen token IDs** into both engines with KV/recurrent caches reset to cold state.
- Captures intermediate tensors at key points (`embedding`, `block_0`, `final_norm`, `logits`) for 5 selected positions across 5 diverse prompts (`sum`, `capital`, `unicode`, `code`, `json`).
- **Metrics:**
  - **Cosine similarity (`cos`):** Directional alignment (`1.000000` = identical direction).
  - **RMSE / MAE / MaxAbs / Relative L2:** Magnitude of numerical drift.
  - **KL divergence $\mathrm{KL}(P_{\text{ref}} \| P_{\text{cand}})$ & JS divergence (nats):** Distribution shift after softmax (`0` = identical probability distribution).
  - **Top-1 / Top-5 / Top-10 agreement:** Fraction of scored positions with matching greedy token or top-$k$ set overlap.
  - **First divergence locator:** Walks tensors canonically (`embedding → block_0..N → final_norm → logits`) to pinpoint where drift first exceeds tolerance (`rel_l2 > 1e-2`, `cos < 0.999`, or `kl > 1e-2`).

### 3. WikiText-2 Perplexity (`suite: ppl`)
- Deterministic sliding-window evaluation (`ctx=512`, `stride=256`, every target token scored **exactly once**).
- Stores only FP64 `target_logprobs` (tiny files, zero full-vocab logit dumps).
- Computes $\mathrm{PPL} = \exp\left(-\frac{1}{N}\sum \log p(x_{t+1} \mid x_{\le t})\right)$ and relative change $\Delta\mathrm{PPL} = \frac{\mathrm{PPL}_{\text{cand}} - \mathrm{PPL}_{\text{ref}}}{\mathrm{PPL}_{\text{ref}}}$.
- Cross-checked independently against unmodified `llama-perplexity`.
- **Meaning:** Lower is better. For distributed equivalence, $|\Delta\mathrm{PPL}| \le 0.5\%$ (with one-sided 95% upper CI bound $< +0.5\%$) indicates negligible language-modeling degradation.

### 4. Academic Benchmarks (`lm-evaluation-harness`, `mode: loglikelihood`)
- Evaluates 5 standard benchmarks (`arc_easy`, `arc_challenge`, `hellaswag`, `piqa`, `winogrande`; `quick` tier = 100 items each, **500 pooled items / 1,600 choice rows**).
- Uses official `lm-eval` prompts and scoring semantics:
  - **Standard tasks (`arc_easy`, `arc_challenge`, `hellaswag`, `piqa`):** shared context prefix, varying candidate continuations.
  - **Inverted task (`winogrande`):** varying candidate prefixes filling `_`, shared continuation suffix.
- Reports both **`acc`** (argmax sum log-probability) and **`acc_norm`** (byte/character length-normalized log-probability — default primary metric).
- **Why pooled $n=500$ matters:** Individual 100-item tasks have wide confidence intervals (±2.6–5.9 pp). Pooling across all 5 tasks tightens the 90% CI to **±0.54–0.97 pp**, making non-inferiority verdicts meaningful.

### 5. Statistical Tests & Verdicts
- **Exact McNemar test:** Paired test on discordant flips (`gains`: only candidate right; `losses`: only reference right). Evaluates whether differences are consistent with chance.
- **Tango / Newcombe paired-proportion score CI:** Valid even when `gains == losses == 0` (avoids the degenerate `[0, 0]` bootstrap CI problem).
- **Paired bootstrap CI (5,000 replicates, fixed seed 42):** Document-clustered for perplexity; produces two-sided 90% CI (= one-sided 95% bounds).
- **Holm–Bonferroni correction:** Controls family-wise error across multiple comparisons in each suite.
- **4-state verdict:**
  - `PASS`: Integrity verified and CI clears the predeclared margin (`+0.5%` PPL or `-1.0 pp` accuracy).
  - `FAIL`: Integrity verified and CI lies wholly beyond the margin.
  - `INCONCLUSIVE`: Integrity verified, but CI crosses the margin or sample size is below `min_samples`.
  - `INVALID`: Integrity failure (missing items, non-finite tensors, hash mismatch, or byte mismatch in lossless audit).

### 6. Lossless Wire Audit (`merge-wire` + `audit-wire`)
- Captures exact pre-compression payloads on the sender and post-decompression payloads on the receiver for every packet crossing the pipeline cut.
- Verifies **100% packet pairing** (`0` unmatched sends, `0` unmatched recvs), **exact byte equality** (`0` mismatches), and reports actual wire savings and compression ratio per edge.

### 7. Offline Activation Compression Replay (`replay-compression`)
- Replays 11 codecs directly on captured FP32 layer/boundary tensors:
  - `split_zstd_fp32` (lossless byte-plane transpose + Zstd level 3)
  - `fp16`, `split_zstd_fp16`
  - `int8_per_token`, `int8_per_group_g{64,128}`
  - `int4_per_group_g{32,64,128}`
  - `outlier_aware_int8_p{1,5}` (keeps top-$p$% outlier channels by column max-abs in FP16, INT8-quantizes the remaining bulk)
- Reports compression ratio, savings %, MAE, RMSE, cosine similarity, **outlier p99 MAE**, and encode/decode timing.

---

## Known Limitations & Design Notes

- **Observer effect verified zero:** OpenGP captures layer outputs via `ggml_dup` + `ggml_set_output` on the **production fused graph** (earlier local verification confirmed `max_abs = 0.0` vs untraced logits).
- **Multi-turn `<think>` template difference:** On `Ornith-1.5-9B`, tokenization matches **19/20** chat prompts identically; only multi-turn assistant history (`turns`) differs (`llama.cpp` inserts `<think>\n\n</think>\n\n`). Does not affect `ppl`, `parity`, or `loglikelihood` suites.
- **Sample size on individual tasks:** Individual 100-item `quick` suites are powered to detect large bugs, not ±1 pp non-inferiority; use pooled `n=500` or freeze `pilot` (`500`/task) for per-task confirmatory claims.
- **Downstream lossy replay:** `replay.py` supports `--downstream-cmd` hooks, while full `--start-layer` hidden-state injection in `opengp_eval_exporter` remains a future extension.
