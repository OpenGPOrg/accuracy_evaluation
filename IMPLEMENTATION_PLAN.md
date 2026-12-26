# OpenGP accuracy evaluation — implementation and execution plan

> **Implementation update.** Use the [operator guide](README.md) and [working YAML](experiment.example.yaml) for the current CLI, schema and limitations. The interface sketches and future acceptance criteria below are design notes.

Use one NVIDIA server sequentially. Freeze the test cases once, collect llama.cpp results, stop llama.cpp, then run each OpenGP configuration against the same cases. Compare saved results offline. A backend can pause after any completed case and resume even if another backend ran in between.

This is a design for a Python package under `accuracy_evaluation/`. The commands and configuration below specify the proposed interface. They do not require a second GPU. A distributed test does require an actual stage boundary, which can be exercised with separate processes on the same host if resources permit. Label that topology explicitly and repeat on real peers before drawing WAN conclusions.

## 1. Separate the sources of quality change

| Run | Configuration | Primary comparison | Question |
|---|---|---|---|
| L | llama.cpp single node | Second L run on pilot cases | How repeatable is the reference? |
| S | OpenGP single node | S vs L | Do preprocessing, model execution or generation differ? |
| A | Distributed raw FP32 intermediate and FP32 return | A vs S | What changes when partitioning and transport are introduced? |
| E | Distributed raw FP16 intermediate and FP32 return | E vs A | What does intermediate rounding change? |
| C | Distributed raw FP16 intermediate and FP16 return | C vs E | What does return-path rounding change? |
| D | Proposed lossless compression of FP16 intermediate, FP16 return | D vs C | Are the original wire bytes restored exactly? |
| F | Proposed Q8 intermediate from FP32, FP32 return | F vs A and E | How much quality and traffic change with quantization? |

Also report every candidate against L for the total user-visible difference. Hold the stage map, compute devices, KV dtype, routing and sampling location fixed across distributed variants. Record any unavoidable hardware differences as confounders. A vs S alone cannot prove a network bug.

OpenGP [defaults both wire settings to FP16](../opengp_dis_libp2p/include/distributed/config.h). Set `--wire-dtype fp32 --final-dtype fp32` explicitly for A. Verify the negotiated session settings on workers and count actual packets across each cut. Pin sampling on the head for this matrix. With the LM head on the tail, the return can be just a token ID. Run that as a separate series and collect logits at the tail. D and F depend on future codec support. Follow the [existing transport matrix](../activation_quantization/04-evaluation.md) for additional variants.

## 2. Configuration contract

Keep the configuration in `configs/experiment.yaml`. The URLs below are examples of complete POST endpoints. Replace ports, model aliases and the hash with verified deployment values. The runner should validate only the selected service online so the other servers can stay down.

```yaml
schema_version: 1
experiment: quality-v1
reference: llama-cpp
output_dir: runs
model:
  gguf_sha256: "${GGUF_SHA256}"
  context_tokens: 4096
  kv_dtype: f16
generation:
  temperature: 0
  repeat_penalty: 1.0
  seed: 42
  max_tokens: 128
  stream: false
  enable_thinking: false
execution:
  concurrency: 1
  timeout_seconds: 180
  max_retries: 2
  cache_policy: cold
suites:
  - {name: smoke, source: fixtures/smoke.jsonl, mode: chat}
  - {name: parity, source: fixtures/parity.jsonl, mode: trace}
  - {name: corpus, source: fixtures/corpus.jsonl, mode: score}
backends:
  - name: llama-cpp
    adapter: llama_cpp
    url: http://10.8.100.23:8080/v1/chat/completions
    model_id: reference
  - name: opengp-single-node
    adapter: opengp
    url: http://10.8.100.23:8081/v1/chat/completions
    model_id: opengp
  - name: opengp-distributed
    adapter: opengp
    url: http://localhost:8082/v1/chat/completions
    model_id: opengp
    topology: {stages: 2, sampling: head}
    transport: {intermediate: fp32, return: fp32, codec: raw}
```

Add E, C, D and F as unique backend names, even when reusing a URL. Transport and topology fields describe expected server settings. The runner must verify them against launch manifests and runtime evidence. Sending these fields in a chat request cannot reconfigure the cluster. Allow a separate diagnostic artifact directory or executable per backend for trace and score modes.

Use PyYAML safe loading with duplicate-key detection and strict Pydantic models. Reject missing variables, invalid hashes, unknown keys, duplicate backend names, an absent reference and incompatible modes. Resolve input paths relative to the YAML. Keep credentials in environment variables and redact them from artifacts.

## 3. Build in independently testable stages

| Stage | Python modules under `src/opengp_eval/` | Deliverable and exit test |
|---|---|---|
| 1. Freeze inputs | `config.py`, `cases.py`, `cli.py` | Create a versioned manifest and immutable cases. Preparing twice with identical inputs yields identical case IDs and hashes. |
| 2. Collect chat outputs | `adapters/chat.py`, `runner.py`, `store.py` | Run one backend and suite at a time with HTTPX and SQLite. Interrupt a fake server run, switch backends, resume and verify exactly one accepted result per case. |
| 3. Compare offline | `metrics/task.py`, `report.py` | Produce Markdown, JSON and per-case CSV without a running server. Test shuffled rows, missing cases, parser failures and deliberate answer changes. |
| 4. Check numerical correctness | `adapters/trace.py`, `metrics/numerical.py` plus native exporters | Compare fixed-token traces with NumPy/SciPy. Test identical arrays, known perturbations, shifted positions, nonfinite values and incorrect vocabulary order. |
| 5. Evaluate quality and cost | `suites/`, `metrics/statistics.py`, `telemetry.py` | Add pinned benchmark tasks, paired intervals and separate timing runs. Test a known regression and a sample too small to decide. |

Package with `pyproject.toml`, lock dependencies and run pytest against local fixtures without a GPU. Deliver stages 1–3 first so collection and recovery can be tested while native diagnostics are developed. Keep runs and model files outside source control.

### Freeze and resume safely

- Materialize ordered JSONL records with suite, dataset revision, split, source ID, messages or token IDs, reference answer, scoring rule and version. Freeze few-shot examples, ordering, length limits and random seeds. Store a hash of the resolved evaluation inputs and a separate fingerprint per backend including build, model, launch flags and topology.
- Use a single collector lock per GPU host. Key results by experiment, suite, case ID, backend fingerprint and replicate. Keep attempts separately with timestamps, request, raw response, usage, finish reason, duration and error. Atomically publish checksummed tensor files before committing their paths and the successful result in SQLite.
- On Ctrl+C stop scheduling, finish or mark the current attempt interrupted, commit and release the lock. Resume skips verified successes. Recover stale in-flight attempts after a crash. Retry transient failures with bounded backoff and a verified state reset. Never silently retry a changed configuration or merge different model hashes.
- Treat each independent prompt as a cold case. Both OpenGP handlers reuse prefixes. Add a verified reset for KV and recurrent state on all stages or restart between independent cases. For warm tests, checkpoint the entire ordered conversation as one case and replay it from the start after interruption. Mark uncontrolled cache runs exploratory.
- Preserve the baseline for later codecs. Adding a backend leaves frozen cases unchanged. Changes to shared prompts, weights, scoring protocol or inference settings create a new experiment. Record build changes as new variants and rerun matched controls.

## 4. Measure what each interface supports

### Chat and task accuracy

The [single-node server](../opengp_dis_libp2p/src/server/main_server.cpp) and [distributed executor](../opengp_dis_libp2p/src/distributed/executor.cpp) expose health, model listing and chat completions. Probe readiness and model identity, then send a known request. Verify the actual GGUF digest on each host separately. Map generation options per adapter and record effective settings, including template, BOS/EOS, thinking, stop rules and greedy decoding. Flag unsupported controls.

Start with short and long prompts, Unicode, code, JSON, reasoning, math, repeated prefixes and context boundaries. Compare raw text, stop reason, length and scored answers. Track exact match, invalid answers, reference-correct/candidate-wrong cases and the reverse. A different sentence can still be correct. Generated text alone cannot establish token or logit parity.

Add GSM8K with a frozen numeric answer extractor. Use one pinned evaluation harness initially, such as lm-evaluation-harness, for ARC, HellaSwag and MMLU. Implement continuation log-likelihood before claiming standard likelihood-based scores. Keep generated-choice experiments separately labeled. Use LightEval later if it adds coverage. Persist per-item scores so all comparisons remain paired.

### Native diagnostics and perplexity

Implement opt-in exporters for llama.cpp and both OpenGP paths. Use local binary arrays plus JSON metadata to avoid sending full tensors through ordinary chat responses. Capture the engine's rendered prompt and input IDs first. Report the first mismatched token and run a separate identical-ID replay to isolate computation.

1. Capture input embeddings, selected post-block residuals, every partition boundary and final vocabulary logits after model transformations and before sampling penalties. Include case, absolute position, layer, stage, dtype, shape, vocabulary fingerprint and generated token IDs. Ensure the [greedy LM head](../opengp_dis_libp2p/src/responder/lm_head.cpp) exports full logits in diagnostic mode. Check that instrumentation preserves normal greedy outputs.
2. Feed identical reference prefixes at each step, including after the first prediction disagreement. Compare MAE, RMSE, maximum absolute error, cosine similarity, top-1 agreement, top-two reference margin and KL(reference ‖ candidate) using stable log-softmax. Reject misaligned or nonfinite traces. Save full logits only for selected positions and summarize by layer and position. Run free generation separately.
3. For perplexity, freeze corpus tokenization, document resets, context windows, stride and target masks. Score each eligible next token once from its preceding prefix. Store summed negative log-likelihood and token count per document. Compute corpus PPL as exp(total NLL / total scored tokens). Compare paired NLL differences and PPL ratios. Top-k probabilities and generated answers are insufficient.
4. For reversible codecs compare original bytes after the wire cast with reconstructed bytes before expansion at every edge and step. Any mismatch fails. For lossy codecs compare reconstructed values to their source and measure downstream quality. Record payload and framing bytes, codec time, fallback count and effective compression ratio. Confirm the codec actually ran.

### Performance

Disable tracing for timing. Use identical warm-ups and matched prompt and decode lengths. Report median and p95 latency, prefill and decode tokens/s, peak GPU memory and bytes per request. Measure time to first token with streaming or server instrumentation. A non-streaming HTTP duration gives only end-to-end latency. Alternate backend order across repeated sessions to check time-dependent effects.

## 5. Single-GPU execution runbook

Run from `accuracy_evaluation/` once the CLI exists. Each invocation selects only one backend. The operator controls server startup and shutdown.

```bash
python -m opengp_eval prepare --config configs/experiment.yaml
python -m opengp_eval run --experiment quality-v1 --backend llama-cpp --suite smoke
# Ctrl+C pauses collection. Check committed progress before stopping the server.
python -m opengp_eval status --experiment quality-v1

# Stop llama.cpp, verify GPU memory is released, start OpenGP single-node.
python -m opengp_eval run --experiment quality-v1 --backend opengp-single-node --suite smoke

# Stop single-node, start the coordinator and workers with the A settings.
python -m opengp_eval run --experiment quality-v1 --backend opengp-distributed --suite smoke

# If the reference was paused, stop OpenGP and restart the same llama.cpp build.
python -m opengp_eval run --experiment quality-v1 --backend llama-cpp --suite smoke --resume
python -m opengp_eval report --experiment quality-v1 --suite smoke
```

For the full campaign, complete all available suites per backend before switching to reduce reloads. Repeat the pilot on L, S and raw distributed controls before testing codecs. Resolve tokenization and trace discrepancies first. Run A, E and C, then D and F when available. Repeat a reference subset at the end to detect drift. A partial report may show paired progress but cannot issue a passing verdict.

## 6. Decide whether a change is acceptable

Before the held-out run, use a separate pilot to estimate variability and choose sample sizes, numerical tolerances, primary tasks and acceptable losses. Record these in the frozen manifest. The project has not yet specified a quality budget.

- **Integrity** requires matching inputs, complete planned coverage, valid traces and confirmed runtime settings. List missing, timed-out and invalid cases by backend. Keep malformed model answers in the task denominator. Infrastructure failures require recovery or an incomplete verdict.
- **Exact transport** requires zero reconstructed-byte mismatches. Investigate any token divergence under deterministic matched conditions. Use repeated raw runs to characterize numerical noise independently.
- **Task quality** uses candidate accuracy minus reference accuracy in percentage points. Bootstrap paired items, clustering by source document where needed. Pass only when the one-sided 95% lower bound clears the predeclared negative margin. For NLL use the upper bound against the allowed increase. Report inconclusive results when uncertainty spans the limit. Predeclare how multiple primary comparisons will be handled.
- **Reporting** writes `runs/quality-v1/report.md`, `summary.json`, `cases.csv` and plots of error by layer, disagreement by context length and quality versus traffic. Show each control comparison and total change vs llama.cpp, sample counts, confidence bounds, first divergence and links to reproducible artifacts. Limit conclusions to the tested models, tasks and topologies.

The [draft guide](OpenGP_Evaluation_Tools_and_Implementation_Guide.pdf) supplies the numerical, benchmark and performance goals. The first milestone is a reproducible, resumable three-backend smoke report. A model-quality conclusion requires the later numerical and held-out task evaluations.

## 3. Pause, switch and resume on one GPU

Use one controller and one local SQLite database per experiment. Hold a host-wide lock keyed by GPU server and device for the active collection session, including workers. Run one request at a time. The first release assumes manual server startup and shutdown. YAML deployment fields describe expected server settings and are never sent as chat parameters.

- Under `runs/<experiment>/` keep `manifest.json`, `cases.jsonl`, `state.sqlite`, `artifacts/<backend>/<suite>/<case>/` and `reports/`. Keep large files outside Git.
- Key results by experiment fingerprint, backend fingerprint, suite, case, subrequest and repeat. Track attempts separately. Transition pending → running → succeeded or failed. Write artifacts to temporary files, flush and rename, then commit checksums and success in one database transaction. Reconcile orphan files and interrupted rows on startup.
- On Ctrl+C or `--limit`, stop scheduling, finish or mark the current request interrupted, checkpoint and release the lock. Never assume a timed-out server stopped computing. Confirm idle or reset the session before retrying or changing backends. Replay an entire stateful conversation from its start if interrupted.
- Resume skips verified successes. Retry transient errors up to the configured limit after reset. Preserve all attempts, distinguish invalid input from transport failure, and require explicit retry for exhausted cases. Reject changed inputs or runtime settings under an existing run ID. For a new codec experiment, import a previous baseline only after matching input and reference fingerprints and verifying artifact checksums.
- Join by stable case and subrequest IDs, never by file order. Report expected, completed, failed, missing and paired counts for each comparison. Incomplete runs may produce a provisional report. Block sign-off when required pairs or diagnostics are missing.

### Proposed operator commands

Run from `accuracy_evaluation/` after implementing the package. Copy the sample to `pilot.yaml`, replace addresses and aliases, create the smoke cases and select `server_default` for an HTTP-only pilot if reset is unavailable. Prepare only the selected suite. Keep the same frozen run ID across switches.

```bash
python -m opengp_eval prepare pilot.yaml --suite smoke
python -m opengp_eval run qwen25-pilot --backend llama-cpp --limit 10
python -m opengp_eval status qwen25-pilot
# Stop llama.cpp, verify GPU memory is released, then start OpenGP single-node.
python -m opengp_eval run qwen25-pilot --backend opengp-single-node --limit 10
python -m opengp_eval report qwen25-pilot --partial
# Stop OpenGP and restore the original llama.cpp deployment.
python -m opengp_eval resume qwen25-pilot --backend llama-cpp
# Switch back to single-node OpenGP.
python -m opengp_eval resume qwen25-pilot --backend opengp-single-node
# Stop single-node. Start coordinator and workers for A, then restart for E and C.
python -m opengp_eval run qwen25-pilot --backend opengp-distributed
# Switch to FP16 intermediate and FP32 return.
python -m opengp_eval run qwen25-pilot --backend opengp-wire16
# Switch to FP16 intermediate and FP16 return.
python -m opengp_eval run qwen25-pilot --backend opengp-default16
python -m opengp_eval report qwen25-pilot
```

For routine full evaluations, finish all selected suites for L before unloading it, then repeat for S, A, E and C. Use a new experiment ID for expanded suites. Only the pause drill needs extra switches. Estimate GPU hours from measured seconds per case by backend and length bucket multiplied by remaining cases, plus warm-up, switching and repeat time. Estimate trace storage from positions × vocabulary size × 4 bytes per backend plus layer captures.

## 4. Execution sequence and evidence

1. **Smoke and recovery.** Start with 20 hand-checked prompts covering exact arithmetic, Unicode, code, JSON, whitespace, multi-turn history, stop conditions and long inputs. Run the switch drill above. Compare resumed and uninterrupted results on a deterministic mock and repeat a small real subset after restart.
2. **Numerical pilot.** Use 30 fixed prompts across short, 512-token and 2048-token inputs with 32 forced continuation tokens each, within context. Repeat L, S and A on a subset to measure self-variation. Check native IDs, then embeddings, selected layers, boundaries, logits and free generation. Bisect mismatching layers on the first divergent prefix before scaling up.
3. **Corpus and tasks.** Freeze a held-out corpus with document boundaries, BOS policy, context windows, stride and target masks. Score each eligible next token exactly once. Pilot 100 examples per task where available, stratifying MMLU by subject. Use GSM8K generation with a pinned answer extractor and sufficient task-specific output budget. Use continuation likelihoods for HellaSwag, ARC-Challenge and MMLU according to the pinned task definitions. Preserve option tokenization, normalization, few-shot count and aggregation. A chat letter-choice proxy gets its own name and score. Implement rolling likelihood through the trace path. Validate each adapter before publishing benchmark names.
4. **Confirmatory run.** Use the pilot's paired disagreement rate and document-level variance to size a separate held-out run for the chosen margins and power. Freeze margins, primary comparisons, sample counts and exclusions before collection. If the available dataset is too small, report uncertainty. Repeat a fixed L subset at the end to check drift.
5. **Codec and performance runs.** Add D and F only when available. Repeat matched raw controls. Disable tracing for timing, warm up separately, alternate deployment order across sequential blocks and hold route and hardware fixed. Measure end-to-end p50/p95 latency, server prefill and decode tokens/s, peak GPU memory, bytes per token and failures. Use server timers for phase rates and streaming instrumentation for time to first token. Mark missing telemetry unavailable. Keep cold and warm results separate.

## 5. Reporting and acceptance

Produce `summary.md`, `metrics.json`, `pairs.csv` and plots of error by layer, quality by prompt length and quality versus transferred bytes. Show each backend against L plus the adjacent comparisons above. Include the first divergent case, reference top-two logit margin, both predictions, stop reasons, task gains and losses and links to traces. Report per-task scores and denominators so gains on one benchmark cannot hide losses on another.

| Evidence | Calculation and decision |
|---|---|
| Integrity | Require matching model, frozen cases, vocabulary and scoring policy. Fail native input parity on any unexpected ID mismatch. Flag non-finite model values and invalid shapes. Separate forced-ID results from native parity. |
| Reversible compression | Require zero reconstructed byte mismatches at every tested cut and step relative to the same wire dtype. Require actual compressed traffic. Investigate deterministic token or logit changes even when bytes match. |
| Numerical behavior | Compute MAE, RMSE, max absolute error, cosine similarity with zero-norm handling, top-1 agreement and KL(reference ∥ candidate) using stable full-vocabulary log-softmax. Report distributions by layer and position. Set tolerances from independent repeatability tests and engineering requirements before confirmation. |
| Generation | Report first differing token, common prefix length, exact greedy sequence agreement and scored answers. A different continuation alone does not establish a quality loss. |
| Corpus | PPL = exp(total negative log likelihood / scored tokens). Report relative increase as candidate PPL / reference PPL − 1. Resample paired documents and recompute token-weighted PPL. |
| Task quality | Report candidate minus reference accuracy in percentage points and paired confidence bounds. Resample paired examples within strata, preserving task weighting. Count malformed model answers per the frozen scorer. Report infrastructure failures separately and block a final verdict until resolved. |

**Decision rule.** For each required comparison, pass task non-inferiority only if the one-sided 95% lower confidence bound exceeds the negative allowed drop. Pass perplexity only if the upper bound is below the allowed relative increase. Use paired bootstrap intervals for adequately populated samples and a paired-proportion score interval for sparse binary disagreements, including zero discordances. Predefine multiplicity handling for separate claims. If the interval lies wholly beyond the allowed loss, flag regression. If it crosses the margin, report inconclusive. With unset margins report measurements only. Exact transport failures always fail independently of task scores.

The first useful deliverable is milestones 1–3 plus the successful switch drill. Numerical parity requires milestone 4. A defensible quality claim also needs the held-out task and corpus results, named model, topology, precision, measured uncertainty and agreed tolerances.
