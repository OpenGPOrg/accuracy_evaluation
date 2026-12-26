# OpenGP accuracy evaluation

Run the same frozen prompts on llama.cpp and OpenGP **one server at a time**. Each response is committed to SQLite. Switch servers after any completed case, then produce paired comparisons offline. No second GPU or simultaneous access to the endpoints is needed.

This release supports chat generation, answer scoring, importing teacher-forced NumPy traces and auditing captured lossless wire bytes. The included 20 questions are a smoke test. They cannot establish general model quality. Neither server's chat API supplies the full tensors needed for numerical parity. See [diagnostic formats](DIAGNOSTICS.md) and the [research plan](IMPLEMENTATION_PLAN.md).

## Install and prepare

Run from `accuracy_evaluation/` on a Linux controller with Python 3.11 or newer. The controller can be a laptop. Keep all collections for the GPU on the same controller and user account. A local advisory lock prevents two collectors under that account from running together. It cannot coordinate different hosts or prevent manual GPU use.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
cp experiment.example.yaml pilot.yaml
```

Edit [pilot.yaml's template](experiment.example.yaml) before preparing. Use the real POST URLs including their paths. For a quick two-server trial keep just the first two backends and remove the entire `comparisons` list. Reference comparisons are added automatically. The full example schedules five deployments across 100 case/backend combinations.

```bash
python -m opengp_eval prepare pilot.yaml
python -m opengp_eval status qwen25-pilot
```

Preparation reads local files only. It hashes the GGUF, validates settings and freezes ordered cases plus configuration in `runs/qwen25-pilot/`. If the controller lacks weights, replace `model.gguf` with `model.gguf_sha256` from `sha256sum MODEL.gguf` on the serving host. Verify every copy. Relative paths in YAML resolve beside the YAML. Pass the printed directory instead of the experiment name when using a custom output location.

Subsequent commands use the frozen manifest. Changing the original YAML has no effect until preparation. Repeating preparation with identical inputs is safe. Change the experiment name for different prompts, settings, backend lists or model builds. Use `prepare pilot.yaml --suite smoke` to freeze only that suite. Later commands also accept `--suite NAME` to select from already frozen cases.

## Run one server at a time

The controller does not start or stop the servers. The examples below assume built binaries and use loopback. Update the YAML addresses accordingly or use a private network or SSH tunnel to the GPU server. Start each server in a separate terminal from the controller commands. Wait for readiness before collecting.

### 1. llama.cpp reference

From the repository root on the server, using the [local server options](../others/llama_cpp/tools/server/README.md), run

```bash
MODEL=opengp_dis_libp2p/models/qwen2.5-1.5b-instruct-q4_k_m.gguf
others/llama_cpp/build/bin/llama-server -m "$MODEL" --alias qwen25 \
  --host 127.0.0.1 --port 8080 -c 4096 -np 1 -ngl 99
```

On the controller, run

```bash
python -m opengp_eval run qwen25-pilot --backend llama-cpp --limit 5
python -m opengp_eval status qwen25-pilot
```

This commits the first five cases and exits. For normal campaigns omit `--limit` and finish the reference in one session. Stop llama.cpp and check GPU memory with `nvidia-smi` before starting OpenGP.

### 2. OpenGP single node

From the repository root on the server, run

```bash
opengp_dis_libp2p/build/opengp_server \
  --model opengp_dis_libp2p/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --model-name qwen25 --host 127.0.0.1 --port 8081 --device gpu \
  --ctx-size 4096 --kv-precision f16 --no-think
```

On the controller, run

```bash
python -m opengp_eval run qwen25-pilot --backend opengp-single-node
python -m opengp_eval report qwen25-pilot --partial
```

If you paused the reference, stop OpenGP, restart the same llama.cpp deployment and run

```bash
python -m opengp_eval resume qwen25-pilot --backend llama-cpp
```

Both `run` and `resume` skip checksummed successes. After a failure or Ctrl+C during a request, verify the previous server has finished or restart it before adding `--retry-failed`. No automatic retry occurs because a timed-out server may still be generating. Each failed request counts toward `max_attempts`. Interrupted attempts remain recorded without consuming the failure budget. Once exhausted, preserve the failed run and prepare a new experiment. After a hard kill the next collector marks stale running rows interrupted.

### 3. OpenGP distributed

Skip this section for the two-backend configuration. Use the same checkpoint on each participant. Example loopback setup from `opengp_dis_libp2p/` in separate terminals, after installing the coordinator requirements and building the executor. Check available memory before placing both stages on the same GPU.

```bash
python3 coordinator/coordinator.py --host 127.0.0.1 --port 8765 --planner base --tail-lm-head off
```
```bash
./build/opengp_executor --role worker --listen-port 9002 --transport libp2p --libp2p-allow-loopback
```
```bash
./build/opengp_executor --role server --listen-port 9001 --transport libp2p --libp2p-allow-loopback \
  --model qwen2.5-1.5b-instruct-q4_k_m.gguf --ctx-size 4096 --kv-precision f16 \
  --min-nodes 2 --wire-dtype fp32 --final-dtype fp32 --no-think --host 127.0.0.1 --port 8082
```

Check actual layer assignments, device placement, negotiated precision, sampler location and that packets cross the cut. A one-stage fallback invalidates this comparison. Record verified values on the controller in `runs/current-deployment.json`. For example, replace the placeholder hash and build below with actual evidence.

```json
{
  "gguf_sha256": "REPLACE_WITH_64_LOWERCASE_HEX_DIGITS",
  "build": "REPLACE_WITH_COMMIT_AND_BUILD_ID",
  "deployment": {"stages": 2, "lm_head": "head", "wire": "fp32", "final": "fp32", "codec": "raw"}
}
```

The runner checks the record against YAML and pins its contents on first collection. Include stable extra fields for hardware, layer map, route or launch flags if useful. Keep volatile session IDs outside this file. You can also set `evidence` on a single-node backend with the deployment object omitted. Shared distributed endpoints require evidence because the health response cannot distinguish precision variants. The runner cannot independently verify that a manually supplied record is current.

Run each row separately. Stop the previous deployment, change both server flags as needed, verify the new session and refresh the evidence file before the next row. The values are startup parameters, never chat request fields.

| Controller command | Wire | Final hidden |
|---|---|---|
| `python -m opengp_eval run qwen25-pilot --backend opengp-distributed` | fp32 | fp32 |
| `python -m opengp_eval run qwen25-pilot --backend opengp-wire16` | fp16 | fp32 |
| `python -m opengp_eval run qwen25-pilot --backend opengp-default16` | fp16 | fp16 |

## Read the report

```bash
python -m opengp_eval report qwen25-pilot
```

Reports require all selected cases unless you add `--partial`. Find outputs in `runs/qwen25-pilot/reports/_all/` or the selected suite directory.

- `report.md` shows coverage, paired scores, change, gains, losses and bootstrap bounds. A gain means only the candidate got the answer right. Inspect losses even if net change is zero.
- `summary.json` includes session metadata, invalid answer counts, exact text matches and paired p50/p95 end-to-end HTTP times. These include network time. Trace imports have no inference timing.
- `cases.csv` contains paired states, outputs, expected answers, finish reasons, usage and per-case diagnostics. Treat generated text as untrusted data when importing into spreadsheets.
- `state.sqlite` retains requests, response bodies, attempts and checksums. Keep it together with `manifest.json` and `cases.jsonl`. These files can contain private prompts and outputs. Keep raw data out of source control.

The change is candidate minus reference in percentage points. Bootstrap p05 and p95 are the two one-sided 95% percentile bounds, together a central 90% interval. Each case is treated as an independent unit. The optional margins produce exploratory labels only. Fewer than 30 pairs, degenerate bounds, or fewer than five gains or losses for chat yield inconclusive labels when margins are set. These conservative screening rules do not replace a powered, held-out non-inferiority study. Cache reuse, tokenization differences and unverified deployment settings can affect results.

## Add cases and backends

Each JSONL line is one independent case. For example,

```json
{"id":"sum","messages":[{"role":"user","content":"Reply with just 17 + 25."}],"expected":"42","max_tokens":16}
```

Use unique file-safe IDs per suite. The optional per-case token budget overrides the shared budget. Ensure rendered prompt plus generation fits context. The controller cannot count native chat tokens in advance. A suite has `name`, `source`, `mode: generate`, `scorer` and optional dataset `revision` and `split`.

| Scorer | Rule |
|---|---|
| `exact_trimmed` | Strip surrounding whitespace and compare case-sensitively. |
| `choice` | Accept a single ASCII letter, ignoring case. This is a generated-choice proxy. |
| `number` | Compare signed decimal values, optionally with thousands separators. Use the text after the last `####` if present. |

Invalid answers count as wrong. Failed HTTP requests are reported as missing pairs. For standard benchmarks preserve official splits, task prompts, scorer and likelihood protocols separately. No benchmark datasets are downloaded.

Use `adapter: llama_cpp` or `adapter: opengp`. The former sends thinking through `chat_template_kwargs`, the latter uses `enable_thinking`. The shared sampler is sent explicitly. The only supported cache policy is `server_default`. Both OpenGP paths may reuse prefixes. The collector checks only the active server via `/health` and `/v1/models` before generation. Override these with `health_path` and `models_path` for a reverse proxy. For bearer auth set `api_key_env` to an environment variable name. Never place tokens in YAML or evidence files. Use HTTPS for remote credentials.
