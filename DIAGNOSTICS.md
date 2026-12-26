# Numerical and transport diagnostics

These commands analyze files captured by the engines. Chat responses alone cannot provide these measurements. Native capture hooks and standardized task adapters are still needed. Do not interpret the synthetic examples below as model measurements.

## Teacher-forced traces

Freeze one common token sequence for every backend. Replay the reference prefix even after a prediction changes. Verify native prompt IDs separately if investigating template or tokenizer differences. Add a suite to the YAML before preparation.

```yaml
  - name: parity
    source: cases/parity.jsonl
    mode: forced_tokens
    tensors: [embedding, block_12, logits]
```

Example JSONL row with an illustrative vocabulary digest

```json
{"id":"doc1","ids":[1,2,0,3],"positions":[0,2],"vocab_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}
```

Use a stable hash of the same ordered vocabulary including special tokens on both engines. Positions are zero-based prediction positions. This row scores token 2 given [1] and token 3 given [1,2,0]. Freeze context windows and masks to score every intended corpus target once. For corpus estimates make each case one independent document and include all eligible positions. The importer does not reconstruct document overlap or tokenize raw text.

Export `<trace-root>/<suite>/<id>.npz` separately for each backend. Use numeric arrays and a scalar string without Python objects. For example, the following creates a **synthetic** trace for validating the format.

```python
from pathlib import Path
import numpy as np

folder = Path("traces/example/parity")
folder.mkdir(parents=True, exist_ok=True)
np.savez(folder / "doc1.npz",
         ids=np.array([1, 2, 0, 3]),
         positions=np.array([0, 2]),
         vocab_sha256=np.array("a" * 64),
         embedding=np.eye(2, dtype=np.float32),
         block_12=np.eye(2, dtype=np.float32),
         logits=np.array([[0., 0., 2., 0.], [0., 0., 0., 3.]]))
```

- Each named tensor has shape `[number of positions, width]`, in the frozen position order. Match the exact graph location across engines. For example, compare post-block residuals before the following normalization. Tensors must be finite floating point arrays.
- For `logits`, include all vocabulary columns in token ID order after model transforms and before penalties or sampling. The importer computes log-softmax and gathers the next-token log probabilities. Top-k output is insufficient.
- For corpus-only scoring omit `tensors` and supply `target_logprobs`, a floating point vector of finite, nonpositive natural log probabilities from the full vocabulary at the frozen positions. Do the same whenever `logits` is absent from the tensor list. This avoids archiving full logits for every token.
- Store small shards. The collector stores a complete NPZ per case as a checksummed SQLite blob. Use only trusted input archives. Large dense exports can exhaust memory or SQLite blob limits.

Import each deployment in turn. Pass the parent directory containing `parity/`. No HTTP call is made. If the backend has an evidence path, supply the matching deployment record as for chat.

```bash
python -m opengp_eval run qwen25-pilot --backend llama-cpp --suite parity --traces traces/llama
python -m opengp_eval run qwen25-pilot --backend opengp-single-node --suite parity --traces traces/single
python -m opengp_eval report qwen25-pilot --suite parity --partial
```

Inspect `cases.csv` for per-case tensor MAE, RMSE, maximum absolute difference and mean row cosine similarity. Two zero vectors score 1, a zero and nonzero vector score 0. Logit metrics also include top-1 agreement and KL(reference ‖ candidate) in nats. `summary.json` reports unweighted means of these case metrics. Corpus perplexity uses exp(sum of negative log probabilities / total scored tokens). Relative PPL increase is candidate PPL divided by reference PPL minus one. Positive values indicate worse likelihood. Bootstrap resampling keeps paired cases together.

## Lossless activation compression

For each edge and step, capture the original numeric bytes **after** the selected FP32 or FP16 cast and before compression. Capture the receiver's reconstructed bytes before expansion. Use the same packet for both captures. Include raw fallbacks. Write a JSONL record per packet with paths relative to the record file.

```json
{"case":"doc1","edge":"stage0-stage1","step":0,"original":"send/0.bin","restored":"receive/0.bin","payload_bytes":785,"codec":"zstd"}
```

```bash
python -m opengp_eval audit-wire captures/packets.jsonl
```

The auditor checks unique (case, edge, step) keys, compares byte strings directly and reports payload savings excluding framing. It exits unsuccessfully for any mismatch, empty input or all-raw bypass. Include direction and chunk number in the edge name when sending multiple packets per step. Check expected packet coverage against the engine's execution log separately. A passing capture says nothing about unrecorded packets.

For lossy quantization use the numerical path to compare floating point values before quantization and after reconstruction at the same positions. Evaluate downstream quality against both raw FP32 and the current FP16 deployment. Byte equality is appropriate only for reversible codecs at matched wire precision.
