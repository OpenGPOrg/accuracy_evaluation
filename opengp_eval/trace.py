"""Offline teacher-forced trace validation and numerical comparison."""
from io import BytesIO
import numpy as np

from .config import require
from .numerical import compare_tensor_pair


def arrays(raw, case, suite):
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        a = {k: data[k] for k in data.files}
    for k in ("ids", "positions"):
        require(a[k].dtype.kind in "iu" and np.array_equal(a[k], case[k]), f"Misaligned {k}")
    require(a["vocab_sha256"].item() == case["vocab_sha256"], "Vocabulary mismatch")
    n = len(case["positions"])
    for k in suite.get("tensors", []):
        require(k in a, f"Missing required tensor {k}")
        x = a[k]
        require(x.ndim == 2 and x.shape[0] == n and x.shape[1] > 0 and x.dtype.kind == "f"
                and np.isfinite(x).all(), f"Invalid tensor {k}")
    if "logits" in suite.get("tensors", []):
        logits = a["logits"].astype(np.float64)
        require(logits.shape[1] > max(case["ids"]), "Token outside vocabulary")
        logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
        a["target_logprobs"] = logp[np.arange(n), a["ids"][a["positions"].astype(np.intp) + 1]]
    p = a["target_logprobs"]
    require(p.dtype.kind == "f" and p.shape == (n,) and np.isfinite(p).all() and
            (p <= 1e-9).all(), "Invalid target log probabilities")
    # Clamp tiny FP64 positive rounding dust (e.g. +1e-16) to 0.0
    a["target_logprobs"] = np.minimum(p.astype(np.float64), 0.0)
    return a


def compare(a, b, suite):
    out = {}
    for k in suite.get("tensors", []):
        out[k] = compare_tensor_pair(a[k], b[k], is_logits=(k == "logits"))
    return out
