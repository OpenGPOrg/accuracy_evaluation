"""Offline teacher-forced trace validation and numerical comparison."""
from io import BytesIO
import numpy as np

from .config import require


def arrays(raw, case, suite):
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        a = {k: data[k] for k in data.files}
    for k in ("ids", "positions"):
        require(a[k].dtype.kind in "iu" and np.array_equal(a[k], case[k]), f"Misaligned {k}")
    require(a["vocab_sha256"].item() == case["vocab_sha256"], "Vocabulary mismatch")
    n = len(case["positions"])
    for k in suite.get("tensors", []):
        x = a[k]
        require(x.ndim == 2 and x.shape[0] == n and x.shape[1] > 0 and x.dtype.kind == "f"
                and np.isfinite(x).all(), f"Invalid tensor {k}")
    if "logits" in suite.get("tensors", []):
        logits = a["logits"].astype(float)
        require(logits.shape[1] > max(case["ids"]), "Token outside vocabulary")
        logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
        a["target_logprobs"] = logp[np.arange(n), a["ids"][a["positions"].astype(np.intp) + 1]]
    p = a["target_logprobs"]
    require(p.dtype.kind == "f" and p.shape == (n,) and np.isfinite(p).all() and
            (p <= 0).all(), "Invalid target log probabilities")
    return a


def compare(a, b, suite):
    out = {}
    for k in suite.get("tensors", []):
        x, y = a[k].astype(float), b[k].astype(float)
        require(x.shape == y.shape, f"Shape mismatch in {k}")
        diff = x - y
        scale = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        cos = np.divide((x*y).sum(1), scale, where=scale > 0,
                        out=np.all(x == y, axis=1).astype(float))
        stats = dict(mae=float(abs(diff).mean()), rmse=float(np.sqrt((diff**2).mean())),
                     max_abs=float(abs(diff).max()), cosine=float(cos.mean()))
        if k == "logits":
            p, q = [z - np.logaddexp.reduce(z, axis=1, keepdims=True) for z in (x, y)]
            stats["kl"] = float((np.exp(p)*(p-q)).sum(1).mean())
            stats["top1"] = float((x.argmax(1) == y.argmax(1)).mean())
        out[k] = stats
    return out
