"""Research-grade numerical metrics, first-divergence detection, tokenization parity, and trace merging."""
import json
import re
from pathlib import Path

import numpy as np

from .config import require


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z64 = np.asarray(z, dtype=np.float64)
    return z64 - np.logaddexp.reduce(z64, axis=1, keepdims=True)


def _topk_overlap(x: np.ndarray, y: np.ndarray, k: int) -> float:
    vocab = x.shape[1]
    kk = min(k, vocab)
    if kk <= 0:
        return 1.0
    if kk == 1:
        return float((x.argmax(axis=1) == y.argmax(axis=1)).mean())
    # argpartition is O(V) instead of O(V log V) for 152k vocabularies
    ix = np.argpartition(x, -kk, axis=1)[:, -kk:]
    iy = np.argpartition(y, -kk, axis=1)[:, -kk:]
    overlaps = []
    for a_row, b_row in zip(ix, iy):
        overlaps.append(len(set(a_row.tolist()) & set(b_row.tolist())) / kk)
    return float(np.mean(overlaps))


def compare_tensor_pair(x_raw: np.ndarray, y_raw: np.ndarray, is_logits: bool = False) -> dict:
    """Compute comprehensive numerical comparison metrics for two [N, D] FP arrays."""
    x = np.asarray(x_raw, dtype=np.float64)
    y = np.asarray(y_raw, dtype=np.float64)
    require(x.shape == y.shape and x.ndim == 2 and x.shape[0] > 0,
            f"Incompatible tensor shapes {x.shape} vs {y.shape}")
    require(np.isfinite(x).all() and np.isfinite(y).all(), "Non-finite values in tensor comparison")

    diff = x - y
    abs_diff = np.abs(diff)

    # Row-wise norms & cosine similarity (zero-norm safe)
    nx = np.linalg.norm(x, axis=1)
    ny = np.linalg.norm(y, axis=1)
    denom = nx * ny
    cos = np.divide((x * y).sum(axis=1), denom, where=denom > 0,
                    out=np.all(x == y, axis=1).astype(np.float64))

    # Row-wise relative L2 error: ||x - y||_2 / ||x||_2
    diff_norm = np.linalg.norm(diff, axis=1)
    rel_l2 = np.divide(diff_norm, nx, where=nx > 0,
                       out=np.where(diff_norm == 0, 0.0, np.inf))
    finite_rel = rel_l2[np.isfinite(rel_l2)]
    mean_rel_l2 = float(finite_rel.mean()) if finite_rel.size else 0.0

    row_rmse = np.sqrt((diff ** 2).mean(axis=1))
    stats = {
        "mae": float(abs_diff.mean()),
        "rmse": float(np.sqrt((diff ** 2).mean())),
        "max_abs": float(abs_diff.max()),
        "relative_l2": mean_rel_l2,
        "cosine": float(cos.mean()),
        "min_cosine": float(cos.min()),
        "row_rmse_p95": float(np.quantile(row_rmse, 0.95)),
    }

    if is_logits:
        log_p = _log_softmax(x)
        log_q = _log_softmax(y)
        p = np.exp(log_p)
        q = np.exp(log_q)

        # KL(ref || cand) in nats
        kl_rows = np.maximum(0.0, (p * (log_p - log_q)).sum(axis=1))
        # Jensen-Shannon divergence: 0.5*KL(P||M) + 0.5*KL(Q||M)
        log_m = np.logaddexp(log_p, log_q) - np.log(2.0)
        js_rows = 0.5 * np.maximum(0.0, (p * (log_p - log_m)).sum(axis=1)) + \
                  0.5 * np.maximum(0.0, (q * (log_q - log_m)).sum(axis=1))

        top1_x = x.argmax(axis=1)
        top1_y = y.argmax(axis=1)
        agree = (top1_x == top1_y)

        # Reference top-1 minus top-2 logit margin on positions where predictions disagree
        margin_disagree = None
        if x.shape[1] >= 2 and not agree.all():
            top2 = np.partition(x, -2, axis=1)[:, -2:]
            margins = top2[:, 1] - top2[:, 0]
            margin_disagree = float(margins[~agree].mean())

        stats.update({
            "kl": float(kl_rows.mean()),
            "kl_max": float(kl_rows.max()),
            "js": float(js_rows.mean()),
            "top1": float(agree.mean()),
            "top5": _topk_overlap(x, y, 5),
            "top10": _topk_overlap(x, y, 10),
            "disagree_positions": int((~agree).sum()),
            "ref_top2_margin_on_disagree": margin_disagree,
        })

    return stats


def _tensor_order_key(name: str):
    """Canonical forward-pass ordering for first-divergence detection."""
    if name == "embedding":
        return (0, 0, name)
    m = re.fullmatch(r"block_(\d+)", name)
    if m:
        return (1, int(m.group(1)), name)
    m = re.fullmatch(r"boundary_(?:in|out)_L(\d+)", name)
    if m:
        sub = 0 if "_in_" in name else 1
        return (1, int(m.group(1)) * 2 + sub, name)
    if name == "final_norm":
        return (2, 0, name)
    if name == "logits":
        return (3, 0, name)
    return (4, 0, name)


def find_first_divergence(tensor_metrics: dict,
                          max_rel_l2: float = 1e-2,
                          min_cosine: float = 0.999,
                          max_kl: float = 1e-2) -> dict | None:
    """Identify the earliest tensor along the forward pass breaching numerical tolerances."""
    for name in sorted(tensor_metrics.keys(), key=_tensor_order_key):
        m = tensor_metrics[name]
        reasons = []
        if m.get("relative_l2", 0.0) > max_rel_l2:
            reasons.append(f"relative_l2={m['relative_l2']:.4g}>{max_rel_l2}")
        if m.get("cosine", 1.0) < min_cosine:
            reasons.append(f"cosine={m['cosine']:.6f}<{min_cosine}")
        if name == "logits" and m.get("kl", 0.0) > max_kl:
            reasons.append(f"kl={m['kl']:.4g}>{max_kl}")
        if reasons:
            return {"tensor": name, "reasons": reasons, "metrics": m}
    return None


def compare_tokenization(ref_jsonl: Path, cand_jsonl: Path) -> dict:
    """Compare native chat-template rendering and token IDs between two exporters."""
    def _load(p: Path):
        rows = {}
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            rows[obj["id"]] = obj
        return rows

    ref = _load(ref_jsonl)
    cand = _load(cand_jsonl)
    common = sorted(set(ref) & set(cand))
    missing_in_cand = sorted(set(ref) - set(cand))
    missing_in_ref = sorted(set(cand) - set(ref))

    prompt_matches = 0
    token_matches = 0
    mismatches = []

    for cid in common:
        r, c = ref[cid], cand[cid]
        p_ok = (r.get("rendered_prompt") == c.get("rendered_prompt"))
        r_ids = r.get("token_ids", [])
        c_ids = c.get("token_ids", [])
        t_ok = (r_ids == c_ids)
        prompt_matches += int(p_ok)
        token_matches += int(t_ok)
        if not (p_ok and t_ok):
            first_idx = None
            for i, (a, b) in enumerate(zip(r_ids, c_ids)):
                if a != b:
                    first_idx = i
                    break
            if first_idx is None and len(r_ids) != len(c_ids):
                first_idx = min(len(r_ids), len(c_ids))
            mismatches.append({
                "id": cid,
                "prompt_match": p_ok,
                "token_match": t_ok,
                "ref_len": len(r_ids),
                "cand_len": len(c_ids),
                "first_diff_index": first_idx,
                "ref_slice": r_ids[max(0, (first_idx or 0) - 2):(first_idx or 0) + 4],
                "cand_slice": c_ids[max(0, (first_idx or 0) - 2):(first_idx or 0) + 4],
            })

    n = len(common)
    vocab_match = all(ref[cid].get("vocab_sha256") == cand[cid].get("vocab_sha256") for cid in common) if n else False
    return {
        "compared": n,
        "missing_in_cand": missing_in_cand,
        "missing_in_ref": missing_in_ref,
        "vocab_sha256_match": vocab_match,
        "prompt_agreement": (prompt_matches / n) if n else 0.0,
        "token_agreement": (token_matches / n) if n else 0.0,
        "exact_matches": token_matches,
        "mismatches": mismatches,
    }


def merge_wire_logs(wire_dirs: list[Path], out_packets_jsonl: Path) -> dict:
    """Join distributed sender (send_packets.jsonl) and receiver (recv_packets.jsonl) logs
    into a unified packets.jsonl ready for `opengp-eval audit-wire`."""
    sends = {}
    recvs = {}

    for wd in wire_dirs:
        wd = Path(wd)
        sp = wd / "send_packets.jsonl"
        if sp.is_file():
            for line in sp.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (row["edge"], int(row["step"]), int(row["seq"]))
                sends[key] = (wd, row)
        rp = wd / "recv_packets.jsonl"
        if rp.is_file():
            for line in rp.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (row["edge"], int(row["step"]), int(row["seq"]))
                recvs[key] = (wd, row)

    out_packets_jsonl = Path(out_packets_jsonl).resolve()
    out_packets_jsonl.parent.mkdir(parents=True, exist_ok=True)
    matched = 0
    unmatched_send = 0
    unmatched_recv = 0
    lines = []

    for key in sorted(set(sends) | set(recvs)):
        if key not in sends:
            unmatched_recv += 1
            continue
        if key not in recvs:
            unmatched_send += 1
            continue
        s_dir, s_row = sends[key]
        r_dir, r_row = recvs[key]
        orig_abs = (s_dir / s_row["original"]).resolve()
        rest_abs = (r_dir / r_row["restored"]).resolve()
        # Use paths relative to out_packets_jsonl.parent (or absolute fallback)
        try:
            orig_rel = str(orig_abs.relative_to(out_packets_jsonl.parent))
        except ValueError:
            orig_rel = str(orig_abs)
        try:
            rest_rel = str(rest_abs.relative_to(out_packets_jsonl.parent))
        except ValueError:
            rest_rel = str(rest_abs)

        record = {
            "case": s_row.get("case", "default"),
            "edge": f"{s_row['edge']}_seq{key[2]}",
            "step": int(s_row["step"]),
            "original": orig_rel,
            "restored": rest_rel,
            "payload_bytes": int(s_row["payload_bytes"]),
            "codec": s_row["codec"],
        }
        lines.append(json.dumps(record, sort_keys=True))
        matched += 1

    out_packets_jsonl.write_text("\n".join(lines) + ("\n" if lines else ""))
    return {
        "matched_packets": matched,
        "unmatched_sends": unmatched_send,
        "unmatched_recvs": unmatched_recv,
        "output": str(out_packets_jsonl),
    }


def merge_stage_npz_shards(head_npz: Path, worker_shards: list[Path], out_npz: Path) -> Path:
    """Stitch worker-captured block_<i> / boundary_in_* tensors into a head NPZ trace."""
    with np.load(head_npz, allow_pickle=False) as hdata:
        merged = {k: hdata[k] for k in hdata.files}

    positions = merged["positions"].astype(np.int64)
    pos_to_idx = {int(p): i for i, p in enumerate(positions)}
    n_pos = len(positions)

    # Accumulate worker rows keyed by absolute pos_ids across chunks
    accum = {}
    for shard in sorted(worker_shards):
        with np.load(shard, allow_pickle=False) as wdata:
            if "pos_ids" not in wdata.files:
                continue
            w_pos = wdata["pos_ids"].astype(np.int64)
            for k in wdata.files:
                if k == "pos_ids" or k in merged:
                    continue
                arr = wdata[k]
                if arr.ndim != 2 or arr.shape[0] != len(w_pos):
                    continue
                if k not in accum:
                    accum[k] = np.full((n_pos, arr.shape[1]), np.nan, dtype=arr.dtype)
                for row_i, abs_p in enumerate(w_pos):
                    out_i = pos_to_idx.get(int(abs_p))
                    if out_i is not None:
                        accum[k][out_i] = arr[row_i]

    for k, arr in accum.items():
        if np.isfinite(arr).all():
            merged[k] = arr

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **merged)
    return out_npz
