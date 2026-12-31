"""Offline activation compression & quantization replay workbench (Phase 6)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import subprocess
import time
import zlib

import numpy as np

from .config import require
from .numerical import compare_tensor_pair

try:
    import zstandard as _zstd
except ImportError:  # pragma: no cover - optional extra
    _zstd = None


def _compress_bytes(data: bytes, level: int = 3) -> tuple[bytes, str]:
    if _zstd is not None:
        return _zstd.ZstdCompressor(level=level).compress(data), "zstd"
    return zlib.compress(data, level=min(max(level, 1), 9)), "zlib-fallback"


def _decompress_bytes(data: bytes, backend: str) -> bytes:
    if backend == "zstd":
        if _zstd is None:
            raise RuntimeError("zstandard is required to decompress zstd payload")
        return _zstd.ZstdDecompressor().decompress(data)
    return zlib.decompress(data)


def _byte_plane_split(raw: bytes, width: int) -> bytes:
    """Transpose contiguous width-byte elements into width separate byte planes."""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, width)
    return np.ascontiguousarray(arr.T).tobytes()


def _byte_plane_unsplit(planes: bytes, width: int) -> bytes:
    n_elems = len(planes) // width
    arr = np.frombuffer(planes, dtype=np.uint8).reshape(width, n_elems)
    return np.ascontiguousarray(arr.T).tobytes()


def _encode_decode_fp16(x: np.ndarray) -> tuple[np.ndarray, int, float, float, str]:
    t0 = time.perf_counter()
    enc = x.astype(np.float16).tobytes()
    t1 = time.perf_counter()
    dec = np.frombuffer(enc, dtype=np.float16).astype(np.float32).reshape(x.shape)
    t2 = time.perf_counter()
    return dec, len(enc), (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, "ieee-fp16"


def _encode_decode_split_zstd(x: np.ndarray, use_fp16: bool, level: int = 3) -> tuple[np.ndarray, int, float, float, str]:
    t0 = time.perf_counter()
    src = x.astype(np.float16 if use_fp16 else np.float32)
    width = 2 if use_fp16 else 4
    planes = _byte_plane_split(src.tobytes(), width)
    comp, backend = _compress_bytes(planes, level=level)
    t1 = time.perf_counter()
    raw_planes = _decompress_bytes(comp, backend)
    raw = _byte_plane_unsplit(raw_planes, width)
    dec = np.frombuffer(raw, dtype=np.float16 if use_fp16 else np.float32).astype(np.float32).reshape(x.shape)
    t2 = time.perf_counter()
    return dec, len(comp), (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, backend


def _encode_decode_int8_per_token(x: np.ndarray) -> tuple[np.ndarray, int, float, float, str]:
    t0 = time.perf_counter()
    rows, cols = x.shape
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    scales = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(x / scales), -127, 127).astype(np.int8)
    nbytes = q.nbytes + scales.nbytes
    t1 = time.perf_counter()
    dec = q.astype(np.float32) * scales
    t2 = time.perf_counter()
    return dec.reshape(rows, cols), nbytes, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, "int8-sym-row"


def _encode_decode_int_group(x: np.ndarray, bits: int, group_size: int) -> tuple[np.ndarray, int, float, float, str]:
    require(bits in (4, 8), f"Unsupported bit width {bits}")
    require(group_size > 0, "group_size must be positive")
    t0 = time.perf_counter()
    rows, cols = x.shape
    pad = (-cols) % group_size
    xp = np.pad(x, ((0, 0), (0, pad)), mode="constant") if pad else x
    ng = xp.shape[1] // group_size
    xg = xp.reshape(rows, ng, group_size)
    qmax = 127.0 if bits == 8 else 7.0
    amax = np.max(np.abs(xg), axis=-1, keepdims=True)
    scales = np.where(amax > 0.0, amax / qmax, 1.0).astype(np.float16)
    scales_f = scales.astype(np.float32)
    q = np.clip(np.rint(xg / scales_f), -qmax, qmax).astype(np.int8)
    if bits == 8:
        nbytes = q.size + scales.nbytes
    else:
        # Pack two signed 4-bit lanes per byte
        nbytes = (q.size + 1) // 2 + scales.nbytes
    t1 = time.perf_counter()
    dec = (q.astype(np.float32) * scales_f).reshape(rows, xp.shape[1])[:, :cols]
    t2 = time.perf_counter()
    return np.ascontiguousarray(dec), nbytes, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, f"int{bits}-g{group_size}"


def _encode_decode_outlier_aware_int8(x: np.ndarray, outlier_pct: float = 1.0) -> tuple[np.ndarray, int, float, float, str]:
    """Keep top-p% outlier channels (by column max-abs) in FP16; INT8-quantize remaining bulk."""
    t0 = time.perf_counter()
    rows, cols = x.shape
    k = max(1, int(math.ceil(cols * (outlier_pct / 100.0))))
    k = min(k, cols)
    col_scores = np.max(np.abs(x), axis=0)
    out_idx = np.argpartition(col_scores, -k)[-k:].astype(np.int32)
    out_mask = np.zeros(cols, dtype=bool)
    out_mask[out_idx] = True
    bulk_idx = np.nonzero(~out_mask)[0]

    out_vals_fp16 = x[:, out_idx].astype(np.float16)
    if bulk_idx.size:
        bulk = x[:, bulk_idx]
        amax = np.max(np.abs(bulk), axis=1, keepdims=True)
        scales = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
        q_bulk = np.clip(np.rint(bulk / scales), -127, 127).astype(np.int8)
        nbytes = out_idx.nbytes + out_vals_fp16.nbytes + scales.nbytes + q_bulk.nbytes
    else:
        scales = np.empty((rows, 0), dtype=np.float32)
        q_bulk = np.empty((rows, 0), dtype=np.int8)
        nbytes = out_idx.nbytes + out_vals_fp16.nbytes
    t1 = time.perf_counter()

    dec = np.empty_like(x, dtype=np.float32)
    dec[:, out_idx] = out_vals_fp16.astype(np.float32)
    if bulk_idx.size:
        dec[:, bulk_idx] = q_bulk.astype(np.float32) * scales
    t2 = time.perf_counter()
    return dec, nbytes, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, f"outlier-fp16({outlier_pct:g}%)+int8"


DEFAULT_CODECS = [
    "fp16",
    "split_zstd_fp32",
    "split_zstd_fp16",
    "int8_per_token",
    "int8_per_group_g64",
    "int8_per_group_g128",
    "int4_per_group_g32",
    "int4_per_group_g64",
    "int4_per_group_g128",
    "outlier_aware_int8_p1",
    "outlier_aware_int8_p5",
]


def apply_codec(x: np.ndarray, codec: str, zstd_level: int = 3) -> dict:
    """Apply a named activation codec to a 2D FP32 activation tensor and measure fidelity/ratio."""
    arr = np.asarray(x, dtype=np.float32)
    require(arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] > 0, "Expected non-empty 2D tensor")
    orig_bytes = int(arr.nbytes)

    if codec == "fp16":
        dec, wire_bytes, enc_ms, dec_ms, backend = _encode_decode_fp16(arr)
    elif codec == "split_zstd_fp32":
        dec, wire_bytes, enc_ms, dec_ms, backend = _encode_decode_split_zstd(arr, use_fp16=False, level=zstd_level)
    elif codec == "split_zstd_fp16":
        dec, wire_bytes, enc_ms, dec_ms, backend = _encode_decode_split_zstd(arr, use_fp16=True, level=zstd_level)
    elif codec == "int8_per_token":
        dec, wire_bytes, enc_ms, dec_ms, backend = _encode_decode_int8_per_token(arr)
    elif codec.startswith("int8_per_group_g"):
        g = int(codec.rsplit("_g", 1)[1])
        dec, wire_bytes, enc_ms, dec_ms, backend = _encode_decode_int_group(arr, bits=8, group_size=g)
    elif codec.startswith("int4_per_group_g"):
        g = int(codec.rsplit("_g", 1)[1])
        dec, wire_bytes, enc_ms, dec_ms, backend = _encode_decode_int_group(arr, bits=4, group_size=g)
    elif codec.startswith("outlier_aware_int8_p"):
        pct = float(codec.rsplit("_p", 1)[1])
        dec, wire_bytes, enc_ms, dec_ms, backend = _encode_decode_outlier_aware_int8(arr, outlier_pct=pct)
    else:
        raise ValueError(f"Unknown replay codec {codec!r}")

    metrics = compare_tensor_pair(arr, dec, is_logits=False)
    abs_err = np.abs(arr.astype(np.float64) - dec.astype(np.float64))
    thr = float(np.quantile(np.abs(arr), 0.99))
    out_mask = np.abs(arr) >= thr
    outlier_err = float(abs_err[out_mask].mean()) if np.any(out_mask) else 0.0
    ratio = (orig_bytes / wire_bytes) if wire_bytes > 0 else 0.0
    return {
        "codec": codec,
        "backend": backend,
        "original_bytes": orig_bytes,
        "wire_bytes": int(wire_bytes),
        "compression_ratio": ratio,
        "savings_pct": (1.0 - wire_bytes / orig_bytes) * 100.0 if orig_bytes else 0.0,
        "encode_ms": enc_ms,
        "decode_ms": dec_ms,
        "outlier_p99_mae": outlier_err,
        "metrics": metrics,
        "reconstructed": dec,
    }


def _write_npy_v1(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr, allow_pickle=False)


def replay_directory(
    trace_dir: Path,
    tensors: list[str] | None = None,
    codecs: list[str] | None = None,
    out_json: Path | None = None,
    zstd_level: int = 3,
    downstream_cmd: str | None = None,
    dump_dir: Path | None = None,
) -> dict:
    """Replay activation codecs across all NPZ files in a trace directory."""
    npz_files = sorted(trace_dir.rglob("*.npz"))
    require(npz_files, f"No .npz trace files found under {trace_dir}")
    codec_list = codecs or list(DEFAULT_CODECS)
    tensor_filter = set(tensors) if tensors else None
    records = []
    agg_by_codec: dict[str, list[dict]] = {c: [] for c in codec_list}
    agg_by_layer: dict[str, dict[str, list[dict]]] = {}

    for p in npz_files:
        with np.load(p, allow_pickle=False) as data:
            available = [
                k for k in data.files
                if k not in ("ids", "positions", "vocab_sha256", "target_logprobs", "logits")
                and (tensor_filter is None or k in tensor_filter)
                and data[k].ndim == 2 and data[k].dtype.kind == "f"
            ]
            for tname in available:
                arr = data[tname]
                agg_by_layer.setdefault(tname, {c: [] for c in codec_list})
                for codec in codec_list:
                    res = apply_codec(arr, codec, zstd_level=zstd_level)
                    recon = res.pop("reconstructed")
                    rec = {
                        "file": str(p.relative_to(trace_dir)),
                        "tensor": tname,
                        **res,
                    }
                    if dump_dir is not None:
                        npy_path = dump_dir / codec / f"{p.stem}__{tname}.npy"
                        _write_npy_v1(npy_path, recon)
                        if downstream_cmd:
                            cmd = downstream_cmd.format(
                                input_npy=str(npy_path),
                                codec=codec,
                                tensor=tname,
                                case=p.stem,
                            )
                            proc = subprocess.run(cmd, shell=True, capture_output=True, text=True)
                            rec["downstream_rc"] = proc.returncode
                            rec["downstream_stdout"] = proc.stdout.strip()
                    records.append(rec)
                    agg_by_codec[codec].append(rec)
                    agg_by_layer[tname][codec].append(rec)

    require(records, "No matching 2D float activation tensors found to replay")

    summary_codecs = {}
    for codec, items in agg_by_codec.items():
        if not items:
            continue
        tot_orig = sum(i["original_bytes"] for i in items)
        tot_wire = sum(i["wire_bytes"] for i in items)
        summary_codecs[codec] = {
            "count": len(items),
            "backend": items[0]["backend"],
            "original_bytes": tot_orig,
            "wire_bytes": tot_wire,
            "compression_ratio": (tot_orig / tot_wire) if tot_wire else 0.0,
            "savings_pct": (1.0 - tot_wire / tot_orig) * 100.0 if tot_orig else 0.0,
            "mean_mae": float(np.mean([i["metrics"]["mae"] for i in items])),
            "mean_rmse": float(np.mean([i["metrics"]["rmse"] for i in items])),
            "max_abs": float(max(i["metrics"]["max_abs"] for i in items)),
            "mean_relative_l2": float(np.mean([i["metrics"]["relative_l2"] for i in items])),
            "mean_cosine": float(np.mean([i["metrics"]["cosine"] for i in items])),
            "mean_outlier_p99_mae": float(np.mean([i["outlier_p99_mae"] for i in items])),
            "mean_encode_ms": float(np.mean([i["encode_ms"] for i in items])),
            "mean_decode_ms": float(np.mean([i["decode_ms"] for i in items])),
        }

    layer_sensitivity = {
        tname: {
            codec: {
                "compression_ratio": float(np.mean([i["compression_ratio"] for i in items])),
                "mean_rmse": float(np.mean([i["metrics"]["rmse"] for i in items])),
                "mean_relative_l2": float(np.mean([i["metrics"]["relative_l2"] for i in items])),
                "mean_cosine": float(np.mean([i["metrics"]["cosine"] for i in items])),
            }
            for codec, items in cmap.items() if items
        }
        for tname, cmap in agg_by_layer.items()
    }

    report = {
        "trace_dir": str(trace_dir),
        "n_files": len(npz_files),
        "n_records": len(records),
        "zstd_backend": "zstd" if _zstd is not None else "zlib-fallback",
        "codecs": summary_codecs,
        "layer_sensitivity": layer_sensitivity,
        "records": records,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n")
    return report
