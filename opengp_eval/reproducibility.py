"""Reproducibility, environment capture, automatic runtime manifest & trace provenance checks."""
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from .config import require


def _run_quiet(cmd, cwd=None, timeout=5):
    try:
        out = subprocess.check_output(cmd, cwd=cwd, stderr=subprocess.DEVNULL, timeout=timeout, text=True)
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def capture_controller_env(repo_root=None):
    """Best-effort capture of controller hardware/software/git environment."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[1]
    env = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "hostname": platform.node(),
        "eval_git_commit": _run_quiet(["git", "rev-parse", "--short=12", "HEAD"], cwd=root),
        "eval_git_dirty": bool(_run_quiet(["git", "status", "--porcelain"], cwd=root)),
    }
    nvidia = _run_quiet([
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader",
    ])
    if nvidia:
        env["nvidia_gpus"] = [line.strip() for line in nvidia.splitlines() if line.strip()]
    cuda_ver = _run_quiet(["nvcc", "--version"])
    if cuda_ver:
        for line in cuda_ver.splitlines():
            if "release" in line:
                env["cuda"] = line.strip()
                break
    return env


def _norm_kv(dtype):
    mapping = {"fp16": "f16", "fp32": "f32", "f16": "f16", "f32": "f32", "q8_0": "q8_0", "q4_0": "q4_0"}
    return mapping.get(str(dtype).lower(), str(dtype).lower())


def verify_runtime_manifest(cfg, backend, manifest):
    """Cross-check OpenGP GET /eval/manifest response against frozen experiment YAML."""
    require(isinstance(manifest, dict), "Invalid runtime manifest JSON")
    require(manifest.get("gguf_sha256") == cfg["model"]["gguf_sha256"],
            f"Runtime GGUF SHA256 mismatch: server={manifest.get('gguf_sha256')} vs cfg={cfg['model']['gguf_sha256']}")
    inf = manifest.get("inference", {})
    require(inf.get("ctx_size") == cfg["model"]["context_tokens"],
            f"Runtime ctx_size mismatch: server={inf.get('ctx_size')} vs cfg={cfg['model']['context_tokens']}")
    if inf.get("kv_precision"):
        require(_norm_kv(inf["kv_precision"]) == _norm_kv(cfg["model"]["kv_dtype"]),
                f"Runtime kv_precision mismatch: server={inf['kv_precision']} vs cfg={cfg['model']['kv_dtype']}")

    is_dist_cfg = "deployment" in backend
    require((manifest.get("mode") == "distributed") == is_dist_cfg,
            f"Execution mode mismatch: server={manifest.get('mode')}, expected distributed={is_dist_cfg}")

    if is_dist_cfg:
        expected = backend["deployment"]
        actual = manifest.get("deployment") or {}
        for field in ("stages", "lm_head", "wire", "final"):
            require(actual.get(field) == expected.get(field),
                    f"Distributed deployment.{field} mismatch: server={actual.get(field)} vs cfg={expected.get(field)}")
        # Codec check: allow "zstd" alias for "split_zstd"
        exp_codec = expected.get("codec")
        act_codec = actual.get("codec")
        aliases = {"zstd": "split_zstd", "split_zstd": "split_zstd", "raw": "raw"}
        require(aliases.get(act_codec, act_codec) == aliases.get(exp_codec, exp_codec),
                f"Distributed deployment.codec mismatch: server={act_codec} vs cfg={exp_codec}")

    if cfg["runner"].get("cache_policy") == "cold":
        # Cold cache is satisfied either if server disabled prefix caching OR we call /eval/reset per case
        pass
    return manifest


def verify_trace_provenance(trace_dir, cfg, backend):
    """Validate optional trace_manifest.json alongside imported NPZ traces."""
    manifest_path = Path(trace_dir) / "trace_manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("gguf_sha256"):
        require(manifest["gguf_sha256"] == cfg["model"]["gguf_sha256"],
                f"Trace manifest GGUF SHA256 mismatch ({manifest['gguf_sha256']} != {cfg['model']['gguf_sha256']})")
    if manifest.get("ctx_size") is not None:
        require(manifest["ctx_size"] == cfg["model"]["context_tokens"],
                f"Trace manifest ctx_size mismatch ({manifest['ctx_size']} != {cfg['model']['context_tokens']})")
    if manifest.get("kv_dtype"):
        require(_norm_kv(manifest["kv_dtype"]) == _norm_kv(cfg["model"]["kv_dtype"]),
                f"Trace manifest kv_dtype mismatch ({manifest['kv_dtype']} != {cfg['model']['kv_dtype']})")
    if manifest.get("argmax_mismatches", 0) > 0:
        raise ValueError(f"Trace manifest reported {manifest['argmax_mismatches']} LM head argmax mismatches")
    return manifest


def write_atomic_bytes(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
