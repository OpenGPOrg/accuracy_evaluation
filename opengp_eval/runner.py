"""Sequential collector. SQLite commits are per attempt, with optional external NPZ storage & replicates."""
import fcntl
import hashlib
from http.client import HTTPConnection, HTTPSConnection
import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from .config import digest, encode, require
from .reproducibility import (
    capture_controller_env,
    verify_runtime_manifest,
    verify_trace_provenance,
    write_atomic_bytes,
)
from .trace import arrays


@contextmanager
def lock():
    with Path(f"/tmp/opengp-eval-{os.getuid()}.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("A collector is already running for this user") from None
        yield


def connect(dest):
    db = sqlite3.connect(dest / "state.sqlite")
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE IF NOT EXISTS sessions(
            id INTEGER PRIMARY KEY, backend TEXT, started TEXT DEFAULT CURRENT_TIMESTAMP,
            metadata TEXT, identity TEXT, replicate INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS attempts(
            id INTEGER PRIMARY KEY, session INTEGER, backend TEXT, suite TEXT, item TEXT,
            started TEXT DEFAULT CURRENT_TIMESTAMP, request TEXT, state TEXT, elapsed REAL,
            response BLOB, checksum TEXT, error TEXT, replicate INTEGER DEFAULT 0,
            artifact_path TEXT);
        CREATE INDEX IF NOT EXISTS history ON attempts(backend,suite,item,id);
    """)
    # Safe schema migration for pre-v2 SQLite databases
    for table, col, decl in (
        ("sessions", "replicate", "INTEGER DEFAULT 0"),
        ("attempts", "replicate", "INTEGER DEFAULT 0"),
        ("attempts", "artifact_path", "TEXT"),
    ):
        cols = {r["name"] for r in db.execute(f"PRAGMA table_info({table})")}
        if col not in cols:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
    # Ensure unique accepted index supports replicates cleanly
    idx_sql = db.execute("SELECT sql FROM sqlite_master WHERE type='index' AND name='accepted'").fetchone()
    if idx_sql and "replicate" not in (idx_sql[0] or ""):
        db.execute("DROP INDEX accepted")
    db.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS accepted ON attempts(backend,replicate,suite,item)
        WHERE state='ok'
    """)
    db.commit()
    return db


def http(b, path, timeout, payload=None, method=None):
    url = urlsplit(b["url"])
    client = HTTPSConnection if url.scheme == "https" else HTTPConnection
    conn = client(url.hostname, url.port, timeout=timeout)
    headers = {"Content-Type": "application/json", "Connection": "close"}
    if "api_key_env" in b:
        token = os.getenv(b["api_key_env"])
        require(token, f"Missing environment variable {b['api_key_env']}")
        headers["Authorization"] = "Bearer " + token
    req_method = method or ("POST" if payload is not None else "GET")
    try:
        conn.request(req_method, path,
                     encode(payload).encode() if payload is not None else None, headers)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def preflight(cfg, b, online, traces_dir=None):
    metadata = {"controller_env": capture_controller_env()}
    if "evidence" in b:
        e = json.loads(Path(b["evidence"]).read_text())
        require(e["gguf_sha256"] == cfg["model"]["gguf_sha256"] and e["build"]
                and e.get("deployment") == b.get("deployment"), "Deployment evidence mismatch")
        metadata["evidence"] = e
    if traces_dir is not None:
        tm = verify_trace_provenance(traces_dir, cfg, b)
        if tm is not None:
            metadata["trace_manifest"] = tm
    if online:
        for key, path in (("health", "/health"), ("models", "/v1/models")):
            status, body = http(b, b.get(key + "_path", path), cfg["runner"]["timeout_seconds"])
            require(status == 200, f"{key} probe returned HTTP {status}")
            metadata[key] = json.loads(body)
        h = metadata["health"]
        require(h.get("status") == "ok" and b["model_id"] in
                [m["id"] for m in metadata["models"]["data"]], "Wrong model or unavailable server")
        if b["adapter"] == "opengp":
            require(h.get("model") == b["model_id"] and
                    (h.get("mode") == "distributed") == ("deployment" in b),
                    "Unexpected OpenGP model or execution mode")
            ctx = h.get("effective_ctx", h.get("ctx_size"))
            require(ctx == cfg["model"]["context_tokens"], f"OpenGP context mismatch ({ctx})")
            # Automatically probe GET /eval/manifest when available on OpenGP v2 servers
            try:
                m_status, m_body = http(b, b.get("manifest_path", "/eval/manifest"),
                                        cfg["runner"]["timeout_seconds"])
                if m_status == 200:
                    manifest = json.loads(m_body)
                    verify_runtime_manifest(cfg, b, manifest)
                    metadata["runtime_manifest"] = manifest
            except (OSError, ValueError, KeyError, AssertionError) as exc:
                # Only raise on actual manifest mismatch; ignore 404 on legacy servers
                if "mismatch" in str(exc).lower() or "invalid runtime manifest" in str(exc).lower():
                    raise
        if "deployment" in b and not b.get("evidence") and "runtime_manifest" not in metadata:
            require(sum(peer["url"] == b["url"] for peer in cfg["backends"]) == 1,
                    "Shared distributed URL requires deployment evidence or /eval/manifest")
    return metadata


def request(cfg, b, case):
    gen = cfg["generation"]
    data = dict(gen, messages=case["messages"], model=b["model_id"],
                max_tokens=case.get("max_tokens", gen["max_tokens"]))
    if b["adapter"] == "llama_cpp":
        data["chat_template_kwargs"] = {"enable_thinking": cfg["model"]["thinking"]}
        if cfg["runner"].get("cache_policy") == "cold":
            data["cache_prompt"] = False
    else:
        data["enable_thinking"] = cfg["model"]["thinking"]
    return data


def read_response_bytes(row, root: Path | None = None) -> bytes:
    """Load response bytes from inline SQLite BLOB or external checksummed artifact file."""
    art_path = row["artifact_path"] if "artifact_path" in row.keys() else None
    if art_path:
        p = Path(art_path)
        if not p.is_absolute() and root is not None:
            p = root / p
        return p.read_bytes()
    return row["response"]


def verify(row, root: Path | None = None):
    if row["state"] == "ok":
        raw = read_response_bytes(row, root)
        require(hashlib.sha256(raw).hexdigest() == row["checksum"],
                f"Corrupt response for {row['backend']}/{row['item']}")


def _reset_backend_if_cold(cfg, b):
    if cfg["runner"].get("cache_policy") != "cold":
        return
    if b["adapter"] == "opengp":
        status, body = http(b, b.get("reset_path", "/eval/reset"),
                            cfg["runner"]["timeout_seconds"], payload={}, method="POST")
        require(status == 200, f"Cold cache reset failed: HTTP {status} {body.decode(errors='replace')}")


def collect(db, cfg, cases, args, root: Path | None = None):
    b = next((b for b in cfg["backends"] if b["name"] == args.backend), None)
    require(b, "Unknown backend")
    replicate = getattr(args, "replicate", 0)
    require(type(replicate) is int and replicate >= 0, "Replicate must be a non-negative integer")
    suites = {s["name"]: s for s in cfg["suites"]}
    online_forced = bool(getattr(args, "online_forced", False))
    if args.traces or online_forced:
        target_modes = ("forced_tokens", "loglikelihood")
    else:
        target_modes = ("generate",)
    todo = [c for c in cases if suites[c["suite"]]["mode"] in target_modes]
    require(todo, "No matching cases. Use --traces DIR (or --online-forced for OpenGP) for forced_tokens/loglikelihood suites.")
    use_external = (cfg["runner"].get("artifact_storage", "sqlite") == "external") and (root is not None)

    with lock():
        with db:
            db.execute("UPDATE attempts SET state='interrupted' WHERE state='running'")
        pending = []
        for case in todo:
            key = (args.backend, replicate, case["suite"], case["id"])
            latest = db.execute(
                "SELECT * FROM attempts WHERE backend=? AND replicate=? AND suite=? AND item=? ORDER BY id DESC LIMIT 1",
                key).fetchone()
            if latest:
                verify(latest, root)
                if latest["state"] == "ok":
                    continue
                require(args.retry_failed, f"{key} needs --retry-failed after verifying idle/reset")
                failures = db.execute(
                    "SELECT count(*) FROM attempts WHERE backend=? AND replicate=? AND suite=? AND item=? AND state='failed'",
                    key).fetchone()[0]
                require(failures < cfg["runner"]["max_attempts"], f"Attempt limit reached for {key}")
            pending.append(case)
        if not pending:
            print("All selected cases already collected")
            return
        is_online = (not args.traces) or online_forced
        metadata = preflight(cfg, b, is_online, traces_dir=args.traces)
        rm = metadata.get("runtime_manifest")
        pin_obj = {
            "backend": b,
            "evidence": metadata.get("evidence"),
            "runtime_manifest": (
                {k: rm[k] for k in ("engine_commit", "gguf_sha256", "vocab_sha256", "deployment", "inference")
                 if k in rm} if rm else None
            ),
            "trace_manifest": metadata.get("trace_manifest"),
        }
        identity = digest(pin_obj)
        with db:
            prev = db.execute(
                "SELECT identity FROM sessions WHERE backend=? AND replicate=?",
                (args.backend, replicate)).fetchone()
            require(not prev or prev[0] == identity, "Backend evidence or runtime manifest changed since previous session")
            session = db.execute(
                "INSERT INTO sessions(backend,metadata,identity,replicate) VALUES(?,?,?,?)",
                (args.backend, encode(metadata), identity, replicate)).lastrowid
        if not b.get("evidence") and "runtime_manifest" not in metadata and "trace_manifest" not in metadata:
            print("Warning: runtime GGUF and deployment settings are unverified.")

        for case in pending[:args.limit]:
            suite_cfg = suites[case["suite"]]
            case_mode = suite_cfg["mode"]
            key = (args.backend, case["suite"], case["id"])
            if case_mode == "loglikelihood":
                payload = {
                    "suite": case["suite"],
                    "case_id": case["id"],
                    "n_choices": len(case["choices"]),
                    "vocab_sha256": case["vocab_sha256"],
                }
            elif args.traces:
                payload = {"ids": case["ids"], "positions": case["positions"]}
            elif online_forced:
                out_dir = (root / "artifacts" / args.backend / f"r{replicate}") if root else Path("traces") / args.backend
                payload = {
                    "suite": case["suite"],
                    "case_id": case["id"],
                    "ids": case["ids"],
                    "positions": case["positions"],
                    "vocab_sha256": case["vocab_sha256"],
                    "tensors": suite_cfg.get("tensors", []),
                    "trace_dir": str(out_dir.resolve()),
                    "execution_mode": case.get("execution_mode", "prefill_batch"),
                }
                if "prefill_len" in case:
                    payload["prefill_len"] = case["prefill_len"]
            else:
                payload = request(cfg, b, case)

            with db:
                attempt = db.execute(
                    """INSERT INTO attempts(session,backend,replicate,suite,item,request,state)
                       VALUES(?,?,?,?,?,?,'running')""",
                    (session, args.backend, replicate, case["suite"], case["id"], encode(payload))).lastrowid
            start = time.monotonic()
            raw = b""
            art_rel = None
            try:
                if case_mode == "loglikelihood":
                    ch_records = []
                    out_dir = (root / "artifacts" / args.backend / f"r{replicate}") if root else Path("traces") / args.backend
                    for j, ch in enumerate(case["choices"]):
                        ch_id = f"{case['id']}__c{j}"
                        positions = list(range(ch["continuation_start"] - 1, len(ch["ids"]) - 1))
                        ch_case = {
                            "id": ch_id,
                            "ids": ch["ids"],
                            "positions": positions,
                            "vocab_sha256": case["vocab_sha256"],
                        }
                        if args.traces:
                            ch_raw = (args.traces / key[1] / (ch_id + ".npz")).read_bytes()
                        else:
                            ch_payload = {
                                "suite": case["suite"],
                                "case_id": ch_id,
                                "ids": ch["ids"],
                                "positions": positions,
                                "vocab_sha256": case["vocab_sha256"],
                                "tensors": [],
                                "trace_dir": str(out_dir.resolve()),
                                "execution_mode": case.get("execution_mode", "prefill_batch"),
                            }
                            if "prefill_len" in case:
                                ch_payload["prefill_len"] = case["prefill_len"]
                            status, resp_raw = http(b, b.get("forced_tokens_path", "/eval/forced_tokens"),
                                                    cfg["runner"]["timeout_seconds"], ch_payload)
                            require(status == 200, f"HTTP {status}: {resp_raw.decode(errors='replace')}")
                            res = json.loads(resp_raw)
                            require(res.get("ok") and res.get("trace_path"),
                                    "Missing trace_path in /eval/forced_tokens response")
                            ch_raw = Path(res["trace_path"]).read_bytes()
                        arrs = arrays(ch_raw, ch_case, {"tensors": []})
                        sum_lp = float(arrs["target_logprobs"].sum(dtype=float))
                        len_norm = int(ch.get("byte_len") or ch.get("char_len") or len(positions))
                        ch_records.append({
                            "index": j,
                            "sum_logprob": sum_lp,
                            "norm_logprob": sum_lp / max(len_norm, 1),
                            "n_tokens": len(positions),
                            "len_norm": len_norm,
                        })
                    acc_scores = sorted((r["sum_logprob"], -r["index"]) for r in ch_records)[::-1]
                    norm_scores = sorted((r["norm_logprob"], -r["index"]) for r in ch_records)[::-1]
                    ll_obj = {
                        "mode": "loglikelihood",
                        "choices": ch_records,
                        "pred_acc": -acc_scores[0][1],
                        "pred_acc_norm": -norm_scores[0][1],
                        "margin_acc": acc_scores[0][0] - acc_scores[1][0],
                        "margin_acc_norm": norm_scores[0][0] - norm_scores[1][0],
                        "vocab_sha256": case["vocab_sha256"],
                    }
                    raw = encode(ll_obj).encode()
                elif args.traces:
                    raw = (args.traces / key[1] / (key[2] + ".npz")).read_bytes()
                    arrays(raw, case, suite_cfg)
                elif online_forced:
                    status, resp_raw = http(b, b.get("forced_tokens_path", "/eval/forced_tokens"),
                                            cfg["runner"]["timeout_seconds"], payload)
                    require(status == 200, f"HTTP {status}: {resp_raw.decode(errors='replace')}")
                    res = json.loads(resp_raw)
                    require(res.get("ok") and res.get("trace_path"), "Missing trace_path in /eval/forced_tokens response")
                    raw = Path(res["trace_path"]).read_bytes()
                    arrays(raw, case, suite_cfg)
                else:
                    _reset_backend_if_cold(cfg, b)
                    status, raw = http(b, urlsplit(b["url"]).path,
                                       cfg["runner"]["timeout_seconds"], payload)
                    require(status == 200, f"HTTP {status}")
                    result = json.loads(raw)
                    require(result.get("model", b["model_id"]) == b["model_id"], "Wrong response model")
                    require(isinstance(result["choices"][0]["message"]["content"], str),
                            "Missing text response")
                state, error = "ok", None
            except (Exception, KeyboardInterrupt) as exc:
                state = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
                error = f"{type(exc).__name__}: {exc}"
            elapsed = time.monotonic() - start
            checksum = hashlib.sha256(raw).hexdigest()
            stored_blob = raw
            if state == "ok" and use_external and case_mode == "forced_tokens":
                ext = f"artifacts/{args.backend}/r{replicate}/{case['suite']}/{case['id']}.npz"
                write_atomic_bytes(root / ext, raw)
                art_rel = ext
                stored_blob = b""
            with db:
                db.execute(
                    """UPDATE attempts SET state=?,elapsed=?,response=?,checksum=?,error=?,artifact_path=?
                       WHERE id=?""",
                    (state, elapsed, stored_blob, checksum, error, art_rel, attempt))
            print(*key, f"r{replicate}", state, f"{elapsed:.2f}s", flush=True)
            if state != "ok":
                raise ValueError(f"{error}. Check server state before resuming with --retry-failed")
