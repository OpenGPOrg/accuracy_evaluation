"""Sequential collector. SQLite commits are per attempt, including trace blobs."""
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
            metadata TEXT, identity TEXT);
        CREATE TABLE IF NOT EXISTS attempts(
            id INTEGER PRIMARY KEY, session INTEGER, backend TEXT, suite TEXT, item TEXT,
            started TEXT DEFAULT CURRENT_TIMESTAMP, request TEXT, state TEXT, elapsed REAL,
            response BLOB, checksum TEXT, error TEXT);
        CREATE UNIQUE INDEX IF NOT EXISTS accepted ON attempts(backend,suite,item)
            WHERE state='ok';
        CREATE INDEX IF NOT EXISTS history ON attempts(backend,suite,item,id);
    """)
    return db


def http(b, path, timeout, payload=None):
    url = urlsplit(b["url"])
    client = HTTPSConnection if url.scheme == "https" else HTTPConnection
    conn = client(url.hostname, url.port, timeout=timeout)
    headers = {"Content-Type": "application/json", "Connection": "close"}
    if "api_key_env" in b:
        token = os.getenv(b["api_key_env"])
        require(token, f"Missing environment variable {b['api_key_env']}")
        headers["Authorization"] = "Bearer " + token
    try:
        conn.request("POST" if payload else "GET", path,
                     encode(payload).encode() if payload else None, headers)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def preflight(cfg, b, online):
    metadata = {}
    if "evidence" in b:
        e = json.loads(Path(b["evidence"]).read_text())
        require(e["gguf_sha256"] == cfg["model"]["gguf_sha256"] and e["build"]
                and e.get("deployment") == b.get("deployment"), "Deployment evidence mismatch")
        metadata["evidence"] = e
    if online:
        if "deployment" in b and not b.get("evidence"):
            require(sum(peer["url"] == b["url"] for peer in cfg["backends"]) == 1,
                    "Shared distributed URL requires deployment evidence")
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
    return metadata


def request(cfg, b, case):
    gen = cfg["generation"]
    data = dict(gen, messages=case["messages"], model=b["model_id"],
                max_tokens=case.get("max_tokens", gen["max_tokens"]))
    if b["adapter"] == "llama_cpp":
        data["chat_template_kwargs"] = {"enable_thinking": cfg["model"]["thinking"]}
    else:
        data["enable_thinking"] = cfg["model"]["thinking"]
    return data


def verify(row):
    if row["state"] == "ok":
        require(hashlib.sha256(row["response"]).hexdigest() == row["checksum"],
                f"Corrupt response for {row['backend']}/{row['item']}")


def collect(db, cfg, cases, args):
    b = next((b for b in cfg["backends"] if b["name"] == args.backend), None)
    require(b, "Unknown backend")
    suites = {s["name"]: s for s in cfg["suites"]}
    mode = "forced_tokens" if args.traces else "generate"
    todo = [c for c in cases if suites[c["suite"]]["mode"] == mode]
    require(todo, "No matching cases. Use --traces DIR for forced_tokens suites.")
    with lock():
        with db:
            db.execute("UPDATE attempts SET state='interrupted' WHERE state='running'")
        pending = []
        for case in todo:
            key = (args.backend, case["suite"], case["id"])
            latest = db.execute(
                "SELECT * FROM attempts WHERE backend=? AND suite=? AND item=? ORDER BY id DESC LIMIT 1",
                key).fetchone()
            if latest:
                verify(latest)
                if latest["state"] == "ok":
                    continue
                require(args.retry_failed, f"{key} needs --retry-failed after verifying idle/reset")
                failures = db.execute(
                    "SELECT count(*) FROM attempts WHERE backend=? AND suite=? AND item=? AND state='failed'",
                    key).fetchone()[0]
                require(failures < cfg["runner"]["max_attempts"], f"Attempt limit reached for {key}")
            pending.append(case)
        if not pending:
            print("All selected cases already collected")
            return
        metadata = preflight(cfg, b, not args.traces)
        identity = digest([b, metadata.get("evidence")])
        with db:
            prev = db.execute("SELECT identity FROM sessions WHERE backend=?", (args.backend,)).fetchone()
            require(not prev or prev[0] == identity, "Backend evidence changed since previous session")
            session = db.execute("INSERT INTO sessions(backend,metadata,identity) VALUES(?,?,?)",
                                 (args.backend, encode(metadata), identity)).lastrowid
        if not b.get("evidence"):
            print("Warning: runtime GGUF and deployment settings are unverified.")
        for case in pending[:args.limit]:
            key = (args.backend, case["suite"], case["id"])
            payload = ({"ids": case["ids"], "positions": case["positions"]} if args.traces
                       else request(cfg, b, case))
            with db:
                attempt = db.execute("""INSERT INTO attempts(session,backend,suite,item,request,state)
                                        VALUES(?,?,?,?,?,'running')""",
                                     (session, *key, encode(payload))).lastrowid
            start = time.monotonic()
            raw = b""
            try:
                if args.traces:
                    raw = (args.traces / key[1] / (key[2] + ".npz")).read_bytes()
                    arrays(raw, case, suites[key[1]])
                else:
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
            with db:
                db.execute("""UPDATE attempts SET state=?,elapsed=?,response=?,checksum=?,error=?
                              WHERE id=?""", (state, elapsed, raw, hashlib.sha256(raw).hexdigest(),
                                              error, attempt))
            print(*key, state, f"{elapsed:.2f}s", flush=True)
            if state != "ok":
                raise ValueError(f"{error}. Check server state before resuming with --retry-failed")
