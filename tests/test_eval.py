from contextlib import closing, redirect_stdout, redirect_stderr
import csv
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from opengp_eval.__main__ import main
from opengp_eval.config import prepare, load
from opengp_eval.runner import lock
from opengp_eval.report import parse
from opengp_eval.trace import arrays, compare

BASE = Path(__file__).resolve().parents[1]


class Fixture:
    """HTTP connection double. No listeners or model required."""
    def __init__(self):
        self.calls = []
        self.answers = []
        self.model = "qwen25"
        self.health = {"status": "ok", "model": self.model, "ctx_size": 4096}

    def request(self, method, path, body, headers):
        self.calls.append((method, path, body, headers))
        self.status = 200
        if path == "/health":
            self.data = self.health
        elif path == "/v1/models":
            self.data = {"data": [{"id": self.model}]}
        elif path == "/v1/chat/completions":
            ans = self.answers.pop(0)
            if isinstance(ans, BaseException):
                raise ans
            if isinstance(ans, int):
                self.status = ans
            self.data = {"choices": [{"message": {"content": ans}, "finish_reason": "stop"}]}
        else:
            raise AssertionError(path)

    def getresponse(self):
        return self

    def read(self):
        return json.dumps(self.data).encode()

    def close(self):
        pass


class Evaluation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = yaml.safe_load((BASE / "experiment.example.yaml").read_text())
        self.cfg["backends"] = self.cfg["backends"][:2]
        self.cfg["comparisons"] = []
        self.cfg["model"].pop("gguf")
        self.cfg["model"]["gguf_sha256"] = "a"*64
        self.cfg["suites"][0]["source"] = "items.jsonl"
        self.items = self.root / "items.jsonl"
        self.items.write_text("\n".join((BASE / "cases/smoke.jsonl").read_text().splitlines()[:2]))
        self.config = self.root / "test.yaml"
        self.dest = self.root / "runs/qwen25-pilot"
        self.server = Fixture()
        self.conn = patch("opengp_eval.runner.HTTPConnection", return_value=self.server)
        self.conn.start()
        self.addCleanup(self.conn.stop)

    def freeze(self):
        self.config.write_text(yaml.safe_dump(self.cfg))
        return prepare(self.config)

    def cli(self, command, *args, fail=False):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            status = main([command, str(self.dest), *args])
        self.assertEqual(status, int(fail), out.getvalue())
        return out.getvalue()

    def test_switch_resume_report(self):
        self.freeze()
        self.server.answers = ["42", "41", "Paris", "London"]
        self.cli("run", "--backend", "llama-cpp", "--limit", "1")
        prompt = json.loads(self.server.calls[-1][2])
        self.assertNotIn("expected", prompt)
        self.assertEqual(prompt["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(prompt["max_tokens"], 16)
        self.cli("run", "--backend", "opengp-single-node")
        self.assertFalse(json.loads(self.server.calls[-1][2])["enable_thinking"])
        self.cli("report", fail=True)
        self.cli("report", "--partial")
        self.cli("resume", "--backend", "llama-cpp")
        count = len(self.server.calls)
        self.cli("resume", "--backend", "llama-cpp")
        self.cli("report")
        self.assertEqual(len(self.server.calls), count)
        output = self.dest / "reports/_all"
        stats = json.loads((output / "summary.json").read_text())["comparisons"][0]
        self.assertEqual((stats["losses"], stats["gains"], stats["delta_pp"]), (1, 1, 0))
        with (output / "cases.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 2)

    def test_interrupt_and_retry(self):
        self.freeze()
        self.server.answers = ["42", KeyboardInterrupt(), "Paris"]
        self.cli("run", "--backend", "llama-cpp", fail=True)
        self.assertIn("interrupted", self.cli("status"))
        self.cli("resume", "--backend", "llama-cpp", fail=True)
        self.cli("resume", "--backend", "llama-cpp", "--retry-failed")
        self.assertIn("2 ok", self.cli("status"))
        with closing(sqlite3.connect(self.dest / "state.sqlite")) as db, db:
            db.execute("UPDATE attempts SET response=x'00' WHERE state='ok'")
        self.assertIn("Corrupt", self.cli("resume", "--backend", "llama-cpp", fail=True))

    def test_failure_limit_and_lock(self):
        self.freeze()
        self.server.answers = [503, TimeoutError()]
        with lock():
            self.cli("run", "--backend", "llama-cpp", fail=True)
        self.assertFalse(self.server.calls)
        for _ in range(2):
            self.cli("run", "--backend", "llama-cpp", "--retry-failed", fail=True)
        self.assertIn("limit", self.cli("resume", "--backend", "llama-cpp", "--retry-failed", fail=True))

    def test_wrong_model_and_mode(self):
        self.freeze()
        self.server.model = "other"
        self.cli("run", "--backend", "llama-cpp", fail=True)
        self.server.model = "qwen25"
        self.server.health["mode"] = "distributed"
        self.cli("run", "--backend", "opengp-single-node", fail=True)
        self.assertFalse(any(c[0] == "POST" for c in self.server.calls))

    def test_evidence(self):
        b = self.cfg["backends"][1]
        b["evidence"] = "deployment.json"
        b["deployment"] = dict(stages=2, wire="fp32", final="fp32", codec="raw", lm_head="head")
        self.server.health["mode"] = "distributed"
        self.freeze()
        path = self.root / b["evidence"]
        evidence = dict(build="v1", gguf_sha256="a"*64, deployment=b["deployment"])
        path.write_text(json.dumps(dict(evidence, deployment={})))
        self.cli("run", "--backend", b["name"], fail=True)
        path.write_text(json.dumps(evidence))
        self.server.answers = ["42"]
        self.cli("run", "--backend", b["name"], "--limit", "1")
        path.write_text(json.dumps(dict(evidence, build="v2")))
        self.assertIn("changed", self.cli("resume", "--backend", b["name"], fail=True))

    def test_freeze(self):
        self.assertEqual(self.freeze(), self.freeze())
        self.cfg["generation"]["max_tokens"] = 99
        with self.assertRaises(ValueError):
            self.freeze()
        (self.dest / "cases.jsonl").write_text("{}\n")
        with self.assertRaises(ValueError):
            load(self.dest)
        self.config.write_text("version: 1\nversion: 1")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prepare(self.config)

    def test_scoring(self):
        self.assertEqual(parse("work\n#### 1,234.0", "number"), 1234)
        self.assertIsNone(parse("A or B", "choice"))
        self.assertIsNone(parse("12,34", "number"))
        self.assertEqual(parse(" b ", "choice"), "B")

    def test_trace(self):
        suite = dict(name="parity", mode="forced_tokens", source="items.jsonl", tensors=["logits"])
        self.cfg["suites"] = [suite]
        case = dict(id="doc", ids=[0,1,0], positions=[0,1], vocab_sha256="b"*64)
        self.items.write_text(json.dumps(case))
        self.freeze()
        folder = self.root / "parity"
        folder.mkdir()
        path = folder / "doc.npz"
        for backend, logits in zip(self.cfg["backends"], ([[0.,2.],[2.,0.]], [[2.,0.],[2.,0.]])):
            np.savez(path, **case, logits=logits)
            self.cli("run", "--backend", backend["name"], "--traces", str(self.root))
        self.cli("report")
        self.assertFalse(self.server.calls)
        stats = json.loads((self.dest / "reports/_all/summary.json").read_text())["comparisons"][0]
        self.assertAlmostEqual(stats["relative_ppl_increase"], np.expm1(1.))
        self.assertEqual(stats["tensor_case_means"]["logits"]["top1"], .5)
        a = arrays(path.read_bytes(), case, suite)
        self.assertEqual(compare(a, a, suite)["logits"]["kl"], 0)
        for change in (dict(positions=[1,0]), dict(vocab_sha256="f"*64),
                       dict(logits=[[np.nan,0.],[1.,0.]])):
            np.savez(path, **(dict(case, logits=logits) | change))
            with self.assertRaises(ValueError):
                arrays(path.read_bytes(), case, suite)

    def test_wire_audit(self):
        from opengp_eval.wire import audit
        path = self.root / "packets.jsonl"
        row = dict(case="a", edge="0-1", step=0, original="input", restored="output",
                   payload_bytes=3, codec="zstd")
        path.write_text(json.dumps(row))
        (self.root / "input").write_bytes(b"abcd")
        (self.root / "output").write_bytes(b"abcd")
        with redirect_stdout(io.StringIO()):
            audit(path)
            (self.root / "output").write_bytes(b"abce")
            with self.assertRaisesRegex(ValueError, "changed bytes"):
                audit(path)
            path.write_text(json.dumps(row)+"\n"+json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                audit(path)


class HttpProtocol(unittest.TestCase):
    def test_http_framing(self):
        from unittest.mock import MagicMock
        from opengp_eval.runner import http
        backend = dict(url="http://localhost:8080/prefix/v1/chat/completions")
        client = MagicMock()
        with patch("socket.create_connection", return_value=client):
            client.makefile.return_value = io.BytesIO(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
            result = http(backend, "/prefix/v1/chat/completions", 3, {"prompt": "café"})
            self.assertEqual(result, (200, b"{}"))
            wire = b"".join(call.args[0] for call in client.sendall.call_args_list)
            self.assertIn(b"POST /prefix/v1/chat/completions HTTP/1.1", wire)
            self.assertIn("café".encode(), wire)
