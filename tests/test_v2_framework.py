"""Unit tests for v2 evaluation framework: reproducibility, numerical metrics, statistics,
perplexity windowing, wire coverage, external artifact storage, and replicates."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from opengp_eval.__main__ import main
from opengp_eval.config import prepare
from opengp_eval.numerical import (
    compare_tensor_pair,
    compare_tokenization,
    find_first_divergence,
    merge_stage_npz_shards,
    merge_wire_logs,
)
from opengp_eval.perplexity import slice_token_windows, split_wikitext_documents
from opengp_eval.reproducibility import verify_runtime_manifest, verify_trace_provenance
from opengp_eval.statistics import (
    estimate_sample_size,
    holm_bonferroni,
    mcnemar_exact,
    non_inferiority_verdict,
    paired_bootstrap_ci,
    paired_proportion_score_ci,
)
from opengp_eval.wire import audit

BASE = Path(__file__).resolve().parents[1]


class TestNumericalMetrics(unittest.TestCase):
    def test_identical_and_perturbed_tensors(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(8, 64)).astype(np.float32)
        same = compare_tensor_pair(x, x, is_logits=True)
        self.assertAlmostEqual(same["mae"], 0.0)
        self.assertAlmostEqual(same["rmse"], 0.0)
        self.assertAlmostEqual(same["relative_l2"], 0.0)
        self.assertAlmostEqual(same["cosine"], 1.0)
        self.assertAlmostEqual(same["kl"], 0.0)
        self.assertAlmostEqual(same["js"], 0.0)
        self.assertEqual(same["top1"], 1.0)
        self.assertEqual(same["top5"], 1.0)
        self.assertEqual(same["top10"], 1.0)
        self.assertIsNone(same["ref_top2_margin_on_disagree"])

        y = x.copy()
        y[0] = -y[0]
        diff = compare_tensor_pair(x, y, is_logits=True)
        self.assertGreater(diff["kl"], 0.0)
        self.assertGreater(diff["js"], 0.0)
        self.assertLessEqual(diff["js"], np.log(2.0) + 1e-9)
        self.assertLess(diff["top1"], 1.0)
        self.assertGreater(diff["relative_l2"], 0.0)
        self.assertIsNotNone(diff["ref_top2_margin_on_disagree"])

    def test_first_divergence_order(self):
        metrics = {
            "logits": {"relative_l2": 0.2, "cosine": 0.95, "kl": 0.5},
            "block_14": {"relative_l2": 0.05, "cosine": 0.99, "kl": 0.0},
            "block_2": {"relative_l2": 1e-4, "cosine": 0.99999},
            "embedding": {"relative_l2": 0.0, "cosine": 1.0},
            "final_norm": {"relative_l2": 0.1, "cosine": 0.98},
        }
        div = find_first_divergence(metrics, max_rel_l2=0.01, min_cosine=0.999, max_kl=0.01)
        self.assertEqual(div["tensor"], "block_14")

    def test_tokenization_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            ref = p / "ref.jsonl"
            cand = p / "cand.jsonl"
            vh = "a" * 64
            ref.write_text(
                json.dumps({"id": "c1", "vocab_sha256": vh, "rendered_prompt": "hi", "token_ids": [1, 2, 3]}) + "\n" +
                json.dumps({"id": "c2", "vocab_sha256": vh, "rendered_prompt": "yo", "token_ids": [4, 5]}) + "\n"
            )
            cand.write_text(
                json.dumps({"id": "c1", "vocab_sha256": vh, "rendered_prompt": "hi", "token_ids": [1, 2, 3]}) + "\n" +
                json.dumps({"id": "c2", "vocab_sha256": vh, "rendered_prompt": "yo", "token_ids": [4, 9]}) + "\n"
            )
            res = compare_tokenization(ref, cand)
            self.assertTrue(res["vocab_sha256_match"])
            self.assertEqual(res["token_agreement"], 0.5)
            self.assertEqual(res["mismatches"][0]["first_diff_index"], 1)


class TestStatistics(unittest.TestCase):
    def test_mcnemar_exact(self):
        self.assertEqual(mcnemar_exact(0, 0)["p_two_sided"], 1.0)
        # 0 gains, 10 losses => exact two-sided p = 2 * (0.5^10) = 2/1024
        res = mcnemar_exact(0, 10)
        self.assertAlmostEqual(res["p_two_sided"], 2.0 / 1024.0, places=9)
        self.assertAlmostEqual(res["p_one_sided_regression"], 1.0 / 1024.0, places=9)

    def test_sparse_zero_discordance_score_ci(self):
        lo, hi = paired_proportion_score_ci(both_ok=400, gains=0, losses=0, both_wrong=100, one_sided_alpha=0.05)
        self.assertLess(lo, 0.0)
        self.assertGreater(hi, 0.0)
        # For N=500, z=1.645, zero-discordance bound ~ +/- z^2/N = +/- 0.54 pp
        self.assertAlmostEqual(abs(lo), abs(hi), places=2)
        self.assertLess(abs(lo), 1.0)

    def test_holm_bonferroni_and_verdicts(self):
        adj = holm_bonferroni([0.01, 0.04, 0.03])
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertAlmostEqual(adj[2], 0.06)
        self.assertAlmostEqual(adj[1], 0.06)
        self.assertEqual(non_inferiority_verdict(100, 100, -0.2, 0.3, 0.5, False), "PASS")
        self.assertEqual(non_inferiority_verdict(100, 100, -1.2, -0.6, 0.5, False), "FAIL")
        self.assertEqual(non_inferiority_verdict(100, 100, -0.7, 0.1, 0.5, False), "INCONCLUSIVE")
        self.assertEqual(non_inferiority_verdict(100, 100, -0.2, 0.3, 0.5, False, ["bad hash"]), "INVALID")
        self.assertEqual(non_inferiority_verdict(20, 20, -0.1, 0.1, 0.5, False, min_samples=30), "INCONCLUSIVE")

    def test_clustered_bootstrap_and_sample_size(self):
        vals = [(0.01, 100), (0.02, 100), (0.015, 100), (0.012, 100)]
        lo, hi = paired_bootstrap_ci(vals, replicates=500, seed=42, trace=True, clusters=["d1", "d1", "d2", "d2"])
        self.assertLessEqual(lo, hi)
        est = estimate_sample_size(discordance_rate=0.02, margin_pp=0.5, power=0.80, alpha=0.05)
        self.assertGreaterEqual(est["recommended_n"], 400)


class TestPerplexityWindowing(unittest.TestCase):
    def test_no_double_scored_tokens(self):
        toks = list(range(1000))
        wins = slice_token_windows(toks, context_tokens=256, stride=128, doc_id="d0", vocab_sha256="c" * 64)
        # Reconstruct exact global target indices scored across all windows
        scored_targets = []
        start = 0
        for w in wins:
            # Find where this window starts in toks
            start = w["ids"][0]
            for p in w["positions"]:
                scored_targets.append(start + p + 1)
        # Every target token 1..999 must be scored EXACTLY once!
        self.assertEqual(scored_targets, list(range(1, 1000)))

    def test_wikitext_document_split(self):
        raw = " = Title A = \nhello world\n = Title B = \nsecond doc\n"
        docs = split_wikitext_documents(raw)
        self.assertEqual(len(docs), 2)
        self.assertIn("Title A", docs[0])
        self.assertIn("Title B", docs[1])


class TestWireMergeAndCoverage(unittest.TestCase):
    def test_merge_wire_and_expected_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            h_wire = p / "head_wire"
            w_wire = p / "worker_wire"
            (h_wire / "send").mkdir(parents=True)
            (w_wire / "recv").mkdir(parents=True)
            (h_wire / "send/p0.bin").write_bytes(b"hello world" * 100)
            (w_wire / "recv/p0.bin").write_bytes(b"hello world" * 100)
            (h_wire / "send_packets.jsonl").write_text(json.dumps({
                "case": "doc1", "edge": "n0-n1-L14-T1", "step": 0, "seq": 0,
                "original": "send/p0.bin", "payload_bytes": 250, "codec": "split_zstd",
            }) + "\n")
            (w_wire / "recv_packets.jsonl").write_text(json.dumps({
                "case": "doc1", "edge": "n0-n1-L14-T1", "step": 0, "seq": 0,
                "restored": "recv/p0.bin", "payload_bytes": 250, "codec": "split_zstd",
            }) + "\n")

            out_jsonl = p / "packets.jsonl"
            m = merge_wire_logs([h_wire, w_wire], out_jsonl)
            self.assertEqual(m["matched_packets"], 1)
            with redirect_stdout(io.StringIO()):
                summary = audit(out_jsonl, expected_packets=1)
                self.assertEqual(summary["mismatches"], 0)
                with self.assertRaisesRegex(ValueError, "Incomplete packet coverage"):
                    audit(out_jsonl, expected_packets=2)

    def test_merge_stage_npz_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            head = p / "head.npz"
            w1 = p / "w1.npz"
            out = p / "merged.npz"
            np.savez(head, ids=np.array([1, 2, 3, 4], dtype=np.int32),
                     positions=np.array([0, 2], dtype=np.int32),
                     vocab_sha256=np.array("a" * 64),
                     target_logprobs=np.array([-1.0, -2.0]),
                     block_0=np.ones((2, 4), dtype=np.float32))
            np.savez(w1, pos_ids=np.array([0, 1, 2, 3], dtype=np.int32),
                     block_14=np.arange(16, dtype=np.float32).reshape(4, 4))
            merge_stage_npz_shards(head, [w1], out)
            with np.load(out, allow_pickle=False) as d:
                self.assertIn("block_14", d.files)
                self.assertEqual(d["block_14"].shape, (2, 4))
                np.testing.assert_array_equal(d["block_14"][0], np.arange(4, dtype=np.float32))
                np.testing.assert_array_equal(d["block_14"][1], np.arange(8, 12, dtype=np.float32))


class TestReproducibilityAndColdCache(unittest.TestCase):
    def test_runtime_manifest_and_trace_provenance(self):
        cfg = {
            "model": {"gguf_sha256": "a" * 64, "context_tokens": 4096, "kv_dtype": "fp16"},
            "runner": {"cache_policy": "cold"},
        }
        backend = {
            "name": "dist",
            "deployment": {"stages": 2, "lm_head": "head", "wire": "fp16", "final": "fp32", "codec": "zstd"},
        }
        manifest = {
            "gguf_sha256": "a" * 64,
            "mode": "distributed",
            "inference": {"ctx_size": 4096, "kv_precision": "f16"},
            "deployment": {"stages": 2, "lm_head": "head", "wire": "fp16", "final": "fp32", "codec": "split_zstd"},
        }
        verify_runtime_manifest(cfg, backend, manifest)
        bad = dict(manifest, gguf_sha256="b" * 64)
        with self.assertRaisesRegex(ValueError, "GGUF SHA256 mismatch"):
            verify_runtime_manifest(cfg, backend, bad)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "trace_manifest.json").write_text(json.dumps({
                "gguf_sha256": "a" * 64, "ctx_size": 4096, "kv_dtype": "f16", "argmax_mismatches": 0
            }))
            verify_trace_provenance(td, cfg, backend)
            (td / "trace_manifest.json").write_text(json.dumps({
                "gguf_sha256": "a" * 64, "argmax_mismatches": 2
            }))
            with self.assertRaisesRegex(ValueError, "argmax mismatches"):
                verify_trace_provenance(td, cfg, backend)

    def test_cold_cache_reset_replicates_and_external_artifacts(self):
        class ColdFixture:
            def __init__(self):
                self.calls = []
                self.answers = ["42", "Paris", "42", "Paris"]

            def request(self, method, path, body, headers):
                self.calls.append((method, path, body))
                self.status = 200
                if path == "/health":
                    self.data = {"status": "ok", "model": "qwen25", "ctx_size": 4096}
                elif path == "/v1/models":
                    self.data = {"data": [{"id": "qwen25"}]}
                elif path == "/eval/manifest":
                    self.data = {
                        "gguf_sha256": "a" * 64,
                        "mode": "single_node",
                        "engine_commit": "abc123",
                        "inference": {"ctx_size": 4096, "kv_precision": "f16", "prefix_cache_enabled": False},
                    }
                elif path == "/eval/reset":
                    self.data = {"status": "reset", "kv_n_past": 0}
                elif path == "/v1/chat/completions":
                    self.data = {"choices": [{"message": {"content": self.answers.pop(0)}, "finish_reason": "stop"}]}
                else:
                    self.status = 404
                    self.data = {"error": "not found"}

            def getresponse(self):
                return self

            def read(self):
                return json.dumps(self.data).encode()

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = yaml.safe_load((BASE / "experiment.example.yaml").read_text())
            cfg["version"] = 2
            cfg["backends"] = cfg["backends"][:2]
            cfg["comparisons"] = []
            cfg["model"].pop("gguf")
            cfg["model"]["gguf_sha256"] = "a" * 64
            cfg["runner"]["cache_policy"] = "cold"
            cfg["runner"]["artifact_storage"] = "external"
            cfg["suites"][0]["source"] = "items.jsonl"
            (root / "items.jsonl").write_text("\n".join((BASE / "cases/smoke.jsonl").read_text().splitlines()[:2]))
            cfg_path = root / "exp.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg))
            dest = prepare(cfg_path)

            fx = ColdFixture()
            with patch("opengp_eval.runner.HTTPConnection", return_value=fx):
                for rep in (0, 1):
                    out = io.StringIO()
                    with redirect_stdout(out), redirect_stderr(out):
                        rc = main(["run", str(dest), "--backend", "opengp-single-node", "--replicate", str(rep)])
                    self.assertEqual(rc, 0, out.getvalue())
            # Cold policy must call POST /eval/reset before each of the 4 cases
            resets = [c for c in fx.calls if c[1] == "/eval/reset"]
            self.assertEqual(len(resets), 4)
            # /eval/manifest must have been probed once per replicate session
            manifests = [c for c in fx.calls if c[1] == "/eval/manifest"]
            self.assertEqual(len(manifests), 2)
