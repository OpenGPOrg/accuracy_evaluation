"""Unit tests for Phase 5 (loglikelihood / lm-eval bridge) & Phase 6 (compression replay / plots)."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from opengp_eval.config import load, prepare
from opengp_eval.lm_harness import build_loglikelihood_case, expand_loglikelihood_jsonl
from opengp_eval.replay import apply_codec, replay_directory
from opengp_eval.report import report
from opengp_eval.runner import collect, connect


VOCAB_SHA = "a" * 64
GGUF_SHA = "b" * 64


def _write_choice_npz(path: Path, ids: list[int], cont_start: int, lps: list[float]):
    path.parent.mkdir(parents=True, exist_ok=True)
    pos = list(range(cont_start - 1, len(ids) - 1))
    np.savez(
        path,
        ids=np.asarray(ids, dtype=np.int32),
        positions=np.asarray(pos, dtype=np.int32),
        vocab_sha256=np.asarray(VOCAB_SHA),
        target_logprobs=np.asarray(lps, dtype=np.float64),
    )


class Phase5LoglikelihoodTests(unittest.TestCase):
    def test_build_loglikelihood_case_prefix_and_truncation(self):
        case = build_loglikelihood_case(
            "hs_0",
            "The sky is",
            ["blue", "very green"],
            0,
            [1, 2, 3],
            [[1, 2, 3, 10], [1, 2, 3, 20, 21]],
            VOCAB_SHA,
            group="hellaswag",
        )
        self.assertEqual(case["choices"][0]["continuation_start"], 3)
        self.assertEqual(case["choices"][1]["continuation_start"], 3)
        self.assertEqual(case["choices"][1]["char_len"], len("very green"))

        trunc = build_loglikelihood_case(
            "hs_1",
            "ctx",
            ["a", "b"],
            1,
            [1, 2, 3, 4],
            [[1, 2, 3, 4, 5], [1, 2, 3, 4, 6]],
            VOCAB_SHA,
            max_context=3,
        )
        self.assertEqual(trunc["choices"][0]["ids"], [3, 4, 5])
        self.assertEqual(trunc["choices"][0]["continuation_start"], 2)

    def test_loglikelihood_prepare_collect_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [
                {
                    "id": "q1",
                    "group": "arc_easy",
                    "stratum": "science",
                    "choices": [
                        {"ids": [1, 2, 10, 11], "continuation_start": 2, "char_len": 10},
                        {"ids": [1, 2, 20], "continuation_start": 2, "char_len": 2},
                    ],
                    "gold_index": 0,
                    "vocab_sha256": VOCAB_SHA,
                },
                {
                    "id": "q2",
                    "group": "arc_easy",
                    "stratum": "science",
                    "choices": [
                        {"ids": [3, 4, 30], "continuation_start": 2, "char_len": 4},
                        {"ids": [3, 4, 40], "continuation_start": 2, "char_len": 4},
                    ],
                    "gold_index": 1,
                    "vocab_sha256": VOCAB_SHA,
                },
            ]
            cases_file = root / "ll.jsonl"
            cases_file.write_text("".join(json.dumps(c) + "\n" for c in cases))

            cfg_dict = {
                "version": 2,
                "experiment": "ll-test",
                "reference": "ref",
                "model": {
                    "context_tokens": 64,
                    "kv_dtype": "f16",
                    "thinking": False,
                    "gguf_sha256": GGUF_SHA,
                },
                "generation": {
                    "temperature": 0, "top_p": 1.0, "top_k": 1, "min_p": 0.0,
                    "repeat_penalty": 1.0, "seed": 42, "max_tokens": 16, "stream": False,
                },
                "runner": {
                    "output_dir": "runs", "concurrency": 1, "timeout_seconds": 30,
                    "max_attempts": 2, "cache_policy": "cold",
                },
                "suites": [
                    {"name": "arc", "source": "ll.jsonl", "mode": "loglikelihood", "metric": "acc_norm"},
                ],
                "backends": [
                    {"name": "ref", "adapter": "llama_cpp", "url": "http://127.0.0.1:1/v1/chat/completions", "model_id": "m"},
                    {"name": "cand", "adapter": "opengp", "url": "http://127.0.0.1:2/v1/chat/completions", "model_id": "m"},
                ],
                "decision": {"bootstrap_replicates": 200, "seed": 7, "max_accuracy_drop_pp": 2.0, "min_samples": 1},
            }
            cfg_path = root / "exp.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg_dict))

            run_dir = prepare(cfg_path)
            cfg, frozen = load(run_dir)

            # For q1: choice 0 has sum=-1.5, norm=-0.15; choice 1 has sum=-1.0, norm=-0.50.
            # So acc picks 1 (wrong), acc_norm picks 0 (gold/correct)!
            t_ref = root / "traces_ref"
            t_cand = root / "traces_cand"
            _write_choice_npz(t_ref / "arc" / "q1__c0.npz", [1, 2, 10, 11], 2, [-0.7, -0.8])
            _write_choice_npz(t_ref / "arc" / "q1__c1.npz", [1, 2, 20], 2, [-1.0])
            _write_choice_npz(t_ref / "arc" / "q2__c0.npz", [3, 4, 30], 2, [-2.0])
            _write_choice_npz(t_ref / "arc" / "q2__c1.npz", [3, 4, 40], 2, [-0.5])

            _write_choice_npz(t_cand / "arc" / "q1__c0.npz", [1, 2, 10, 11], 2, [-0.75, -0.8])
            _write_choice_npz(t_cand / "arc" / "q1__c1.npz", [1, 2, 20], 2, [-1.0])
            _write_choice_npz(t_cand / "arc" / "q2__c0.npz", [3, 4, 30], 2, [-0.2])
            _write_choice_npz(t_cand / "arc" / "q2__c1.npz", [3, 4, 40], 2, [-0.9])

            with closing(connect(run_dir)) as db:
                collect(db, cfg, frozen, argparse.Namespace(
                    backend="ref", traces=t_ref, online_forced=False, limit=None, retry_failed=False, replicate=0,
                ), root=run_dir)
                collect(db, cfg, frozen, argparse.Namespace(
                    backend="cand", traces=t_cand, online_forced=False, limit=None, retry_failed=False, replicate=0,
                ), root=run_dir)
                report(run_dir, db, cfg, frozen, argparse.Namespace(
                    command="report", suite=None, partial=False, replicate=0, plots=False,
                ))

            summary = json.loads((run_dir / "reports" / "_all" / "summary.json").read_text())
            comp = summary["comparisons"][0]
            self.assertEqual(comp["left_accuracy"], 1.0)
            self.assertEqual(comp["right_accuracy"], 0.5)
            self.assertEqual(comp["gains"], 0)
            self.assertEqual(comp["losses"], 1)
            self.assertIn("p_holm_adjusted", comp["mcnemar"])
            md = (run_dir / "reports" / "_all" / "report.md").read_text()
            self.assertIn("Unified Evaluation Matrix", md)

    def test_loglikelihood_rejects_bad_continuation_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = {
                "id": "bad1",
                "choices": [
                    {"ids": [1, 2, 3], "continuation_start": 0},
                    {"ids": [1, 2, 4], "continuation_start": 2},
                ],
                "gold_index": 0,
                "vocab_sha256": VOCAB_SHA,
            }
            (root / "bad.jsonl").write_text(json.dumps(bad) + "\n")
            cfg_path = root / "exp.yaml"
            cfg_path.write_text(yaml.safe_dump({
                "version": 2, "experiment": "bad-ll", "reference": "a",
                "model": {"context_tokens": 16, "kv_dtype": "f16", "thinking": False, "gguf_sha256": GGUF_SHA},
                "generation": {"temperature": 0, "top_p": 1.0, "top_k": 1, "min_p": 0.0,
                               "repeat_penalty": 1.0, "seed": 1, "max_tokens": 4, "stream": False},
                "runner": {"output_dir": "runs", "concurrency": 1, "timeout_seconds": 10,
                           "max_attempts": 1, "cache_policy": "cold"},
                "suites": [{"name": "s", "source": "bad.jsonl", "mode": "loglikelihood"}],
                "backends": [
                    {"name": "a", "adapter": "llama_cpp", "url": "http://127.0.0.1:1/v1", "model_id": "m"},
                    {"name": "b", "adapter": "opengp", "url": "http://127.0.0.1:2/v1", "model_id": "m"},
                ],
            }))
            with self.assertRaises(ValueError):
                prepare(cfg_path)

    def test_expand_loglikelihood_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "ll.jsonl"
            out = root / "flat.jsonl"
            inp.write_text(json.dumps({
                "id": "q1",
                "choices": [
                    {"ids": [1, 2, 10, 11], "continuation_start": 2},
                    {"ids": [1, 2, 20], "continuation_start": 2},
                ],
                "gold_index": 0,
                "vocab_sha256": VOCAB_SHA,
            }) + "\n")
            res = expand_loglikelihood_jsonl(inp, out)
            self.assertEqual(res["cases"], 1)
            self.assertEqual(res["choice_rows"], 2)
            rows = [json.loads(l) for l in out.read_text().splitlines()]
            self.assertEqual(rows[0]["id"], "q1__c0")
            self.assertEqual(rows[0]["positions"], [1, 2])
            self.assertEqual(rows[1]["id"], "q1__c1")
            self.assertEqual(rows[1]["positions"], [1])


class Phase6ReplayTests(unittest.TestCase):
    def test_codecs_and_outlier_preservation(self):
        rng = np.random.default_rng(123)
        x = rng.normal(0.0, 0.5, size=(16, 128)).astype(np.float32)
        # Inject strong outlier channels
        x[:, 7] *= 80.0
        x[:, 42] *= -60.0

        r_lossless = apply_codec(x, "split_zstd_fp32")
        self.assertEqual(r_lossless["metrics"]["max_abs"], 0.0)
        self.assertAlmostEqual(r_lossless["metrics"]["cosine"], 1.0, places=6)

        r_fp16 = apply_codec(x, "fp16")
        r_i8 = apply_codec(x, "int8_per_token")
        r_i8_g64 = apply_codec(x, "int8_per_group_g64")
        r_i4_g32 = apply_codec(x, "int4_per_group_g32")
        r_out = apply_codec(x, "outlier_aware_int8_p5")

        self.assertGreater(r_i4_g32["compression_ratio"], r_i8["compression_ratio"])
        self.assertGreater(r_i8["compression_ratio"], r_fp16["compression_ratio"])
        # Outlier-aware FP16+INT8 should drastically beat plain per-token INT8 on outlier channels
        self.assertLess(r_out["outlier_p99_mae"], r_i8["outlier_p99_mae"])
        self.assertLess(r_i8_g64["metrics"]["rmse"], r_i8["metrics"]["rmse"])

    def test_replay_directory_and_dump(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tdir = root / "traces"
            tdir.mkdir()
            rng = np.random.default_rng(0)
            np.savez(
                tdir / "case1.npz",
                ids=np.arange(4, dtype=np.int32),
                positions=np.arange(4, dtype=np.int32),
                vocab_sha256=np.asarray(VOCAB_SHA),
                target_logprobs=np.zeros(4, dtype=np.float64),
                block_0=rng.normal(size=(4, 64)).astype(np.float32),
            )
            out_json = root / "replay.json"
            dump_dir = root / "dumped"
            res = replay_directory(
                tdir,
                tensors=["block_0"],
                codecs=["fp16", "split_zstd_fp32", "int4_per_group_g32"],
                out_json=out_json,
                dump_dir=dump_dir,
            )
            self.assertTrue(out_json.is_file())
            self.assertEqual(res["n_records"], 3)
            self.assertTrue((dump_dir / "fp16" / "case1__block_0.npy").is_file())
            loaded = np.load(dump_dir / "split_zstd_fp32" / "case1__block_0.npy", allow_pickle=False)
            self.assertEqual(loaded.shape, (4, 64))


if __name__ == "__main__":
    unittest.main()
