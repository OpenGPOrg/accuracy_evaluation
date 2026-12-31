import argparse
from contextlib import closing
import http.client
import json
from pathlib import Path
import sqlite3
import sys

import yaml

from .config import load, prepare, require
from .runner import collect, connect


def main(argv=None):
    parser = argparse.ArgumentParser(prog="opengp-eval")
    sub = parser.add_subparsers(dest="command", required=True)

    wire = sub.add_parser("audit-wire", help="compare captured pre-codec and restored wire bytes")
    wire.add_argument("packets", type=Path)
    wire.add_argument("--expected-packets", type=int, default=None)

    prep = sub.add_parser("prepare", help="freeze a YAML experiment and its cases")
    prep.add_argument("config", type=Path)
    prep.add_argument("--suite")

    for command in ("run", "resume", "status", "report"):
        p = sub.add_parser(command)
        p.add_argument("experiment", type=Path, help="run directory or name under ./runs")
        p.add_argument("--suite")
        p.add_argument("--replicate", type=int, default=0, help="replicate ID for repeated-run baselines")
        if command in ("run", "resume"):
            p.add_argument("--backend", required=True)
            p.add_argument("--limit", type=int)
            p.add_argument("--retry-failed", action="store_true")
            p.add_argument("--traces", type=Path, help="import NPZ files instead of calling HTTP")
            p.add_argument("--online-forced", action="store_true",
                           help="collect forced_tokens suite online via OpenGP POST /eval/forced_tokens")
        if command == "report":
            p.add_argument("--partial", action="store_true")
            p.add_argument("--plots", action="store_true", help="generate matplotlib plots into reports/.../plots/")
            p.add_argument("--replay-json", type=Path, default=None, help="optional replay-compression JSON for Pareto plot")
            p.add_argument("--partition-cuts", default=None, help="comma-separated layer indices to mark on divergence plot")

    tok = sub.add_parser("compare-tokenization", help="compare native rendered prompts & token IDs")
    tok.add_argument("reference", type=Path)
    tok.add_argument("candidate", type=Path)

    mw = sub.add_parser("merge-wire", help="join distributed send/recv wire logs into packets.jsonl")
    mw.add_argument("--wire-dirs", type=Path, nargs="+", required=True)
    mw.add_argument("--out", type=Path, required=True)

    mt = sub.add_parser("merge-traces", help="merge distributed worker stage NPZ shards into a head NPZ")
    mt.add_argument("--head", type=Path, required=True)
    mt.add_argument("--workers", type=Path, nargs="+", required=True)
    mt.add_argument("--out", type=Path, required=True)

    dl = sub.add_parser("download-dataset", help="download a standard corpus once into datasets/")
    dl.add_argument("dataset", help="dataset name (e.g. wikitext2-test, wikitext2-valid)")
    dl.add_argument("--dest", type=Path, default=Path("datasets"))

    pc = sub.add_parser("prepare-corpus", help="tokenize a corpus once and freeze forced_tokens JSONL")
    pc.add_argument("text", type=Path)
    pc.add_argument("--out", type=Path, required=True)
    pc.add_argument("--exporter", type=Path, required=True, help="path to llama_eval_exporter")
    pc.add_argument("--model", type=Path, required=True, help="path to GGUF model")
    pc.add_argument("--ctx-size", type=int, default=512)
    pc.add_argument("--stride", type=int, default=256)
    pc.add_argument("--no-bos", action="store_true")
    pc.add_argument("--max-docs", type=int, default=None)
    pc.add_argument("--max-windows", type=int, default=None)
    pc.add_argument("--concat-stream", action="store_true")

    vp = sub.add_parser("validate-ppl", help="run unmodified llama-perplexity as independent PPL check")
    vp.add_argument("--llama-ppl", type=Path, required=True)
    vp.add_argument("--model", type=Path, required=True)
    vp.add_argument("--text", type=Path, required=True)
    vp.add_argument("--ctx-size", type=int, default=512)
    vp.add_argument("--chunks", type=int, default=None)
    vp.add_argument("--n-gpu-layers", type=int, default=99)

    en = sub.add_parser("estimate-n", help="estimate required sample size for paired non-inferiority")
    en.add_argument("--discordance", type=float, required=True, help="pilot discordant rate in [0, 1]")
    en.add_argument("--margin", type=float, required=True, help="allowed accuracy drop in percentage points")
    en.add_argument("--power", type=float, default=0.80)
    en.add_argument("--alpha", type=float, default=0.05)

    fh = sub.add_parser("freeze-harness", help="freeze an EleutherAI lm-eval task into JSONL")
    fh.add_argument("task", help="lm-eval task name (e.g. hellaswag, arc_easy, arc_challenge, mmlu, piqa, winogrande, gsm8k)")
    fh.add_argument("--out", type=Path, required=True)
    fh.add_argument("--exporter", type=Path, required=True, help="path to llama_eval_exporter")
    fh.add_argument("--model", type=Path, required=True, help="path to GGUF model")
    fh.add_argument("--tier", default="pilot", choices=("smoke", "quick", "pilot", "extended", "final"))
    fh.add_argument("--limit", type=int, default=None)
    fh.add_argument("--num-fewshot", type=int, default=0)
    fh.add_argument("--ctx-size", type=int, default=2048)
    fh.add_argument("--no-bos", action="store_true")
    fh.add_argument("--seed", type=int, default=42)

    el = sub.add_parser("expand-loglikelihood", help="flatten loglikelihood JSONL into per-choice forced_tokens JSONL for native exporters")
    el.add_argument("input", type=Path)
    el.add_argument("--out", type=Path, required=True)

    rc = sub.add_parser("replay-compression", help="offline activation compression & quantization replay")
    rc.add_argument("trace_dir", type=Path, help="directory containing captured .npz traces")
    rc.add_argument("--tensors", default=None, help="comma-separated tensor names (default: all 2D activation tensors)")
    rc.add_argument("--codecs", default=None, help="comma-separated codec names (default: all built-in codecs)")
    rc.add_argument("--out", type=Path, default=None, help="optional JSON output path")
    rc.add_argument("--zstd-level", type=int, default=3)
    rc.add_argument("--dump-dir", type=Path, default=None, help="optional directory to save reconstructed .npy files")
    rc.add_argument("--downstream-cmd", default=None, help="optional command template using {input_npy} {codec} {tensor} {case}")

    args = parser.parse_args(argv)
    try:
        if args.command == "audit-wire":
            from .wire import audit
            audit(args.packets, expected_packets=args.expected_packets)
            return 0
        if args.command == "prepare":
            print(prepare(args.config, args.suite))
            return 0
        if args.command == "compare-tokenization":
            from .numerical import compare_tokenization
            res = compare_tokenization(args.reference, args.candidate)
            print(json.dumps(res, indent=2))
            require(res["vocab_sha256_match"] and res["token_agreement"] == 1.0,
                    f"Tokenization mismatch ({res['exact_matches']}/{res['compared']} matched)")
            return 0
        if args.command == "merge-wire":
            from .numerical import merge_wire_logs
            print(json.dumps(merge_wire_logs(args.wire_dirs, args.out), indent=2))
            return 0
        if args.command == "merge-traces":
            from .numerical import merge_stage_npz_shards
            print(merge_stage_npz_shards(args.head, args.workers, args.out))
            return 0
        if args.command == "download-dataset":
            from .perplexity import download_dataset
            print(download_dataset(args.dataset, args.dest))
            return 0
        if args.command == "prepare-corpus":
            from .perplexity import prepare_corpus
            res = prepare_corpus(
                args.text, args.out, args.exporter, args.model,
                context_tokens=args.ctx_size, stride=args.stride,
                add_bos=not args.no_bos, max_docs=args.max_docs,
                max_windows=args.max_windows, concat_stream=args.concat_stream,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.command == "validate-ppl":
            from .perplexity import run_llama_perplexity_reference
            res = run_llama_perplexity_reference(
                args.llama_ppl, args.model, args.text,
                ctx_size=args.ctx_size, chunks=args.chunks, n_gpu_layers=args.n_gpu_layers,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.command == "estimate-n":
            from .statistics import estimate_sample_size
            print(json.dumps(estimate_sample_size(args.discordance, args.margin, args.power, args.alpha), indent=2))
            return 0
        if args.command == "freeze-harness":
            from .lm_harness import freeze_harness_task
            res = freeze_harness_task(
                args.task, args.out, args.exporter, args.model,
                tier=args.tier, limit=args.limit, num_fewshot=args.num_fewshot,
                max_context=args.ctx_size, add_bos=not args.no_bos, seed=args.seed,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.command == "expand-loglikelihood":
            from .lm_harness import expand_loglikelihood_jsonl
            print(json.dumps(expand_loglikelihood_jsonl(args.input, args.out), indent=2))
            return 0
        if args.command == "replay-compression":
            from .replay import replay_directory
            tensors = [t.strip() for t in args.tensors.split(",") if t.strip()] if args.tensors else None
            codecs = [c.strip() for c in args.codecs.split(",") if c.strip()] if args.codecs else None
            res = replay_directory(
                args.trace_dir, tensors=tensors, codecs=codecs, out_json=args.out,
                zstd_level=args.zstd_level, downstream_cmd=args.downstream_cmd, dump_dir=args.dump_dir,
            )
            print(json.dumps({k: v for k, v in res.items() if k != "records"}, indent=2))
            return 0

        root = args.experiment
        if not (root / "manifest.json").is_file():
            root = Path("runs") / root
        cfg, cases = load(root)
        if args.suite:
            cases = [c for c in cases if c["suite"] == args.suite]
            require(cases, "Unknown suite")
        with closing(connect(root)) as db:
            if args.command in ("run", "resume"):
                require(args.limit is None or args.limit > 0, "Limit must be positive")
                collect(db, cfg, cases, args, root=root)
            else:
                from .report import report
                report(root, db, cfg, cases, args)
        return 0
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError,
            http.client.HTTPException, sqlite3.Error, yaml.YAMLError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
