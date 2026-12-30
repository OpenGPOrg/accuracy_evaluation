#!/usr/bin/env python3
"""One-time dataset downloader & frozen corpus preparer for accuracy_evaluation.

Downloads standard open evaluation datasets into accuracy_evaluation/datasets/ (gitignored)
so all subsequent single-GPU / offline runs need zero network access.

Examples:
  python scripts/prepare_datasets.py --datasets wikitext2-test
  python scripts/prepare_datasets.py --datasets wikitext2-test \
      --freeze-ppl --exporter native/build/llama_eval_exporter \
      --model ../opengp_dis_libp2p/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
      --ctx-size 512 --stride 256 --out cases/wikitext2_test_c512.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from opengp_eval.perplexity import DATASET_SOURCES, download_dataset, prepare_corpus


def main():
    p = argparse.ArgumentParser(description="Download and freeze evaluation datasets into datasets/")
    p.add_argument("--datasets", nargs="+", default=["wikitext2-test"],
                   choices=sorted(DATASET_SOURCES), help="datasets to fetch")
    p.add_argument("--dest", type=Path, default=ROOT / "datasets", help="target directory")
    p.add_argument("--freeze-ppl", action="store_true",
                   help="also tokenize the first dataset via llama_eval_exporter into forced_tokens JSONL")
    p.add_argument("--exporter", type=Path, default=ROOT / "native/build/llama_eval_exporter")
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--out", type=Path, default=ROOT / "cases/wikitext2_test.jsonl")
    p.add_argument("--ctx-size", type=int, default=512)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--max-windows", type=int, default=None)
    args = p.parse_args()

    fetched = []
    for ds in args.datasets:
        path = download_dataset(ds, args.dest)
        print(f"[datasets] ready: {ds} -> {path} ({path.stat().st_size} bytes)")
        fetched.append(path)

    if args.freeze_ppl:
        if not args.model:
            p.error("--model is required when --freeze-ppl is set")
        info = prepare_corpus(
            fetched[0], args.out, args.exporter, args.model,
            context_tokens=args.ctx_size, stride=args.stride,
            max_docs=args.max_docs, max_windows=args.max_windows,
        )
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
