"""Perplexity corpus preparation, sliding-window freezing, dataset download, and llama-perplexity validation."""
import json
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from .config import encode, require


# Public raw/mirror URLs for one-time dataset freezing into accuracy_evaluation/datasets/
DATASET_SOURCES = {
    "wikitext2-test": {
        "filename": "wikitext-2-raw-test.txt",
        "urls": [
            "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt",
            "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw/wiki.test.raw",
        ],
        "description": "WikiText-2 test split (~245k tokens) for reproducible language-modeling perplexity",
    },
    "wikitext2-valid": {
        "filename": "wikitext-2-raw-valid.txt",
        "urls": [
            "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt",
        ],
        "description": "WikiText-2 validation split",
    },
}


def download_dataset(name: str, dest_dir: Path) -> Path:
    """Download a standard evaluation corpus once into datasets/ for offline reuse."""
    require(name in DATASET_SOURCES, f"Unknown dataset {name!r}. Available: {sorted(DATASET_SOURCES)}")
    spec = DATASET_SOURCES[name]
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / spec["filename"]
    if target.is_file() and target.stat().st_size > 0:
        return target

    last_err = None
    for url in spec["urls"]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "opengp-eval/0.2"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            require(len(data) > 100, f"Downloaded file from {url} unexpectedly small")
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(target)
            return target
        except Exception as exc:
            last_err = exc
    raise OSError(f"Failed to download dataset {name!r} from all mirrors: {last_err}")


def split_wikitext_documents(raw_text: str) -> list[str]:
    """Split WikiText raw text into article documents on top-level `= Title =` headings,
    falling back to blank-line paragraphs if no headings exist."""
    lines = raw_text.splitlines()
    docs = []
    cur = []
    heading_re = re.compile(r"^\s*=\s[^=].*=\s*$")
    for line in lines:
        if heading_re.match(line) and cur:
            joined = "\n".join(cur).strip()
            if joined:
                docs.append(joined)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        joined = "\n".join(cur).strip()
        if joined:
            docs.append(joined)
    if len(docs) <= 1 and len(raw_text) > 4096:
        # Plain text without WikiText headings: split on double newlines
        paras = [p.strip() for p in re.split(r"\n\s*\n", raw_text) if p.strip()]
        if len(paras) > 1:
            return paras
    return docs


def slice_token_windows(token_ids: list[int],
                        context_tokens: int,
                        stride: int,
                        doc_id: str,
                        vocab_sha256: str,
                        min_scored: int = 1) -> list[dict]:
    """Slice one tokenized document into overlapping or non-overlapping windows such that
    EVERY eligible target token is scored EXACTLY ONCE.
    For a window covering token indices [start, end):
      - ids = token_ids[start : end]
      - positions = zero-based prediction indices p inside `ids` predicting `ids[p + 1]`
        corresponding to global target indices >= prev_scored_end.
    """
    require(context_tokens >= 2, "context_tokens must be >= 2")
    require(1 <= stride <= context_tokens - 1, "stride must satisfy 1 <= stride <= context_tokens - 1")
    n = len(token_ids)
    if n < 2:
        return []

    windows = []
    start = 0
    # Global target index (1..n-1) already scored by earlier windows
    next_target = 1
    w_idx = 0

    while start < n - 1:
        end = min(n, start + context_tokens)
        win_ids = token_ids[start:end]
        # Global target indices covered by this window are (start + 1) .. (end - 1)
        first_target = max(start + 1, next_target)
        last_target = end - 1
        positions = [t - 1 - start for t in range(first_target, last_target + 1)]
        if len(positions) >= min_scored:
            windows.append({
                "id": f"{doc_id}_w{w_idx:04d}",
                "doc_id": doc_id,
                "ids": win_ids,
                "positions": positions,
                "vocab_sha256": vocab_sha256,
            })
            next_target = end
            w_idx += 1
        if end >= n:
            break
        start += stride
    return windows


def tokenize_documents_with_exporter(docs: list[str],
                                     exporter_bin: Path,
                                     model_path: Path,
                                     add_bos: bool = True) -> tuple[str, list[list[int]]]:
    """Invoke llama_eval_exporter --mode tokenize on raw text documents."""
    with tempfile.TemporaryDirectory(prefix="opengp-tok-") as tmp:
        tmp_path = Path(tmp)
        in_jsonl = tmp_path / "docs.jsonl"
        out_dir = tmp_path / "out"
        with in_jsonl.open("w") as f:
            for idx, text in enumerate(docs):
                f.write(encode({"id": f"doc{idx:04d}", "text": text}) + "\n")
        cmd = [
            str(exporter_bin),
            "--model", str(model_path),
            "--cases", str(in_jsonl),
            "--out-dir", str(out_dir),
            "--mode", "tokenize",
        ]
        if add_bos:
            cmd.append("--add-bos")
        subprocess.run(cmd, check=True)
        tok_path = out_dir / "tokenization.jsonl"
        rows = [json.loads(line) for line in tok_path.read_text().splitlines() if line.strip()]
        require(len(rows) == len(docs), "Tokenizer output count mismatch")
        vocab_sha = rows[0]["vocab_sha256"]
        return vocab_sha, [r["token_ids"] for r in rows]


def prepare_corpus(text_path: Path,
                   out_jsonl: Path,
                   exporter_bin: Path,
                   model_path: Path,
                   context_tokens: int = 512,
                   stride: int = 256,
                   add_bos: bool = True,
                   max_docs: int | None = None,
                   max_windows: int | None = None,
                   concat_stream: bool = False) -> dict:
    """Tokenize a raw text corpus once with llama_eval_exporter and freeze into forced_tokens JSONL."""
    raw = Path(text_path).read_text(encoding="utf-8")
    docs = [raw] if concat_stream else split_wikitext_documents(raw)
    if max_docs is not None:
        docs = docs[:max_docs]
    require(docs, "Empty corpus")

    vocab_sha, tok_lists = tokenize_documents_with_exporter(docs, exporter_bin, model_path, add_bos=add_bos)
    cases = []
    total_scored = 0
    for idx, tids in enumerate(tok_lists):
        doc_id = f"doc{idx:04d}"
        wins = slice_token_windows(tids, context_tokens, stride, doc_id, vocab_sha)
        for w in wins:
            if max_windows is not None and len(cases) >= max_windows:
                break
            cases.append(w)
            total_scored += len(w["positions"])
        if max_windows is not None and len(cases) >= max_windows:
            break

    require(cases, "No scoreable windows produced from corpus")
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("".join(encode(c) + "\n" for c in cases))
    return {
        "output": str(out_jsonl),
        "documents": len(tok_lists),
        "windows": len(cases),
        "scored_tokens": total_scored,
        "vocab_sha256": vocab_sha,
        "context_tokens": context_tokens,
        "stride": stride,
    }


def run_llama_perplexity_reference(llama_ppl_bin: Path,
                                   model_path: Path,
                                   text_path: Path,
                                   ctx_size: int = 512,
                                   chunks: int | None = None,
                                   n_gpu_layers: int = 99) -> dict:
    """Run unmodified llama-perplexity binary to independently validate PPL calculation."""
    cmd = [
        str(llama_ppl_bin),
        "-m", str(model_path),
        "-f", str(text_path),
        "-c", str(ctx_size),
        "-ngl", str(n_gpu_layers),
    ]
    if chunks is not None:
        cmd.extend(["--chunks", str(chunks)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    combined = proc.stdout + "\n" + proc.stderr
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", combined)
    if not m:
        matches = re.findall(r"\[(\d+)\]([0-9.]+)", combined)
        ppl = float(matches[-1][1]) if matches else None
        stderr_est = None
    else:
        ppl = float(m.group(1))
        stderr_est = float(m.group(2))
    return {"ppl": ppl, "stderr": stderr_est, "command": cmd}
