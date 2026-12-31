"""EleutherAI lm-evaluation-harness integration (Phase 5).

Provides two workflows:
  1. `freeze_harness_task`: materialize official `lm-eval` prompts & continuation choices
     tokenized with unmodified `llama_eval_exporter --mode tokenize` into frozen JSONL files
     matching `opengp_eval`'s `mode: loglikelihood` or `mode: generate` schemas.
  2. `OpenGPEvalLM`: a live `lm_eval.api.model.LM` adapter backed by OpenGP's HTTP endpoints
     (`/eval/forced_tokens` and `/v1/chat/completions`) with optional SQLite caching.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import urlsplit

import numpy as np

from .config import require
from .runner import http

TIERS: dict[str, int | None] = {
    "smoke": 20,
    "quick": 100,
    "pilot": 500,
    "extended": 1000,
    "final": None,
}

# Tasks that naturally produce multiple-choice loglikelihood vs free generation
DEFAULT_GENERATE_TASKS = {"gsm8k", "gsm8k_cot"}


def _tokenize_texts_with_exporter(
    exporter: Path,
    model: Path,
    items: list[tuple[str, str]],
    add_bos: bool = True,
) -> tuple[dict[str, list[int]], str]:
    """Batch-tokenize (id, text) pairs via llama_eval_exporter --mode tokenize."""
    with tempfile.TemporaryDirectory(prefix="opengp_lmh_tok_") as tmp:
        tmp_path = Path(tmp)
        cases_file = tmp_path / "texts.jsonl"
        out_dir = tmp_path / "out"
        with cases_file.open("w") as f:
            for cid, text in items:
                f.write(json.dumps({"id": cid, "text": text}) + "\n")
        cmd = [
            str(exporter),
            "--model", str(model),
            "--cases", str(cases_file),
            "--out-dir", str(out_dir),
            "--mode", "tokenize",
            "--no-think",
        ]
        if not add_bos:
            cmd.append("--no-bos")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        require(proc.returncode == 0, f"Tokenizer exporter failed: {proc.stderr.strip()}")
        tok_map: dict[str, list[int]] = {}
        vocab_sha = ""
        for line in (out_dir / "tokenization.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tok_map[row["id"]] = row["token_ids"]
            vocab_sha = row["vocab_sha256"]
        require(vocab_sha, "Missing vocab_sha256 in tokenizer output")
        return tok_map, vocab_sha


def build_loglikelihood_case(
    case_id: str,
    context_text: str,
    choices_text: list[str],
    gold_index: int,
    ctx_ids: list[int],
    full_ids_list: list[list[int]],
    vocab_sha256: str,
    *,
    group: str = "",
    stratum: str = "default",
    max_context: int | None = None,
) -> dict:
    """Construct a validated `mode: loglikelihood` case from pre-tokenized IDs.

    Computes `continuation_start` by longest-prefix match against `ctx_ids` (clamped so
    every choice scores at least 1 continuation token).
    """
    require(len(choices_text) >= 2 and len(full_ids_list) == len(choices_text),
            "Need >=2 choices with matching tokenized IDs")
    require(0 <= gold_index < len(choices_text), "gold_index out of range")
    choices = []
    for ch_text, full_ids in zip(choices_text, full_ids_list):
        if max_context is not None and len(full_ids) > max_context:
            overflow = len(full_ids) - max_context
            trimmed_full = full_ids[overflow:]
            trimmed_ctx_len = max(1, len(ctx_ids) - overflow)
        else:
            trimmed_full = list(full_ids)
            trimmed_ctx_len = len(ctx_ids)

        # Align longest shared prefix with ctx_ids so BPE boundary merges stay safe
        lcp = 0
        lim = min(trimmed_ctx_len, len(trimmed_full) - 1)
        if max_context is None:
            while lcp < lim and ctx_ids[lcp] == trimmed_full[lcp]:
                lcp += 1
        else:
            lcp = lim
        cont_start = max(1, min(lcp, len(trimmed_full) - 1))
        choices.append({
            "ids": trimmed_full,
            "continuation_start": cont_start,
            "char_len": max(1, len(ch_text)),
            "byte_len": max(1, len(ch_text.encode("utf-8"))),
        })
    rec = {
        "id": case_id,
        "choices": choices,
        "gold_index": int(gold_index),
        "vocab_sha256": vocab_sha256,
        "stratum": stratum,
    }
    if group:
        rec["group"] = group
    return rec


def freeze_harness_task(
    task_name: str,
    out_path: Path,
    exporter: Path,
    model: Path,
    *,
    tier: str = "pilot",
    limit: int | None = None,
    num_fewshot: int = 0,
    max_context: int = 2048,
    add_bos: bool = True,
    seed: int = 42,
) -> dict:
    """Materialize an official EleutherAI `lm-eval` task into a frozen JSONL suite."""
    try:
        from lm_eval import tasks as lm_tasks
    except ImportError as exc:
        raise ValueError(
            "lm-eval is not installed. Install optional extra: pip install 'opengp-eval[benchmarks]'"
        ) from exc

    require(tier in TIERS, f"Unknown tier {tier!r}; choose from {sorted(TIERS)}")
    eff_limit = limit if limit is not None else TIERS[tier]

    tm = lm_tasks.TaskManager()
    task_dict = lm_tasks.get_task_dict([task_name], task_manager=tm)
    require(task_name in task_dict, f"Task {task_name!r} not found in lm-eval")
    task = task_dict[task_name]

    if num_fewshot > 0 and hasattr(task, "set_config"):
        task.set_config("num_fewshot", num_fewshot)

    if task.has_test_docs():
        docs = list(task.test_docs())
    elif task.has_validation_docs():
        docs = list(task.validation_docs())
    else:
        raise ValueError(f"Task {task_name!r} has neither test nor validation docs")

    if eff_limit is not None and eff_limit < len(docs):
        rng = np.random.default_rng(seed)
        indices = sorted(rng.choice(len(docs), size=eff_limit, replace=False).tolist())
        docs = [docs[i] for i in indices]

    if task_name in DEFAULT_GENERATE_TASKS:
        rows = []
        for idx, doc in enumerate(docs):
            prompt = task.doc_to_text(doc)
            target = str(task.doc_to_target(doc)).strip()
            rows.append({
                "id": f"{task_name}_{idx:05d}",
                "messages": [{"role": "user", "content": prompt}],
                "expected": target,
                "stratum": task_name,
            })
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        return {"task": task_name, "mode": "generate", "count": len(rows), "out": str(out_path)}

    # Multiple-choice / loglikelihood continuation task
    raw_items = []
    tok_inputs: list[tuple[str, str]] = []
    for idx, doc in enumerate(docs):
        cid = f"{task_name}_{idx:05d}"
        raw_ctx = task.doc_to_text(doc)
        if hasattr(task, "doc_to_choice"):
            choices = [str(c) for c in task.doc_to_choice(doc)]
            raw_gold = task.doc_to_target(doc)
            # Inverted multiple-choice (e.g. WinoGrande): doc_to_text returns gold index (int),
            # doc_to_choice returns candidate prefixes, and doc_to_target returns shared suffix.
            if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and isinstance(raw_gold, str):
                require(num_fewshot == 0, f"Few-shot inverted task {task_name!r} is not supported yet")
                gold_idx = raw_ctx
                target_suffix = raw_gold
                for j, prefix in enumerate(choices):
                    sep = "" if (not prefix or prefix.endswith((" ", "\n")) or target_suffix.startswith((" ", "\n"))) else " "
                    tok_inputs.append((f"{cid}__ctx{j}", prefix))
                    tok_inputs.append((f"{cid}__c{j}", prefix + sep + target_suffix))
                raw_items.append((cid, "inverted", choices, target_suffix, gold_idx))
                continue

            ctx = task.fewshot_context(doc, num_fewshot=num_fewshot, rnd=None) if num_fewshot > 0 else raw_ctx
            if isinstance(raw_gold, int):
                gold_idx = raw_gold
            elif str(raw_gold).strip() in choices:
                gold_idx = choices.index(str(raw_gold).strip())
            elif str(raw_gold).strip().isdigit():
                gold_idx = int(str(raw_gold).strip())
            else:
                raise ValueError(f"Cannot resolve gold_index for {cid}: {raw_gold!r}")
        else:
            raise ValueError(f"Task {task_name!r} does not expose doc_to_choice; add custom adapter or use OpenGPEvalLM")
        tok_inputs.append((f"{cid}__ctx", ctx))
        for j, ch in enumerate(choices):
            # Preserve single-space separation convention used by lm-eval
            sep = "" if (not ctx or ctx.endswith((" ", "\n")) or ch.startswith((" ", "\n"))) else " "
            tok_inputs.append((f"{cid}__c{j}", ctx + sep + ch))
        raw_items.append((cid, "standard", ctx, choices, gold_idx))

    tok_map, vocab_sha = _tokenize_texts_with_exporter(exporter, model, tok_inputs, add_bos=add_bos)
    cases = []
    for item in raw_items:
        cid, kind = item[0], item[1]
        if kind == "inverted":
            _, _, prefixes, target_suffix, gold_idx = item
            ch_list = []
            for j in range(len(prefixes)):
                ctx_ids = tok_map[f"{cid}__ctx{j}"]
                full_ids = tok_map[f"{cid}__c{j}"]
                if len(full_ids) > max_context:
                    ov = len(full_ids) - max_context
                    full_ids = full_ids[ov:]
                    cont_start = max(1, min(len(ctx_ids) - ov, len(full_ids) - 1))
                else:
                    lcp = 0
                    lim = min(len(ctx_ids), len(full_ids) - 1)
                    while lcp < lim and ctx_ids[lcp] == full_ids[lcp]:
                        lcp += 1
                    cont_start = max(1, min(lcp, len(full_ids) - 1))
                ch_list.append({
                    "ids": full_ids,
                    "continuation_start": cont_start,
                    "char_len": max(1, len(target_suffix)),
                    "byte_len": max(1, len(target_suffix.encode("utf-8"))),
                })
            cases.append({
                "id": cid,
                "choices": ch_list,
                "gold_index": int(gold_idx),
                "vocab_sha256": vocab_sha,
                "stratum": task_name,
                "group": task_name,
            })
        else:
            _, _, ctx, choices, gold_idx = item
            ctx_ids = tok_map[f"{cid}__ctx"]
            full_ids = [tok_map[f"{cid}__c{j}"] for j in range(len(choices))]
            cases.append(
                build_loglikelihood_case(
                    cid, ctx, choices, gold_idx, ctx_ids, full_ids, vocab_sha,
                    group=task_name, stratum=task_name, max_context=max_context,
                )
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
    return {
        "task": task_name,
        "mode": "loglikelihood",
        "tier": tier,
        "count": len(cases),
        "vocab_sha256": vocab_sha,
        "out": str(out_path),
    }


def expand_loglikelihood_jsonl(in_path: Path, out_path: Path) -> dict:
    """Flatten a frozen `mode: loglikelihood` JSONL into per-choice `forced_tokens` JSONL.

    Native exporters (`llama_eval_exporter`, `opengp_eval_exporter`) score each choice
    independently as `<case_id>__c<j>.npz`, which `runner.py --traces` imports directly.
    """
    n_cases = 0
    n_choices = 0
    rows: list[str] = []
    for line in in_path.read_text().splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        cid = case["id"]
        vocab_sha = case["vocab_sha256"]
        n_cases += 1
        for j, ch in enumerate(case["choices"]):
            ids = ch["ids"]
            cs = int(ch["continuation_start"])
            positions = list(range(cs - 1, len(ids) - 1))
            rows.append(json.dumps({
                "id": f"{cid}__c{j}",
                "ids": ids,
                "positions": positions,
                "vocab_sha256": vocab_sha,
            }))
            n_choices += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(r + "\n" for r in rows))
    return {"cases": n_cases, "choice_rows": n_choices, "out": str(out_path)}


def make_live_lm_adapter(
    base_url: str,
    model_id: str,
    exporter: Path | None = None,
    model_path: Path | None = None,
    timeout: int = 600,
    max_context: int = 2048,
):
    """Build a live EleutherAI `lm_eval.api.model.LM` instance backed by OpenGP HTTP endpoints."""
    try:
        from lm_eval.api.model import LM
    except ImportError as exc:
        raise ValueError(
            "lm-eval is not installed. Install optional extra: pip install 'opengp-eval[benchmarks]'"
        ) from exc

    backend = {"url": base_url, "model_id": model_id, "adapter": "opengp"}

    class OpenGPEvalLM(LM):
        def __init__(self):
            super().__init__()
            self._rank = 0
            self._world_size = 1

        def _score_ids(self, ids: list[int], positions: list[int], case_id: str) -> list[float]:
            require(exporter is not None or len(ids) >= 2, "Sequence too short")
            payload = {
                "suite": "lm_eval_live",
                "case_id": case_id,
                "ids": ids,
                "positions": positions,
                "tensors": [],
                "execution_mode": "prefill_batch",
            }
            status, body = http(backend, "/eval/forced_tokens", timeout, payload)
            require(status == 200, f"/eval/forced_tokens returned HTTP {status}: {body.decode(errors='replace')}")
            res = json.loads(body)
            require(res.get("ok") and res.get("trace_path"), "Missing trace_path")
            with np.load(res["trace_path"], allow_pickle=False) as z:
                return z["target_logprobs"].astype(np.float64).tolist()

        def _tok_pair(self, pairs: list[tuple[str, str]]) -> dict[str, list[int]]:
            require(exporter is not None and model_path is not None,
                    "exporter and model_path are required for live loglikelihood tokenization")
            tok_map, _ = _tokenize_texts_with_exporter(exporter, model_path, pairs)
            return tok_map

        def loglikelihood(self, requests):
            tok_in = []
            for idx, req in enumerate(requests):
                ctx, cont = req.args
                tok_in.append((f"r{idx}_ctx", ctx))
                tok_in.append((f"r{idx}_full", ctx + cont))
            tmap = self._tok_pair(tok_in)
            out = []
            for idx, req in enumerate(requests):
                ctx_ids = tmap[f"r{idx}_ctx"]
                full_ids = tmap[f"r{idx}_full"]
                if len(full_ids) > max_context:
                    ov = len(full_ids) - max_context
                    full_ids = full_ids[ov:]
                    cont_start = max(1, len(ctx_ids) - ov)
                else:
                    lcp = 0
                    lim = min(len(ctx_ids), len(full_ids) - 1)
                    while lcp < lim and ctx_ids[lcp] == full_ids[lcp]:
                        lcp += 1
                    cont_start = max(1, lcp)
                positions = list(range(cont_start - 1, len(full_ids) - 1))
                lps = self._score_ids(full_ids, positions, f"ll_{idx}")
                out.append((float(sum(lps)), False))
            return out

        def loglikelihood_rolling(self, requests):
            tok_in = [(f"rr{i}", req.args[0]) for i, req in enumerate(requests)]
            tmap = self._tok_pair(tok_in)
            out = []
            for idx in range(len(requests)):
                ids = tmap[f"rr{idx}"][:max_context]
                if len(ids) < 2:
                    out.append((0.0,))
                    continue
                positions = list(range(len(ids) - 1))
                lps = self._score_ids(ids, positions, f"rr_{idx}")
                out.append((float(sum(lps)),))
            return out

        def generate_until(self, requests):
            path = urlsplit(base_url).path or "/v1/chat/completions"
            outs = []
            for req in requests:
                prompt, gen_kwargs = req.args
                payload = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": int(gen_kwargs.get("max_gen_toks", 256)),
                    "stream": False,
                }
                if gen_kwargs.get("until"):
                    payload["stop"] = list(gen_kwargs["until"])
                status, body = http(backend, path, timeout, payload)
                require(status == 200, f"generate_until HTTP {status}")
                data = json.loads(body)
                outs.append(data["choices"][0]["message"]["content"])
            return outs

    return OpenGPEvalLM()
