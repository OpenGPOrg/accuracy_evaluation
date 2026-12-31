"""Validate and freeze a self-contained experiment before contacting any servers."""
import hashlib
import json
import math
from decimal import Decimal
import re
from pathlib import Path
from urllib.parse import urlsplit

import yaml


class Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        return unique(self.construct_pairs(node, deep=deep))


def unique(pairs):
    result = {}
    for key, value in pairs:
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Invalid or duplicate key {key!r}")
        result[key] = value
    return result


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def fields(obj, required, optional=""):
    require(isinstance(obj, dict), "Expected a mapping")
    missing = set(required.split()) - obj.keys()
    extra = obj.keys() - set((required + " " + optional).split())
    require(not missing and not extra, f"Missing fields {sorted(missing)}, unknown {sorted(extra)}")


def name(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value),
            f"Invalid identifier {value!r}")
    return value


def positive(n):
    require(type(n) is int and n > 0, f"Expected a positive integer, got {n!r}")


def names(items):
    require(isinstance(items, list) and items, "Expected a non-empty list")
    result = [name(i["name"]) for i in items]
    require(len(set(result)) == len(result), "Duplicate names")
    return result


def parse(text, scorer):
    text = text.strip()
    if scorer == "choice":
        return text.upper() if re.fullmatch("[A-Za-z]", text) else None
    if scorer == "number":
        value = text.rsplit("####", 1)[-1].strip()
        if re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", value):
            return Decimal(value.replace(",", ""))
        return None
    return text or None


def validate_case(case, suite, model):
    if suite["mode"] == "generate":
        fields(case, "id messages expected", "max_tokens stratum doc_id")
        require(isinstance(case["expected"], str), "Expected answer must be a string")
        require(parse(case["expected"], suite["scorer"]) is not None, "Invalid expected answer")
        msgs = case["messages"]
        require(isinstance(msgs, list) and msgs, "Missing messages")
        for msg in msgs:
            fields(msg, "role content")
            require(msg["role"] in ("system", "user", "assistant") and
                    isinstance(msg["content"], str), "Invalid chat turn")
        if "max_tokens" in case:
            positive(case["max_tokens"])
            require(case["max_tokens"] < model["context_tokens"], "Generation exceeds context")
    elif suite["mode"] == "loglikelihood":
        fields(case, "id choices gold_index vocab_sha256",
               "group stratum doc_id execution_mode prefill_len")
        choices = case["choices"]
        require(isinstance(choices, list) and len(choices) >= 2,
                "loglikelihood case requires at least 2 choices")
        for ch in choices:
            fields(ch, "ids continuation_start", "char_len byte_len label")
            ids = ch["ids"]
            cs = ch["continuation_start"]
            require(isinstance(ids, list) and 2 <= len(ids) <= model["context_tokens"]
                    and all(type(i) is int and i >= 0 for i in ids), "Invalid choice token IDs")
            require(type(cs) is int and 1 <= cs < len(ids), "Invalid continuation_start")
            for lk in ("char_len", "byte_len"):
                if lk in ch:
                    positive(ch[lk])
        require(type(case["gold_index"]) is int and 0 <= case["gold_index"] < len(choices),
                "Invalid gold_index")
        require(re.fullmatch("[0-9a-f]{64}", case["vocab_sha256"]), "Bad vocabulary hash")
        if "execution_mode" in case:
            require(case["execution_mode"] in ("prefill_batch", "prefill_then_decode"),
                    "Invalid execution_mode")
        if "prefill_len" in case:
            positive(case["prefill_len"])
    else:
        fields(case, "id ids positions vocab_sha256", "doc_id stratum execution_mode prefill_len")
        ids, pos = case["ids"], case["positions"]
        require(isinstance(ids, list) and 2 <= len(ids) <= model["context_tokens"]
                and all(type(i) is int and i >= 0 for i in ids), "Invalid token IDs")
        require(isinstance(pos, list) and pos and all(type(i) is int and 0 <= i < len(ids)-1
                for i in pos) and sorted(set(pos)) == pos, "Invalid prediction positions")
        require(re.fullmatch("[0-9a-f]{64}", case["vocab_sha256"]), "Bad vocabulary hash")
        if "execution_mode" in case:
            require(case["execution_mode"] in ("prefill_batch", "prefill_then_decode"),
                    "Invalid execution_mode")
        if "prefill_len" in case:
            positive(case["prefill_len"])
            require(case["prefill_len"] <= len(ids), "prefill_len exceeds sequence length")
    return name(case["id"])


def prepare(path, selected=None):
    root = path.resolve().parent
    cfg = yaml.load(path.read_text(), Loader=Loader)
    fields(cfg, "version experiment reference model generation runner suites backends",
           "comparisons decision")
    require(type(cfg["version"]) is int and cfg["version"] in (1, 2), "Unsupported schema")
    name(cfg["experiment"])
    model, gen, run = (cfg[k] for k in ("model", "generation", "runner"))
    fields(model, "context_tokens kv_dtype thinking", "gguf gguf_sha256")
    positive(model["context_tokens"])
    require(type(model["thinking"]) is bool and model["kv_dtype"] in
            ("fp16", "fp32", "f16", "f32", "q8_0", "q4_0"), "Invalid model settings")
    if "gguf" in model:
        with (root / model.pop("gguf")).open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        require(model.setdefault("gguf_sha256", sha) == sha, "GGUF digest mismatch")
    require(re.fullmatch("[0-9a-f]{64}", model.get("gguf_sha256", "")), "Provide GGUF or SHA256")
    fields(gen, "temperature top_p top_k min_p repeat_penalty seed max_tokens stream", "stop")
    positive(gen["max_tokens"])
    require(gen["max_tokens"] < model["context_tokens"] and gen["stream"] is False,
            "Check generation budget and disable streaming")
    for k in ("temperature", "top_p", "min_p", "repeat_penalty"):
        require(type(gen[k]) in (int, float) and math.isfinite(gen[k]) and gen[k] >= 0, k)
    require(0 < gen["top_p"] <= 1 and gen["min_p"] <= 1 and gen["repeat_penalty"] > 0
            and type(gen["seed"]) is int and 0 < gen["seed"] < 2**32
            and type(gen["top_k"]) is int and gen["top_k"] >= 0, "Invalid sampling options")
    if "stop" in gen:
        require(isinstance(gen["stop"], list) and all(isinstance(s, str) and s for s in gen["stop"]),
                "stop must be a list of strings")
    fields(run, "output_dir concurrency timeout_seconds max_attempts cache_policy",
           "artifact_storage")
    require(run["concurrency"] == 1 and run["cache_policy"] in ("server_default", "cold"),
            "Only sequential collection with server_default or cold cache is supported")
    if "artifact_storage" in run:
        require(run["artifact_storage"] in ("sqlite", "external"), "Invalid artifact_storage")
    positive(run["timeout_seconds"])
    positive(run["max_attempts"])
    backends = names(cfg["backends"])
    require(cfg["reference"] in backends, "Unknown reference")
    for b in cfg["backends"]:
        fields(b, "name adapter url model_id",
               "deployment evidence api_key_env health_path models_path manifest_path reset_path forced_tokens_path")
        u = urlsplit(b["url"])
        require(u.port != 0, "Invalid port")
        require(u.scheme in ("http", "https") and u.hostname and not u.username and
                not u.password and not u.query and not u.fragment and u.path and
                b["adapter"] in ("opengp", "llama_cpp") and isinstance(b["model_id"], str)
                and b["model_id"], "Invalid backend or URL")
        for k in ("health_path", "models_path", "manifest_path", "reset_path", "forced_tokens_path"):
            if k in b:
                require(b[k].startswith("/") and not b[k].startswith("//"), "Use absolute paths")
        if "deployment" in b:
            d = b["deployment"]
            fields(d, "stages lm_head wire final codec")
            positive(d["stages"])
            require(d["stages"] >= 2 and d["lm_head"] in ("head", "tail") and
                    d["wire"] in ("fp32", "fp16", "q8_0", "int8", "int4", "adaptive") and
                    d["final"] in ("fp32", "fp16") and name(d["codec"]), "Invalid deployment")
        if "evidence" in b:
            b["evidence"] = str((root / b["evidence"]).resolve())
    require(len(backends) >= 2, "Configure the reference and at least one candidate")
    pairs = cfg.setdefault("comparisons", [])
    require(isinstance(pairs, list), "Invalid comparisons")
    for pair in pairs:
        require(isinstance(pair, list) and len(pair) == 2 and pair[0] != pair[1]
                and all(n in backends for n in pair), "Invalid comparison")
    for n in backends:
        if n != cfg["reference"] and [cfg["reference"], n] not in pairs:
            pairs.append([cfg["reference"], n])
    decision = cfg.setdefault("decision", {})
    fields(decision, "",
           "bootstrap_replicates seed max_accuracy_drop_pp max_relative_ppl_increase "
           "max_logit_kl max_rel_l2 min_cosine min_samples require_evidence")
    positive(decision.setdefault("bootstrap_replicates", 10000))
    positive(decision.setdefault("seed", 42))
    for k in ("max_accuracy_drop_pp", "max_relative_ppl_increase", "max_logit_kl", "max_rel_l2", "min_cosine"):
        v = decision.get(k)
        require(v is None or (type(v) in (int, float) and math.isfinite(v) and v >= 0),
                f"Invalid {k}")
    if "min_samples" in decision and decision["min_samples"] is not None:
        positive(decision["min_samples"])
    if "require_evidence" in decision:
        require(type(decision["require_evidence"]) is bool, "require_evidence must be boolean")
    suites = names(cfg["suites"])
    require(not selected or selected in suites, "Unknown suite")
    cases = []
    cfg["suites"] = [s for s in cfg["suites"] if not selected or selected == s["name"]]
    for s in cfg["suites"]:
        fields(s, "name source mode", "scorer metric revision split tensors")
        if s["mode"] == "generate":
            require(s.get("scorer") in ("exact_trimmed", "choice", "number"), "Unknown scorer")
            require("metric" not in s, "metric is only valid for loglikelihood suites")
        elif s["mode"] == "loglikelihood":
            require("scorer" not in s, "scorer is not valid for loglikelihood suites")
            require(s.get("metric", "acc_norm") in ("acc", "acc_norm"), "Invalid loglikelihood metric")
        else:
            require(s["mode"] == "forced_tokens" and "scorer" not in s and "metric" not in s,
                    "Invalid suite mode")
            require(isinstance(s.get("tensors", []), list), "Expected a tensor list")
            for t in s.get("tensors", []):
                require(name(t) not in ("ids", "positions", "vocab_sha256", "target_logprobs"),
                        "Reserved tensor name")
        seen = set()
        with (root / s["source"]).open() as f:
            for line in f:
                if not line.strip():
                    continue
                c = json.loads(line, object_pairs_hook=unique)
                key = validate_case(c, s, model)
                require(key not in seen, f"Duplicate case {key}")
                seen.add(key)
                cases.append(dict(c, suite=s["name"]))
        require(seen, "Empty suite")
    cfg["cases_sha256"] = digest(cases)
    dest = root / run["output_dir"] / cfg["experiment"]
    manifest = dict(config=cfg, fingerprint=digest(cfg))
    if dest.exists():
        require(load(dest) == (cfg, cases), "Experiment changed. Choose another experiment ID.")
    else:
        dest.mkdir(parents=True)
        (dest / "cases.jsonl").write_text("".join(encode(c) + "\n" for c in cases))
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return dest


def load(dest):
    m = json.loads((dest / "manifest.json").read_text())
    cfg = m["config"]
    cases = [json.loads(line) for line in (dest / "cases.jsonl").read_text().splitlines()]
    require(digest(cfg) == m["fingerprint"] and digest(cases) == cfg["cases_sha256"],
            "Frozen manifest or cases modified")
    return cfg, cases
