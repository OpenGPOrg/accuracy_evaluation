"""Offline paired analysis. Never query a backend while generating a report."""
import csv
from collections import Counter
import json
import math

import numpy as np

from .config import encode, parse, require
from .runner import verify
from .trace import arrays, compare


def answer(row, case, suite):
    obj = json.loads(row["response"])
    choice = obj["choices"][0]
    text = choice["message"]["content"]
    value = parse(text, suite["scorer"])
    gold = parse(case["expected"], suite["scorer"])
    require(gold is not None, f"Invalid expected answer for {case['id']}")
    return dict(text=text, correct=value == gold, invalid=value is None,
                finish=choice.get("finish_reason"), seconds=row["elapsed"],
                usage=obj.get("usage", {}))


def interval(values, cfg, trace):
    # Each row represents one independent example (one document for traces).
    rng = np.random.default_rng(cfg["seed"])
    n, repeats = len(values), cfg["bootstrap_replicates"]
    data = np.asarray(values, dtype=float)
    if trace:
        estimates = []
        batch = max(1, min(256, 1000000 // n))
        for i in range(0, repeats, batch):
            sample = rng.integers(n, size=(min(batch, repeats-i), n))
            totals = data[sample].sum(axis=1)
            estimates.extend(np.expm1(totals[:, 0] / totals[:, 1]))
    else:
        counts = np.bincount(data.astype(int) + 1, minlength=3)
        boot = rng.multinomial(n, counts / n, size=repeats)
        estimates = 100 * (boot[:, 2] - boot[:, 0]) / n
    return np.quantile(estimates, [0.05, 0.95]).tolist()


def paired(db, left, right, suite, cases, results, decision):
    trace = suite["mode"] == "forced_tokens"
    stats = dict(suite=suite["name"], reference=left, candidate=right, expected=len(cases))
    rows, values = [], []
    losses = gains = identical = 0
    nll = [0., 0.]
    tokens = 0
    for case in cases:
        key = (case["suite"], case["id"])
        row = dict(**stats, id=case["id"])
        pair = [results.get((b, *key)) for b in (left, right)]
        for label, item in zip(("left", "right"), pair):
            row[label + "_state"] = item["state"] if item else "pending"
        rows.append(row)
        if any(item is None or item["state"] != "ok" for item in pair):
            continue
        pair = [db.execute("SELECT * FROM attempts WHERE id=?", (r["id"],)).fetchone()
                for r in pair]
        for item in pair:
            verify(item)
        if trace:
            a, b = [arrays(item["response"], case, suite) for item in pair]
            metrics = compare(a, b, suite)
            na, nb = [-float(z["target_logprobs"].sum(dtype=float)) for z in (a, b)]
            n = len(case["positions"])
            values.append((nb-na, n))
            tokens += n
            nll[0] += na
            nll[1] += nb
            row.update(left_nll=na, right_nll=nb, tokens=n, tensors=encode(metrics))
        else:
            a, b = [answer(item, case, suite) for item in pair]
            for label, item in zip(("left", "right"), (a, b)):
                for k, v in item.items():
                    row[label + "_" + k] = encode(v) if isinstance(v, dict) else v
            delta = int(b["correct"]) - int(a["correct"])
            values.append(delta)
            losses += delta < 0
            gains += delta > 0
            identical += a["text"] == b["text"]
            row["gold"] = case["expected"]
    n = len(values)
    stats["paired"] = n
    stats["verdict"] = "incomplete" if n < len(cases) else "descriptive"
    if not n:
        return stats, rows
    matched = [r for r in rows if r["left_state"] == r["right_state"] == "ok"]
    if trace:
        stats.update(tokens=tokens, left_ppl=math.exp(nll[0]/tokens),
                     right_ppl=math.exp(nll[1]/tokens),
                     relative_ppl_increase=math.expm1((nll[1]-nll[0])/tokens))
        stats["tensor_case_means"] = {}
        for key in suite.get("tensors", []):
            records = [json.loads(r["tensors"])[key] for r in matched]
            stats["tensor_case_means"][key] = {
                k: float(np.mean([rec[k] for rec in records])) for k in records[0]}
        margin = decision.get("max_relative_ppl_increase")
    else:
        stats.update(gains=gains, losses=losses, identical=identical,
                     delta_pp=100 * (gains-losses)/n)
        for side in ("left", "right"):
            stats[side+"_accuracy"] = sum(r[side+"_correct"] for r in matched)/n
            stats[side+"_invalid"] = sum(r[side+"_invalid"] for r in matched)
            stats[side+"_latency_s_p50_p95"] = np.quantile(
                [r[side+"_seconds"] for r in matched], [.5, .95]).tolist()
        margin = decision.get("max_accuracy_drop_pp")
    lo, hi = interval(values, decision, trace)
    stats["bootstrap_p05_p95"] = [lo, hi]
    if margin is not None and n == len(cases):
        # Avoid declaring success from degenerate or sparse bootstrap samples.
        if n < 30 or lo == hi or (not trace and min(gains, losses) < 5):
            stats["verdict"] = "inconclusive"
        elif (hi < margin if trace else lo > -margin):
            stats["verdict"] = "within exploratory margin"
        elif (lo > margin if trace else hi < -margin):
            stats["verdict"] = "outside exploratory margin"
        else:
            stats["verdict"] = "inconclusive"
    return stats, rows


def report(root, db, cfg, cases, args):
    results = {}
    for row in db.execute("SELECT id,backend,suite,item,state FROM attempts ORDER BY id"):
        results[row["backend"], row["suite"], row["item"]] = row
    names = [b["name"] for b in cfg["backends"]]
    coverage = {}
    lines = [f"# {cfg['experiment']}", "", "Exploratory results with server-managed caches.",
             "Model and deployment records are operator supplied. HTTP cannot verify wire precision.",
             "", "## Coverage", ""]
    for name in names:
        counts = Counter()
        for c in cases:
            item = results.get((name, c["suite"], c["id"]))
            counts[item["state"] if item else "pending"] += 1
        coverage[name] = dict(counts)
        msg = f"{name}  " + ", ".join(f"{v} {k}" for k, v in counts.items())
        print(msg)
        lines.append("- " + msg)
    unverified = [b["name"] for b in cfg["backends"] if "evidence" not in b]
    if unverified:
        lines.extend(["", "No deployment evidence configured for " + ", ".join(unverified) + "."])
    if args.command == "status":
        return
    complete = all(v.get("ok") == len(cases) for v in coverage.values())
    require(complete or args.partial, "Incomplete collection. Use report --partial for a preview.")
    if not complete:
        lines.insert(1, "\n**Partial report. Missing pairs are excluded.**")
    summary = dict(experiment=cfg["experiment"], model=cfg["model"], coverage=coverage,
                   backends_without_evidence=unverified, decision=cfg["decision"],
                   complete=complete, comparisons=[], sessions=[
                       dict(backend=r["backend"], started=r["started"], metadata=json.loads(r["metadata"]))
                       for r in db.execute("SELECT * FROM sessions")])
    rows = []
    for s in cfg["suites"]:
        group = [c for c in cases if c["suite"] == s["name"]]
        if not group:
            continue
        lines.extend(["", f"## {s['name']}", "",
                      "| Reference → candidate | Paired | Scores | Change | Gains / losses | Bootstrap p05 to p95 | Assessment |",
                      "|---|---:|---|---|---|---|---|"])
        for a, b in cfg["comparisons"]:
            stats, items = paired(db, a, b, s, group, results, cfg["decision"])
            rows.extend(items)
            summary["comparisons"].append(stats)
            scores = delta = flips = bounds = "—"
            if stats["paired"]:
                lo, hi = stats["bootstrap_p05_p95"]
                if s["mode"] == "generate":
                    scores = f"{stats['left_accuracy']:.2%} → {stats['right_accuracy']:.2%}"
                    delta = f"{stats['delta_pp']:+.2f} pp"
                    flips = f"{stats['gains']} / {stats['losses']}"
                    bounds = f"{lo:.2f} to {hi:.2f} pp"
                else:
                    scores = f"PPL {stats['left_ppl']:.3f} → {stats['right_ppl']:.3f}"
                    delta = f"{stats['relative_ppl_increase']:+.2%}"
                    bounds = f"{lo:.2%} to {hi:.2%}"
            lines.append(f"| {a} → {b} | {stats['paired']}/{len(group)} | {scores} | {delta} | "
                         f"{flips} | {bounds} | {stats['verdict']} |")
    out = root / "reports" / (args.suite or "_all")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (out / "report.md").write_text("\n".join(lines)+"\n")
    with (out / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    print(out / "report.md")
