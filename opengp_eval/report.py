"""Offline paired analysis. Never query a backend while generating a report."""
import csv
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from .config import encode, parse, require
from .numerical import find_first_divergence
from .runner import read_response_bytes, verify
from .statistics import (
    holm_bonferroni,
    mcnemar_exact,
    non_inferiority_verdict,
    paired_bootstrap_ci,
    paired_proportion_score_ci,
)
from .trace import arrays, compare


def answer(row, case, suite, root: Path | None = None):
    obj = json.loads(read_response_bytes(row, root))
    if suite["mode"] == "loglikelihood":
        metric = suite.get("metric", "acc_norm")
        pred_key = "pred_acc" if metric == "acc" else "pred_acc_norm"
        margin_key = "margin_acc" if metric == "acc" else "margin_acc_norm"
        pred = int(obj[pred_key])
        gold = int(case["gold_index"])
        return dict(
            text=str(pred),
            correct=pred == gold,
            correct_acc=int(obj["pred_acc"]) == gold,
            correct_acc_norm=int(obj["pred_acc_norm"]) == gold,
            margin=float(obj[margin_key]),
            invalid=False,
            finish="loglikelihood",
            seconds=row["elapsed"],
        )
    choice = obj["choices"][0]
    text = choice["message"]["content"]
    value = parse(text, suite["scorer"])
    gold = parse(case["expected"], suite["scorer"])
    require(gold is not None, f"Invalid expected answer for {case['id']}")
    return dict(text=text, correct=value == gold, invalid=value is None,
                finish=choice.get("finish_reason"), seconds=row["elapsed"],
                usage=obj.get("usage", {}))


def interval(values, cfg, trace, clusters=None):
    return paired_bootstrap_ci(
        values,
        replicates=cfg["bootstrap_replicates"],
        seed=cfg["seed"],
        trace=trace,
        clusters=clusters,
        alpha=0.05,
    )


def paired(db, left, right, suite, cases, results, decision,
           root: Path | None = None, integrity_errors: list[str] | None = None):
    trace = suite["mode"] == "forced_tokens"
    stats = dict(suite=suite["name"], reference=left, candidate=right, expected=len(cases))
    rows, values, clusters = [], [], []
    losses = gains = both_ok = both_wrong = identical = 0
    nll = [0.0, 0.0]
    tokens = 0
    has_clusters = False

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
            verify(item, root)
        cluster_id = case.get("doc_id") or case.get("stratum")
        if cluster_id is not None:
            has_clusters = True
        clusters.append(cluster_id if cluster_id is not None else case["id"])

        if trace:
            a, b = [arrays(read_response_bytes(item, root), case, suite) for item in pair]
            metrics = compare(a, b, suite)
            na, nb = [-float(z["target_logprobs"].sum(dtype=float)) for z in (a, b)]
            n = len(case["positions"])
            values.append((nb - na, n))
            tokens += n
            nll[0] += na
            nll[1] += nb
            div = find_first_divergence(
                metrics,
                max_rel_l2=decision.get("max_rel_l2") or 1e-2,
                min_cosine=decision.get("min_cosine") or 0.999,
                max_kl=decision.get("max_logit_kl") or 1e-2,
            )
            row.update(left_nll=na, right_nll=nb, tokens=n, tensors=encode(metrics),
                       first_divergence=div["tensor"] if div else "")
        else:
            a, b = [answer(item, case, suite, root) for item in pair]
            for label, item in zip(("left", "right"), (a, b)):
                for k, v in item.items():
                    row[label + "_" + k] = encode(v) if isinstance(v, dict) else v
            delta = int(b["correct"]) - int(a["correct"])
            values.append(delta)
            if a["correct"] and b["correct"]:
                both_ok += 1
            elif delta < 0:
                losses += 1
            elif delta > 0:
                gains += 1
            else:
                both_wrong += 1
            identical += int(a["text"] == b["text"])
            row["gold"] = str(case["gold_index"]) if suite["mode"] == "loglikelihood" else case["expected"]

    n = len(values)
    stats["paired"] = n
    stats["verdict"] = "INVALID" if integrity_errors else ("incomplete" if n < len(cases) else "descriptive")
    if integrity_errors:
        stats["integrity_errors"] = list(integrity_errors)
    if not n:
        return stats, rows

    matched = [r for r in rows if r["left_state"] == r["right_state"] == "ok"]
    use_clusters = clusters if has_clusters else None

    if trace:
        stats.update(
            tokens=tokens,
            left_ppl=math.exp(nll[0] / tokens),
            right_ppl=math.exp(nll[1] / tokens),
            relative_ppl_increase=math.expm1((nll[1] - nll[0]) / tokens),
        )
        stats["tensor_case_means"] = {}
        for key in suite.get("tensors", []):
            records = [json.loads(r["tensors"])[key] for r in matched]
            agg = {}
            for mkey in records[0]:
                vals = [rec[mkey] for rec in records if rec[mkey] is not None]
                agg[mkey] = float(np.mean(vals)) if vals else None
            stats["tensor_case_means"][key] = agg
        div_summary = find_first_divergence(
            stats["tensor_case_means"],
            max_rel_l2=decision.get("max_rel_l2") or 1e-2,
            min_cosine=decision.get("min_cosine") or 0.999,
            max_kl=decision.get("max_logit_kl") or 1e-2,
        )
        stats["first_divergence"] = div_summary["tensor"] if div_summary else None
        margin = decision.get("max_relative_ppl_increase")
        lo, hi = interval(values, decision, trace=True, clusters=use_clusters)
        stats["bootstrap_p05_p95"] = [lo, hi]
        stats["verdict"] = non_inferiority_verdict(
            n, len(cases), lo, hi, margin, trace=True,
            integrity_errors=integrity_errors,
            min_samples=decision.get("min_samples", 30),
        )
    else:
        mc = mcnemar_exact(gains, losses)
        score_ci = paired_proportion_score_ci(both_ok, gains, losses, both_wrong, one_sided_alpha=0.05)
        boot_ci = interval(values, decision, trace=False, clusters=use_clusters)
        stats.update(
            both_correct=both_ok,
            both_wrong=both_wrong,
            gains=gains,
            losses=losses,
            identical=identical,
            delta_pp=100.0 * (gains - losses) / n,
            mcnemar=mc,
            bootstrap_p05_p95=boot_ci,
            score_ci_p05_p95=score_ci,
        )
        for side in ("left", "right"):
            stats[side + "_accuracy"] = sum(r[side + "_correct"] for r in matched) / n
            stats[side + "_invalid"] = sum(r[side + "_invalid"] for r in matched)
            stats[side + "_latency_s_p50_p95"] = np.quantile(
                [r[side + "_seconds"] for r in matched], [0.5, 0.95]).tolist()
        margin = decision.get("max_accuracy_drop_pp")
        # Use Tango score interval when bootstrap is degenerate/sparse (<5 gains or losses)
        ci_lo, ci_hi = score_ci if (boot_ci[0] == boot_ci[1] or min(gains, losses) < 5) else boot_ci
        stats["primary_ci_p05_p95"] = [ci_lo, ci_hi]
        stats["verdict"] = non_inferiority_verdict(
            n, len(cases), ci_lo, ci_hi, margin, trace=False,
            integrity_errors=integrity_errors,
            min_samples=decision.get("min_samples", 30),
        )
    return stats, rows


def _format_matrix_section(cfg, summary) -> list[str]:
    """Render the unified research evaluation matrix table from v2.txt."""
    ref = cfg["reference"]
    cands = [b["name"] for b in cfg["backends"] if b["name"] != ref]
    if not cands:
        return []
    by_cand = {c: {"tasks": []} for c in cands}
    for comp in summary["comparisons"]:
        if comp["reference"] == ref and comp["candidate"] in by_cand:
            c = comp["candidate"]
            if "left_ppl" in comp:
                # Keep tensor metrics from the suite that actually captured tensors (e.g. parity),
                # and perplexity from the largest token-count suite (e.g. ppl / WikiText-2).
                if comp.get("tensor_case_means"):
                    by_cand[c]["tensors"] = comp
                prev_ppl = by_cand[c].get("ppl")
                if prev_ppl is None or comp.get("tokens", 0) > prev_ppl.get("tokens", 0):
                    by_cand[c]["ppl"] = comp
            elif "left_accuracy" in comp:
                by_cand[c]["tasks"].append(comp)

    header = "| Metric | " + ref + " | " + " | ".join(cands) + " |"
    sep = "|---|---:|" + "---:|" * len(cands)
    lines = ["", "## Unified Evaluation Matrix (vs " + ref + ")", "", header, sep]

    def row_vals(label, ref_val, fn):
        vals = [fn(by_cand[c]) for c in cands]
        lines.append(f"| {label} | {ref_val} | " + " | ".join(vals) + " |")

    def _t(d, tensor, metric, fmt):
        tr = d.get("tensors")
        if not tr:
            return "—"
        m = tr.get("tensor_case_means", {}).get(tensor, {}).get(metric)
        return fmt.format(m) if m is not None else "—"

    def _pooled_task(d):
        tasks = d.get("tasks") or []
        if not tasks:
            return None
        n = sum(t["paired"] for t in tasks)
        if not n:
            return None
        left_ok = sum(t["both_correct"] + t["losses"] for t in tasks)
        right_ok = sum(t["both_correct"] + t["gains"] for t in tasks)
        return left_ok / n, right_ok / n, (right_ok - left_ok) * 100.0 / n, n

    ref_ppl = next((by_cand[c]["ppl"]["left_ppl"] for c in cands if "ppl" in by_cand[c]), None)
    pooled_ref = next((_pooled_task(by_cand[c]) for c in cands if _pooled_task(by_cand[c]) is not None), None)
    ref_acc_label = f"{pooled_ref[0]:.2%} (n={pooled_ref[3]})" if pooled_ref is not None else "—"

    row_vals("Embedding cosine", "Reference", lambda d: _t(d, "embedding", "cosine", "{:.6f}"))
    row_vals("Final hidden RMSE", "Reference", lambda d: _t(d, "final_norm", "rmse", "{:.5g}"))
    row_vals("Logit KL (nats)", "Reference", lambda d: _t(d, "logits", "kl", "{:.5g}"))
    row_vals("Logit JS (nats)", "Reference", lambda d: _t(d, "logits", "js", "{:.5g}"))
    row_vals("Top-1 agreement", "Reference", lambda d: _t(d, "logits", "top1", "{:.2%}"))
    row_vals("Top-5 overlap", "Reference", lambda d: _t(d, "logits", "top5", "{:.2%}"))
    row_vals("Top-10 overlap", "Reference", lambda d: _t(d, "logits", "top10", "{:.2%}"))
    row_vals("Perplexity", f"{ref_ppl:.3f}" if ref_ppl is not None else "—",
             lambda d: f"{d['ppl']['right_ppl']:.3f}" if "ppl" in d else "—")
    row_vals("Relative PPL increase", "Reference",
             lambda d: f"{d['ppl']['relative_ppl_increase']:+.3%}" if "ppl" in d else "—")
    row_vals("Task accuracy (pooled)", ref_acc_label,
             lambda d: f"{_pooled_task(d)[1]:.2%}" if _pooled_task(d) is not None else "—")
    row_vals("Accuracy delta (pp)", "Reference",
             lambda d: f"{_pooled_task(d)[2]:+.2f} pp" if _pooled_task(d) is not None else "—")
    row_vals("First divergence", "Reference",
             lambda d: ((d.get("tensors") or d.get("ppl") or {}).get("first_divergence") or "none")
             if ("tensors" in d or "ppl" in d) else "—")
    return lines


def report(root, db, cfg, cases, args):
    replicate = getattr(args, "replicate", 0)
    results = {}
    for row in db.execute(
        "SELECT id,backend,suite,item,state FROM attempts WHERE replicate=? ORDER BY id",
        (replicate,),
    ):
        results[row["backend"], row["suite"], row["item"]] = row
    names = [b["name"] for b in cfg["backends"]]
    coverage = {}
    sessions = [
        dict(backend=r["backend"], replicate=r["replicate"], started=r["started"],
             metadata=json.loads(r["metadata"]))
        for r in db.execute("SELECT * FROM sessions WHERE replicate=?", (replicate,))
    ]
    verified_backends = set()
    for s in sessions:
        md = s["metadata"]
        if md.get("evidence") or md.get("runtime_manifest") or md.get("trace_manifest"):
            verified_backends.add(s["backend"])

    lines = [
        f"# {cfg['experiment']} (replicate {replicate})",
        "",
        f"Cache policy: `{cfg['runner']['cache_policy']}`.",
        "",
        "## Coverage",
        "",
    ]
    for name in names:
        counts = Counter()
        for c in cases:
            item = results.get((name, c["suite"], c["id"]))
            counts[item["state"] if item else "pending"] += 1
        coverage[name] = dict(counts)
        msg = f"{name}  " + ", ".join(f"{v} {k}" for k, v in counts.items())
        print(msg)
        lines.append("- " + msg)
    unverified = [b["name"] for b in cfg["backends"]
                  if "evidence" not in b and b["name"] not in verified_backends]
    if unverified:
        lines.extend(["", "No deployment evidence or runtime manifest verified for: " + ", ".join(unverified) + "."])
    if args.command == "status":
        return
    complete = all(v.get("ok") == len(cases) for v in coverage.values())
    require(complete or args.partial, "Incomplete collection. Use report --partial for a preview.")
    if not complete:
        lines.insert(1, "\n**Partial report. Missing pairs are excluded.**")
    summary = dict(
        experiment=cfg["experiment"],
        replicate=replicate,
        model=cfg["model"],
        cache_policy=cfg["runner"]["cache_policy"],
        coverage=coverage,
        backends_without_evidence=unverified,
        decision=cfg["decision"],
        complete=complete,
        comparisons=[],
        sessions=sessions,
    )
    rows = []
    require_ev = bool(cfg["decision"].get("require_evidence", False))

    for s in cfg["suites"]:
        group = [c for c in cases if c["suite"] == s["name"]]
        if not group:
            continue
        lines.extend(["", f"## {s['name']}", ""])
        if s["mode"] in ("generate", "loglikelihood"):
            lines.extend([
                "| Reference → candidate | Paired | Scores | Change | Gains / losses | McNemar p | 90% CI (one-sided 95%) | Verdict |",
                "|---|---:|---|---|---|---|---|---|",
            ])
        else:
            lines.extend([
                "| Reference → candidate | Paired | Perplexity | Δ PPL | Logit KL / JS | Top-1 / 5 / 10 | 90% CI | First divergence | Verdict |",
                "|---|---:|---|---|---|---|---|---|---|",
            ])
        suite_comps = []
        for a, b in cfg["comparisons"]:
            integ_errs = []
            if require_ev:
                for side in (a, b):
                    if side in unverified:
                        integ_errs.append(f"unverified backend {side}")
            stats, items = paired(db, a, b, s, group, results, cfg["decision"],
                                  root=root, integrity_errors=integ_errs)
            rows.extend(items)
            suite_comps.append(stats)
            summary["comparisons"].append(stats)

        # Apply Holm-Bonferroni correction across task comparisons in this suite
        if s["mode"] in ("generate", "loglikelihood"):
            pvals = [st["mcnemar"]["p_two_sided"] if "mcnemar" in st else 1.0 for st in suite_comps]
            adj = holm_bonferroni(pvals)
            for st, p_adj in zip(suite_comps, adj):
                if "mcnemar" in st:
                    st["mcnemar"]["p_holm_adjusted"] = p_adj

        for st in suite_comps:
            a, b = st["reference"], st["candidate"]
            if s["mode"] in ("generate", "loglikelihood"):
                scores = delta = flips = p_str = bounds = "—"
                if st["paired"]:
                    lo, hi = st["primary_ci_p05_p95"]
                    scores = f"{st['left_accuracy']:.2%} → {st['right_accuracy']:.2%}"
                    delta = f"{st['delta_pp']:+.2f} pp"
                    flips = f"{st['gains']} / {st['losses']}"
                    p_str = f"{st['mcnemar']['p_two_sided']:.4g}"
                    bounds = f"{lo:.2f} to {hi:.2f} pp"
                lines.append(f"| {a} → {b} | {st['paired']}/{len(group)} | {scores} | {delta} | "
                             f"{flips} | {p_str} | {bounds} | {st['verdict']} |")
            else:
                ppl_s = delta = kl_js = topk = bounds = fdiv = "—"
                if st["paired"]:
                    lo, hi = st["bootstrap_p05_p95"]
                    ppl_s = f"{st['left_ppl']:.3f} → {st['right_ppl']:.3f}"
                    delta = f"{st['relative_ppl_increase']:+.3%}"
                    bounds = f"{lo:.3%} to {hi:.3%}"
                    fdiv = st.get("first_divergence") or "none"
                    lm = st.get("tensor_case_means", {}).get("logits")
                    if lm:
                        kl_js = f"{lm['kl']:.4g} / {lm['js']:.4g}"
                        topk = f"{lm['top1']:.1%} / {lm['top5']:.1%} / {lm['top10']:.1%}"
                lines.append(f"| {a} → {b} | {st['paired']}/{len(group)} | {ppl_s} | {delta} | "
                             f"{kl_js} | {topk} | {bounds} | {fdiv} | {st['verdict']} |")

    lines.extend(_format_matrix_section(cfg, summary))

    out = root / "reports" / (args.suite or "_all")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    with (out / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    if getattr(args, "plots", False):
        from .plots import generate_report_plots
        cuts = [int(x) for x in args.partition_cuts.split(",") if x.strip()] if getattr(args, "partition_cuts", None) else None
        replay_p = getattr(args, "replay_json", None)
        created = generate_report_plots(out, cfg, summary, replay_json_path=replay_p, partition_cuts=cuts)
        for p in created:
            print(p)
    print(out / "report.md")
