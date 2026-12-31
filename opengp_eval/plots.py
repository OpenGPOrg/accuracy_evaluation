"""Automated publication-ready plots for OpenGP evaluation reports (Phase 6)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re

import numpy as np


def _load_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _tensor_sort_key(name: str) -> tuple[int, int, str]:
    if name == "embedding":
        return (0, 0, name)
    m = re.fullmatch(r"block_(\d+)", name)
    if m:
        return (1, int(m.group(1)), name)
    if name == "final_norm":
        return (2, 0, name)
    if name == "logits":
        return (3, 0, name)
    return (4, 0, name)


def plot_layer_divergence(
    summary: dict,
    out_path: Path,
    partition_cuts: list[int] | None = None,
) -> Path | None:
    """Plot layer-wise RMSE and cosine similarity across all trace comparisons."""
    plt = _load_matplotlib()
    comps = [c for c in summary.get("comparisons", []) if c.get("tensor_case_means")]
    if not comps:
        return None

    fig, (ax_rmse, ax_cos) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    for comp in comps:
        tmeans = comp["tensor_case_means"]
        order = sorted(tmeans.keys(), key=_tensor_sort_key)
        x = np.arange(len(order))
        rmse = [tmeans[t].get("rmse", np.nan) for t in order]
        cos = [tmeans[t].get("cosine", np.nan) for t in order]
        label = f"{comp['reference']} -> {comp['candidate']}"
        ax_rmse.plot(x, rmse, marker="o", linewidth=1.6, label=label)
        ax_cos.plot(x, cos, marker="o", linewidth=1.6, label=label)
        if partition_cuts:
            for cut in partition_cuts:
                tag = f"block_{cut}"
                if tag in order:
                    idx = order.index(tag)
                    ax_rmse.axvline(idx, color="#888888", linestyle="--", linewidth=0.9, alpha=0.6)
                    ax_cos.axvline(idx, color="#888888", linestyle="--", linewidth=0.9, alpha=0.6)
        ax_cos.set_xticks(x)
        ax_cos.set_xticklabels(order, rotation=25, ha="right")

    ax_rmse.set_ylabel("Mean RMSE")
    ax_rmse.set_title("Layer-wise Divergence vs Reference")
    ax_rmse.grid(True, alpha=0.3)
    ax_rmse.legend(fontsize=8)
    ax_cos.set_ylabel("Cosine Similarity")
    ax_cos.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_context_scaling(cases_csv: Path, out_path: Path) -> Path | None:
    """Plot |ΔNLL/token| vs sequence length bucket from cases.csv when available."""
    if not cases_csv.is_file():
        return None
    plt = _load_matplotlib()
    groups: dict[str, list[tuple[int, float]]] = {}
    with cases_csv.open() as f:
        for row in csv.DictReader(f):
            if not row.get("tokens") or not row.get("left_nll") or not row.get("right_nll"):
                continue
            toks = int(row["tokens"])
            dnll = abs(float(row["right_nll"]) - float(row["left_nll"])) / max(toks, 1)
            label = f"{row['reference']} -> {row['candidate']}"
            groups.setdefault(label, []).append((toks, dnll))
    if not groups:
        return None

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for label, pts in groups.items():
        pts.sort(key=lambda t: t[0])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.scatter(xs, ys, s=22, alpha=0.75, label=label)
    ax.set_xlabel("Scored Tokens per Case")
    ax.set_ylabel("|Δ NLL / token| (nats)")
    ax.set_title("Numerical Error vs Sequence Length")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_compression_pareto(
    replay_json: dict | None,
    out_path: Path,
    summary: dict | None = None,
) -> Path | None:
    """Plot compression savings (%) vs reconstruction RMSE (or ΔPPL)."""
    plt = _load_matplotlib()
    if replay_json and replay_json.get("codecs"):
        fig, ax = plt.subplots(figsize=(8.5, 5.0))
        xs, ys, labels = [], [], []
        for codec, info in replay_json["codecs"].items():
            xs.append(info["savings_pct"])
            ys.append(max(info["mean_rmse"], 1e-12))
            labels.append(codec)
        ax.scatter(xs, ys, s=55, color="#1f77b4", zorder=3)
        for x, y, lbl in zip(xs, ys, labels):
            ax.annotate(lbl, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
        ax.set_yscale("log")
        ax.set_xlabel("Communication Savings (%)")
        ax.set_ylabel("Mean Reconstruction RMSE (log scale)")
        ax.set_title("Activation Compression Pareto Frontier (Offline Replay)")
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    if summary:
        pts = [
            (c["candidate"], c.get("relative_ppl_increase", 0.0) * 100.0)
            for c in summary.get("comparisons", [])
            if "relative_ppl_increase" in c
        ]
        if not pts:
            return None
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        names = [p[0] for p in pts]
        deltas = [p[1] for p in pts]
        ax.bar(np.arange(len(names)), deltas, color="#2ca02c")
        ax.axhline(0.0, color="#333333", linewidth=0.8)
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_ylabel("Relative PPL Change (%)")
        ax.set_title("Perplexity Shift Across Backends")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path
    return None


def plot_stage_accumulation(cfg: dict, summary: dict, out_path: Path) -> Path | None:
    """Plot final-norm RMSE / ΔPPL grouped by distributed stage count."""
    plt = _load_matplotlib()
    stages_map = {
        b["name"]: b.get("deployment", {}).get("stages", 1)
        for b in cfg.get("backends", [])
    }
    pts = []
    for c in summary.get("comparisons", []):
        if "relative_ppl_increase" not in c:
            continue
        st = stages_map.get(c["candidate"], 1)
        rmse = c.get("tensor_case_means", {}).get("final_norm", {}).get("rmse")
        pts.append((c["candidate"], st, abs(c["relative_ppl_increase"]) * 100.0, rmse))
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    xs = [p[1] for p in pts]
    ys = [p[3] if p[3] is not None else p[2] for p in pts]
    ylabel = "Final-Norm RMSE" if any(p[3] is not None for p in pts) else "|Δ PPL| (%)"
    ax.scatter(xs, ys, s=60, color="#d62728", zorder=3)
    for (name, x, _, _), y in zip(pts, ys):
        ax.annotate(name, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xticks(sorted(set(xs)))
    ax.set_xlabel("Pipeline Stages")
    ax.set_ylabel(ylabel)
    ax.set_title("Error vs Distributed Stage Count")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_report_plots(
    out_dir: Path,
    cfg: dict,
    summary: dict,
    replay_json_path: Path | None = None,
    partition_cuts: list[int] | None = None,
) -> list[str]:
    """Generate all available publication plots into out_dir/plots/."""
    try:
        _load_matplotlib()
    except ImportError:
        print("Warning: matplotlib is not installed; skipping --plots (install opengp-eval[plots]).")
        return []

    plots_dir = out_dir / "plots"
    created: list[str] = []

    p1 = plot_layer_divergence(summary, plots_dir / "layer_divergence.png", partition_cuts=partition_cuts)
    if p1:
        created.append(str(p1))

    p2 = plot_context_scaling(out_dir / "cases.csv", plots_dir / "context_scaling.png")
    if p2:
        created.append(str(p2))

    replay_data = json.loads(replay_json_path.read_text()) if (replay_json_path and replay_json_path.is_file()) else None
    p3 = plot_compression_pareto(replay_data, plots_dir / "compression_pareto.png", summary=summary)
    if p3:
        created.append(str(p3))

    p4 = plot_stage_accumulation(cfg, summary, plots_dir / "stage_accumulation.png")
    if p4:
        created.append(str(p4))

    return created
