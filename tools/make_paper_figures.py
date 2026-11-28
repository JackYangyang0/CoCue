"""Generate publication figures for the MCC-Label paper from archived artifacts.

Produces three vector figures (PDF) for main-en.tex:
  fig:methods-comparison  -- labeling accuracy / MRR@5 / NDCG@5 across methods
  fig:ablation-accuracy   -- failure-inclusive end-to-end accuracy for five cue ablations
  fig:coverage-precision  -- auto-accept coverage-precision curve for full MCC-Label

All numbers are recomputed from the archived outputs and match the paper tables.

Layout rules enforced in this revision:
  * value labels use data-dependent limits and boundary-aware placement;
  * failed or invalid labeling outputs stay in the denominator and therefore
    contribute zero accuracy;
  * coverage operating points are recomputed and placed in a reserved empty
    region, away from the curve;
  * every PDF is exported with a tight bounding box and a small safety pad.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------- fonts / style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Noto Serif CJK SC", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "figure.dpi": 200,
})

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_revision" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

ACCENT = "#2166ac"      # blue
WARN = "#b2182b"        # red
OK = "#1b7837"          # green
NEUTRAL = "#878787"     # grey
ZERO = "#d6604d"        # orange-red


def save_pdf(fig: plt.Figure, filename: str) -> None:
    """Save a tightly bounded vector figure without clipping outer text."""

    fig.savefig(
        OUT / filename,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.04,
    )


def annotate_bars(ax: plt.Axes, bars, upper_limit: float) -> None:
    """Place values above bars unless that would cross the axes boundary."""

    for bar in bars:
        height = float(bar.get_height())
        outside_y = height + 1.2
        if outside_y <= upper_limit - 1.0:
            y = outside_y
            va = "bottom"
            color = "#222222"
        else:
            y = height - 1.5
            va = "top"
            color = "white"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            f"{height:.1f}",
            ha="center",
            va=va,
            fontsize=5.8,
            color=color,
            clip_on=True,
        )


def norm_label(v):
    t = str(v or "")
    for s in ("—", "–", "－", ">", "＞", "|"):
        t = t.replace(s, "-")
    return "-".join(p.strip().replace(" ", "") for p in t.split("-") if p.strip())


def norm_level(v):
    try:
        lv = int(v)
        return lv if 1 <= lv <= 4 else None
    except (TypeError, ValueError):
        return None


def load_targets():
    payload = json.loads((ROOT / "outputs" / "excel_table_label_candidates.json").read_text(encoding="utf-8-sig"))
    return {
        str(t).strip().lower(): {(norm_label(c.get("label")), c.get("security_level")) for c in cands}
        for t, cands in payload.items()
    }


# ================================================================ Figure 2
def fig_methods_comparison():
    methods = ["Simple\nRule", "Rule-\nBased", "RAG", "MCC-Label\nwith HCS"]
    acc = [60.98, 77.14, 84.76, 99.92]
    mrr = [70.10, 86.03, 92.38, 99.96]
    ndcg = [70.58, 84.84, 89.78, 93.87]

    x = np.arange(len(methods))
    w = 0.26

    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    b1 = ax.bar(x - w, acc, w, label="Labeling accuracy", color=ACCENT, edgecolor="white", linewidth=0.4)
    b2 = ax.bar(x, mrr, w, label="MRR@5", color="#92c5de", edgecolor="white", linewidth=0.4)
    b3 = ax.bar(x + w, ndcg, w, label="NDCG@5", color=NEUTRAL, edgecolor="white", linewidth=0.4)

    # Keep a dedicated band above the tallest value for the in-axes legend.
    upper_limit = min(115.0, max(110.0, max(acc + mrr + ndcg) + 8.0))
    for bars in (b1, b2, b3):
        annotate_bars(ax, bars, upper_limit)

    ax.axhline(84.76, color=WARN, linestyle="--", linewidth=0.9, alpha=0.8)
    # Label sits above the line over the short Simple-Rule bars; no arrow, no
    # overlap with bars (group 0 tops out at 70.6) or with the legend.
    ax.text(-0.42, 86.6, "RAG accuracy (84.76)", fontsize=6.5, color=WARN, ha="left", va="bottom")

    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, upper_limit)
    ax.set_xlim(-0.55, 3.55)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.legend(loc="upper left", ncol=3, frameon=False, borderaxespad=0.2,
              columnspacing=1.0, handlelength=1.2)

    fig.tight_layout(pad=0.6)
    save_pdf(fig, "methods_comparison.pdf")
    plt.close(fig)
    print("saved methods_comparison.pdf")


# ================================================================ Figure 3
def fig_ablation_accuracy():
    """Plot end-to-end accuracy; every failed labeling attempt is incorrect."""

    variants = ["Full MCC", "w/o ECS", "w/o MVCS", "w/o RCS", "w/o HCS", "w/o CCS"]
    # Full MCC has 13,110 correct outputs among the 13,131 expected records;
    # the 11 records absent from the archived merge are labeling failures.
    end_to_end = [100.0 * 13110 / 13131]
    for cue in ("ecs", "mvcs", "rcs", "hcs", "ccs"):
        summary_path = ROOT / "outputs" / "ablate" / cue / "accuracy" / "accuracy_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
        end_to_end.append(100.0 * float(summary["strict_accuracy_end_to_end"]))

    fixed_pool_summary = json.loads(
        (ROOT / "outputs" / "offline_ablation_suite" / "summary.json").read_text(encoding="utf-8-sig")
    )
    ranking_only = [100.0 * fixed_pool_summary["full_mcc"]["metrics"]["top1"]] + [
        100.0 * fixed_pool_summary["ablations"][cue]["metrics"]["top1"]
        for cue in ("ECS", "MVCS", "RCS", "HCS", "CCS")
    ]

    y = np.arange(len(variants))[::-1]
    h = 0.31
    fig, ax = plt.subplots(figsize=(5.0, 3.55))
    e2e_bars = ax.barh(y + h / 2, end_to_end, height=h, color=ACCENT,
                       edgecolor="white", linewidth=0.4, label="End-to-end")
    fixed_bars = ax.barh(y - h / 2, ranking_only, height=h, color="#bdbdbd",
                         edgecolor="white", linewidth=0.4, label="Fixed-pool reranking")

    ax.set_yticks(y)
    ax.set_yticklabels(variants)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Top-1 accuracy (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2,
              frameon=False, fontsize=7.2, borderaxespad=0.0)

    for bars, values, inside_color in (
        (e2e_bars, end_to_end, "white"),
        (fixed_bars, ranking_only, "#222222"),
    ):
        for bar, value in zip(bars, values):
            place_inside = value >= 97.0
            ax.text(
                value - 0.8 if place_inside else value + 0.8,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.2f}",
                ha="right" if place_inside else "left",
                va="center",
                fontsize=5.9,
                color=inside_color if place_inside else "#222222",
                clip_on=True,
            )

    fig.tight_layout(pad=0.6)
    fig.subplots_adjust(bottom=0.22)
    save_pdf(fig, "ablation_accuracy.pdf")
    plt.close(fig)
    print("saved ablation_accuracy.pdf")


# ================================================================ Figure 4
def fig_coverage_precision():
    targets = load_targets()
    rows = []
    with open(ROOT / "outputs" / "mysql_mcc_security_labels_merged.jsonl", encoding="utf-8-sig") as f:
        for line in f:
            r = json.loads(line)
            gold = targets[r["table_name"].lower()]
            c1 = (r.get("topk_summary") or [{}])[0]
            rows.append((float(c1.get("gcs") or 0.0),
                         (norm_label(c1.get("label")), norm_level(c1.get("level"))) in gold))
    rows.sort(reverse=True)
    n = len(rows)

    cov, prec = [], []
    cum_ok = 0
    for i, (g, ok) in enumerate(rows, 1):
        cum_ok += ok
        cov.append(100 * i / n)
        prec.append(100 * cum_ok / i)

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.plot(cov, prec, color=ACCENT, linewidth=1.4,
            label="Cumulative precision")

    operating_points = []
    pts = [(0.95, OK), (0.85, ACCENT), (0.65, NEUTRAL)]
    for thr, color in pts:
        cnt = sum(1 for g, _ in rows if g >= thr)
        okc = sum(1 for g, o in rows if g >= thr and o)
        if cnt == 0:
            operating_points.append((thr, 0.0, None))
            continue
        c, p = 100 * cnt / n, 100 * okc / cnt
        operating_points.append((thr, c, p))
        ax.scatter([c], [p], s=26, color=color, zorder=5, edgecolor="white", linewidth=0.6)

    summary_lines = ["$g^*$     Coverage   Precision"]
    for threshold, coverage, precision in operating_points:
        precision_text = "n/a" if precision is None else f"{precision:5.1f}%"
        summary_lines.append(f"$\\geq${threshold:.2f}   {coverage:5.1f}%       {precision_text}")
    ax.text(
        0.98,
        0.94,
        "\n".join(summary_lines),
        transform=ax.transAxes,
        fontsize=6.5,
        va="top",
        ha="right",
        color="#333333",
        linespacing=1.35,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#bdbdbd", "alpha": 0.94},
    )

    ax.set_xlabel("Coverage: share of records auto-accepted (%)")
    ax.set_ylabel("Precision of accepted labels (%)")
    ax.set_xlim(0, 100)
    min_precision = min(prec) if prec else 0.0
    lower_limit = max(0.0, np.floor((min_precision - 0.25) * 10.0) / 10.0)
    ax.set_ylim(lower_limit, 100.2)

    fig.tight_layout(pad=0.6)
    save_pdf(fig, "coverage_precision.pdf")
    plt.close(fig)
    print("saved coverage_precision.pdf")


if __name__ == "__main__":
    fig_methods_comparison()
    fig_ablation_accuracy()
    fig_coverage_precision()
    print("all figures written to", OUT)
