"""Reproduce CoCue experiment figures from the paper's verified metric snapshot.

Requires Python >=3.9, matplotlib, numpy, and pillow. Does not run models or
modify experiment results. By default, verify every raw source and gold hash.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
BLUE, GREEN, ORANGE = "#0072B2", "#00856A", "#C85416"
GRAY, LIGHT, INK = "#727B84", "#E4E8EC", "#23303D"
MODULES = ["ECS", "RCS", "MVCS", "CCS", "HCS"]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def verify_sources(data, root):
    sources = dict(data["sources"])
    sources["ground_truth"] = {"path": data["protocol"]["gold"],
                               "sha256": data["protocol"]["gold_sha256"]}
    checked = {}
    for key, source in sources.items():
        path = root / source["path"]
        actual = digest(path)
        if actual != source["sha256"]:
            raise ValueError(f"Source changed: {path}. Recompute metrics first.")
        checked[key] = {"path": str(path), "sha256": actual}
    return checked


def validate(data):
    n = data["protocol"]["expected_records"]
    for row in list(data["ablations"].values()) + list(data["baselines"].values()):
        assert row["n"] == n, "Denominators must match"
        assert 0 <= row["top1"] <= row["top3"] <= row["top5"] <= 1
        assert 0 <= row["rr5"] <= 1
    full = data["ablations"]["mcc_full"]
    assert sum(full["actions"].values()) == n
    f = data["full_analysis"]
    assert f["both_correct"] + f["both_wrong"] + f["corrections"] + f["harms"] == n
    for m in f["contributions"]["modules"].values():
        assert m["positive"] + m["negative"] + m["neutral"] == m["paired_records"] == n
    curve = full["threshold_curve"]
    assert all(a["threshold"] < b["threshold"] and a["accepted"] >= b["accepted"]
               for a, b in zip(curve, curve[1:]))
    for p in curve:
        assert np.isclose(p["coverage"], p["accepted"] / n)


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "xtick.labelsize": 8, "ytick.labelsize": 9, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": GRAY, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 300, "figure.facecolor": "white",
    })


def frame(ax, title, xlabel, xmax=105):
    ax.set_title(title, loc="left", pad=12)
    ax.set_xlabel(xlabel, labelpad=7)
    ax.set_xlim(0, xmax)
    ax.grid(axis="x", color=LIGHT, lw=.7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


class Output:
    def __init__(self, path):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)
        self.records, self.figures, self.qa = [], [], {}

    def values(self, figure, series, metric, value, unit):
        self.records.append(dict(figure=figure, series=series, metric=metric,
                                 value=value, unit=unit))

    def save(self, fig, name, caption):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = fig.bbox
        outside = []
        for text in fig.findobj(matplotlib.text.Text):
            if text.get_visible() and text.get_text():
                box = text.get_window_extent(renderer)
                if box.width and box.height and (box.x0 < -2 or box.y0 < -2
                        or box.x1 > bounds.x1 + 2 or box.y1 > bounds.y1 + 2):
                    outside.append(text.get_text())
        if outside:
            raise ValueError(f"Text outside figure {name}: {outside}")
        for suffix in ("pdf", "svg", "png"):
            fig.savefig(self.path / f"{name}.{suffix}", dpi=300,
                        bbox_inches="tight", pad_inches=.08)
        self.qa[name] = {"out_of_canvas_text": outside,
                         "width_inches": fig.get_figwidth(),
                         "height_inches": fig.get_figheight()}
        self.figures.append((name, caption))
        plt.close(fig)
        print(f"Generated {name}", flush=True)


def effectiveness(d, out):
    name = "rq1_labeling_effectiveness"
    rows = [d["baselines"][k] for k in ["simple_rule_based", "rule_based", "rag"]]
    rows += [d["ablations"]["mcc_full"]]
    labels = ["Simple Rule", "Rule-Based", "RAG", "CoCue"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained",
                             gridspec_kw={"width_ratios": [1.22, 1]})
    ax = axes[0]
    y = np.arange(4)
    for offset, metric, label, color, marker in [
            (-.21, "top1", "Top-1", BLUE, "o"),
            (0, "top3", "Top-3", ORANGE, "s"),
            (.21, "top5", "Top-5", GREEN, "^")]:
        values = np.array([r[metric] for r in rows]) * 100
        ax.scatter(values, y + offset, c=color, marker=marker, s=24, label=label, zorder=3)
        for i, value in enumerate(values):
            out.values(name, labels[i], label, value, "%")
            if metric == "top1":
                ax.annotate(f"{value:.2f}", (value, y[i] + offset),
                            xytext=(-5, -2), textcoords="offset points",
                            ha="right", va="top", fontsize=8, color=BLUE)
    ax.set_yticks(y, labels)
    ax.set_ylim(3.6, -.65)
    frame(ax, "(a) Joint category/grade accuracy", "Accuracy (%)", 106)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.08), ncol=3, frameon=False,
              columnspacing=.7, handletextpad=.25)
    ax = axes[1]
    values = [r["rr5"] for r in rows]
    ax.barh(y, values, color=[GRAY, GRAY, BLUE, GREEN], height=.48)
    for yi, value in zip(y, values):
        ax.text(value - .035, yi, f"{value:.4f}", va="center", ha="right", color="white", fontsize=9)
        out.values(name, labels[yi], "MRR@5", value, "[0,1]")
    ax.set_yticks(y, labels)
    ax.set_ylim(3.6, -.65)
    frame(ax, "(b) Ranking quality", "MRR@5", 1.04)
    ax.set_xticks([0, .25, .5, .75, 1])
    out.save(fig, name, "Joint labeling effectiveness and ranking quality on the same records. "
             "Top-k requires an admissible category/grade pair; MRR is truncated at five.")


def grade_accuracy(d, out):
    name = "rq1_security_grade"
    labels = ["LLM Direct", "Simple Rule", "Rule-Based", "RAG", "CoCue"]
    rows = [d["baselines"][k] for k in ["llm_direct", "simple_rule_based", "rule_based", "rag"]]
    rows += [d["ablations"]["mcc_full"]]
    fig, ax = plt.subplots(figsize=(3.55, 2.7), layout="constrained")
    values = [100 * r["level"] for r in rows]
    ax.barh(labels, values, color=[ORANGE, GRAY, GRAY, BLUE, GREEN], height=.52)
    for y, v in enumerate(values):
        ax.text(v - 3 if v > 10 else 3, y, f"{v:.2f}%", va="center",
                ha="right" if v > 10 else "left", color="white" if v > 10 else ORANGE)
        out.values(name, labels[y], "Security-grade accuracy", v, "%")
    ax.invert_yaxis()
    frame(ax, "Security-grade accuracy", "Accuracy (%)", 104)
    ax.set_xticks([0, 25, 50, 75, 100])
    out.save(fig, name, "Security-grade accuracy. All records remain in the denominator, "
             "including LLM Direct's failed grade predictions. This metric evaluates grades separately from categories.")


def candidates(d, out):
    name = "rq2_candidate_selection"
    retrieval = d["full_analysis"]["retrieval"]
    stages = retrieval["stages"]
    keys = ["ECS", "RCS", "FUSED"]
    labels = ["Semantic retrieval", "Selected rules", "Fused pool", "CoCue ranking"]
    top1 = [100 * retrieval["common_budget_curve"]["1"][k] for k in keys]
    top1 += [100 * d["full_analysis"]["full"]["top1_accuracy"]]
    coverage = [100 * stages[k]["recall_all_records"] for k in keys]
    coverage += [100 * d["full_analysis"]["candidate_recall"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained",
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    y = np.arange(4)
    ax.hlines(y, top1, coverage, colors=LIGHT, linewidth=3)
    ax.scatter(coverage, y, s=65, facecolors="none", edgecolors=GRAY, marker="o", label="Pool coverage", zorder=3)
    ax.scatter(top1, y, s=30, c=[BLUE, BLUE, BLUE, GREEN], marker="D", label="Top-1", zorder=4)
    for i, value in enumerate(top1):
        ax.annotate(f"{value:.2f}%", (value, i), xytext=(-4, 7), textcoords="offset points",
                    ha="right", fontsize=8, color=GREEN if i == 3 else BLUE)
        out.values(name, labels[i], "Top-1", value, "%")
        out.values(name, labels[i], "Pool coverage", coverage[i], "%")
    ax.set_yticks(y, labels)
    ax.set_ylim(3.6, -.7)
    frame(ax, "(a) Coverage and selection", "Records with an admissible pair (%)", 106)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.legend(loc="lower left", bbox_to_anchor=(-.03, 1.08), frameon=False, ncol=2)
    ax = axes[1]
    sizes = [stages[k]["mean_returned_candidates"] for k in keys]
    ax.barh(np.arange(3), sizes, color=[BLUE, ORANGE, GREEN], height=.5)
    for i, size in enumerate(sizes):
        ax.text(size + .14, i, f"{size:.2f}", va="center", fontsize=9)
        out.values(name, labels[i], "Mean candidate count", size, "candidates/record")
    ax.set_yticks(np.arange(3), ["Semantic", "Rules", "Fused"])
    ax.set_ylim(2.65, -.65)
    frame(ax, "(b) Retained candidates", "Mean candidate count", 8)
    ax.set_xticks([0, 2, 4, 6, 8])
    out.save(fig, name, "Coverage, Top-1 selection, and mean candidate count in the full run. "
             "The fused pool and CoCue ranking contain the same candidates. Coverage is evaluated over each complete list.")


def fixed_pool(d, out):
    name = "rq3_fixed_pool"
    f = d["full_analysis"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
    ax = axes[0]
    labels = ["ECS + RCS", "CoCue"]
    values = [100 * f["ecs_rcs_baseline"]["top1_accuracy"], 100 * f["full"]["top1_accuracy"]]
    ax.barh(labels, values, height=.45, color=[BLUE, GREEN])
    for i, value in enumerate(values):
        ax.text(value - 3, i, f"{value:.2f}%", va="center", ha="right", color="white")
        out.values(name, labels[i], "Top-1", value, "%")
    ax.invert_yaxis()
    frame(ax, "(a) Fixed-pool comparison", "Joint Top-1 accuracy (%)", 104)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax = axes[1]
    events = ["Corrected", "Changed to incorrect", "Correct in both"]
    counts = [f["corrections"], f["harms"], f["both_correct"]]
    ax.barh(events, counts, height=.48, color=[GREEN, ORANGE, GRAY])
    for i, count in enumerate(counts):
        ax.text(count + 180, i, f"{count:,}", va="center", fontsize=9)
        out.values(name, events[i], "Winner transitions", count, "records")
    ax.invert_yaxis()
    frame(ax, "(b) Winner transitions", "Number of records", max(counts) * 1.24)
    ax.set_xticks([0, 5000, 10000], ["0", "5,000", "10,000"])
    out.save(fig, name, "Fixed-pool replay comparing ECS+RCS scoring with full consistency scoring. "
             "Candidate availability and LLM responses are held fixed. Corrections and harms refer to joint category/grade admissibility.")


def ablations(d, out):
    name = "rq3_module_removal"
    keys = ["mcc_full"] + ["mcc_without_" + m.lower() for m in MODULES]
    labels = ["Full CoCue"] + ["w/o " + m for m in MODULES]
    rows = [d["ablations"][k] for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), layout="constrained")
    y = np.arange(len(rows))
    ax = axes[0]
    rr = [r["rr5"] for r in rows]
    ax.axvline(1, color=GRAY, linestyle=":", lw=1)
    ax.scatter(rr, y, c=[GREEN] + [BLUE] * 5, s=30, zorder=3)
    for i, value in enumerate(rr):
        ax.annotate(f"{value:.6f}", (value, i), xytext=(-6, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8)
        out.values(name, labels[i], "MRR@5", value, "[0,1]")
        out.values(name, labels[i], "Top-1", 100 * rows[i]["top1"], "%")
    ax.set_yticks(y, labels)
    ax.set_ylim(5.6, -.6)
    frame(ax, "(a) Reciprocal rank", "MRR@5 (detail range)", 1.003)
    ax.set_xlim(.965, 1.003)
    ax.set_xticks([.97, .98, .99, 1.0], ["0.97", "0.98", "0.99", "1.00"])
    ax = axes[1]
    errors = [r["n"] - r["top1_correct"] for r in rows]
    ax.barh(y, errors, height=.48, color=[GREEN] + [ORANGE] * 5)
    for i, value in enumerate(errors):
        ax.text(value + 10, i, str(value), va="center", fontsize=9)
        out.values(name, labels[i], "Top-1 errors", value, "records")
    ax.set_yticks(y, labels)
    ax.set_ylim(5.6, -.6)
    frame(ax, "(b) Top-1 errors", "Number of records", max(100, max(errors) * 1.16))
    ax.set_xticks([0, 200, 400, 600])
    out.save(fig, name, "Separate end-to-end module-removal runs under the neutral-one protocol. "
             "The MRR panel uses a labeled detail range; the error-count panel starts at zero. "
             "Each configuration has one execution, and all runs reach 100 percent Top-3 and Top-5 accuracy.")


def contributions(d, out):
    name = "rq3_cue_contributions"
    rows = d["full_analysis"]["contributions"]["modules"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
    y = np.arange(5)
    ax = axes[0]
    left = np.zeros(5)
    for key, label, color, hatch in [("positive_ratio", "Positive", BLUE, ""),
                                   ("neutral_ratio", "Neutral", LIGHT, ".."),
                                   ("negative_ratio", "Negative", ORANGE, "//")]:
        values = np.array([rows[m][key] * 100 for m in MODULES])
        ax.barh(y, values, left=left, color=color, edgecolor="white", height=.58,
                hatch=hatch, linewidth=.5, label=label)
        for i, value in enumerate(values):
            if value >= 12:
                ax.text(left[i] + value / 2, i, f"{value:.1f}", va="center", ha="center",
                        color=INK if key == "neutral_ratio" else "white", fontsize=8)
            out.values(name, MODULES[i], label + " margin frequency", value, "%")
        left += values
    ax.set_yticks(y, MODULES)
    ax.set_ylim(4.6, -.6)
    frame(ax, "(a) Sign of the cue contribution", "Records (%)", 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.legend(loc="lower left", bbox_to_anchor=(-.03, 1.08), frameon=False, ncol=3,
              columnspacing=.8, handlelength=1.4)
    ax = axes[1]
    values = [rows[m]["mean_margin_contribution"] for m in MODULES]
    ax.barh(y, values, height=.5, color=[BLUE if v >= 0 else ORANGE for v in values])
    ax.axvline(0, color=GRAY, lw=1)
    for i, value in enumerate(values):
        ax.text(value + (.003 if value >= 0 else -.003), i, f"{value:+.4f}", va="center",
                ha="left" if value >= 0 else "right", fontsize=8)
        out.values(name, MODULES[i], "Mean signed GCS margin", value, "GCS score")
    ax.set_yticks(y, MODULES)
    ax.set_ylim(4.6, -.6)
    frame(ax, "(b) Mean margin contribution", "Mean signed GCS-margin contribution", .095)
    ax.set_xlim(-.047, .095)
    ax.set_xticks([-.04, 0, .04, .08])
    out.save(fig, name, "Cue contributions to the GCS margin between the highest-scoring admissible candidate "
             "and its highest-scoring inadmissible rival in the full run. Positive values favor the admissible candidate. "
             "Margin contributions measure score separation, separately from changes in Top-1 accuracy.")


def acceptance(d, out):
    name = "rq4_acceptance_workload"
    row = d["ablations"]["mcc_full"]
    curve = row["threshold_curve"]
    lookup = {round(p["threshold"], 2): p for p in curve}
    old = d["protocol"]["saved_routing_thresholds"]["auto_accept"]
    new = d["protocol"]["offline_policy_thresholds"]["auto_accept"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained")
    ax = axes[0]
    ax.plot([p["threshold"] for p in curve], [p["coverage"] * 100 for p in curve],
            color=BLUE, lw=1.8, marker="o", markersize=2.3)
    for threshold, color, offset in [(new, GREEN, (-9, -22)), (old, ORANGE, (-10, -23))]:
        p = lookup[round(threshold, 2)]
        ax.axvline(threshold, color=color, linestyle="--", lw=.8, alpha=.8)
        ax.scatter([threshold], [100 * p["coverage"]], c=color, s=35, zorder=5)
        ax.annotate(f"{threshold:.2f}: {100 * p['coverage']:.2f}%",
                    (threshold, 100 * p["coverage"]), xytext=offset,
                    textcoords="offset points", ha="right", fontsize=8, color=color,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_title("(a) Offline acceptance coverage", loc="left", pad=12)
    ax.set(xlim=(.59, .96), ylim=(0, 104), xlabel="Automatic-acceptance threshold",
           ylabel="Directly accepted records (%)", xticks=[.6, .7, .8, .85, .95],
           yticks=[0, 25, 50, 75, 100])
    ax.grid(color=LIGHT, lw=.7)
    for p in curve:
        out.values(name, f"Threshold {p['threshold']:.2f}", "Direct acceptance", p["coverage"] * 100, "%")
        out.values(name, f"Threshold {p['threshold']:.2f}", "Below threshold", row["n"] - p["accepted"], "records")
    ax = axes[1]
    counts = [row["n"] - lookup[round(t, 2)]["accepted"] for t in [old, new]]
    labels = [f"Threshold {old:.2f}", f"Threshold {new:.2f}"]
    ax.barh(labels, counts, color=[ORANGE, GREEN], height=.45)
    for i, count in enumerate(counts):
        ax.text(count + 120, i, f"{count:,}", va="center", fontsize=9)
    ax.invert_yaxis()
    frame(ax, "(b) Review workload", "Number of records", max(counts) * 1.23)
    ax.set_xticks([0, 2000, 4000, 6000], ["0", "2,000", "4,000", "6,000"])
    ax.text(.98, .5, f"{counts[0] - counts[1]:,} fewer\nreview candidates", transform=ax.transAxes,
            ha="right", va="center", color=GREEN, fontsize=10)
    out.save(fig, name, "Offline replay of automatic-acceptance thresholds using unchanged full-run scores. "
             "Coverage counts direct acceptance, before secondary review. Below-threshold proposals are review-eligible "
             "at both compared review boundaries. The replay quantifies routing workload.")


def package(out, data, metrics_path, sources):
    with (out.path / "figure_data.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["figure", "series", "metric", "value", "unit"])
        writer.writeheader()
        writer.writerows(out.records)
    includes = ["% Copy each figure block into its corresponding RQ subsection.",
                "% Paths below assume the paper_cocue directory is the LaTeX root."]
    for name, caption in out.figures:
        includes += [r"\begin{figure}[tbp]", r"    \centering",
                     rf"    \includegraphics[width={'0.55' if name == 'rq1_security_grade' else '1.0'}\linewidth]{{figs/experiments/{name}.pdf}}",
                     rf"    \caption{{{caption}}}", rf"    \label{{fig:{name.replace('_', '-')}}}",
                     r"\end{figure}", ""]
    (out.path / "latex_includes.tex").write_text("\n".join(includes), encoding="utf-8")
    manifest = {"metrics_path": str(metrics_path), "metrics_sha256": digest(metrics_path),
                "records": data["protocol"]["expected_records"],
                "unit": "record-level descriptive metrics; shared business-context evidence within source groups",
                "error_bars": "none; one execution per configuration",
                "source_verification": "verified" if sources else "skipped by explicit option",
                "verified_sources": sources, "qa": out.qa,
                "figures": [{"name": n, "caption": c,
                             "pdf_sha256": digest(out.path / (n + ".pdf"))} for n, c in out.figures],
                "matplotlib_version": matplotlib.__version__}
    (out.path / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    thumbs = []
    for i, (name, _) in enumerate(out.figures, 1):
        with Image.open(out.path / (name + ".png")) as image:
            thumb = image.convert("RGB")
            thumb.thumbnail((1000, 510), Image.Resampling.LANCZOS)
            tile = Image.new("RGB", (1040, 570), "white")
            tile.paste(thumb, ((1040 - thumb.width) // 2, 35))
            ImageDraw.Draw(tile).text((20, 10), f"{i}. {name}", fill=INK)
            thumbs.append(tile)
    sheet = Image.new("RGB", (2080, 570 * ((len(thumbs) + 1) // 2)), "#E4E8EC")
    for i, tile in enumerate(thumbs):
        sheet.paste(tile, ((i % 2) * 1040, (i // 2) * 570))
    sheet.save(out.path / "overview.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=ROOT / "paper_20261105/metrics.json")
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "paper_cocue/figs/experiments")
    parser.add_argument("--skip-source-verification", action="store_true",
                        help="Plot an archived snapshot without checking current raw-file hashes.")
    args = parser.parse_args()
    data = json.loads(args.metrics.read_text(encoding="utf-8"))
    validate(data)
    sources = {} if args.skip_source_verification else verify_sources(data, args.source_root)
    style()
    out = Output(args.output)
    for plot in [effectiveness, grade_accuracy, candidates, fixed_pool, ablations, contributions, acceptance]:
        plot(data, out)
    package(out, data, args.metrics.resolve(), sources)
    print(f"Saved {len(out.figures)} figures (PDF/SVG/PNG), exact data, captions, and provenance to {out.path}")


if __name__ == "__main__":
    main()
