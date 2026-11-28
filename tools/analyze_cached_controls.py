"""Offline, fixed-pool cue deletion, CCS permutation and routing controls.

No LLM/embedding calls; raw predictions, ground truth and the paper are read-only.
Results go to a new directory. Candidate discovery is deliberately held fixed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import socket
import sys
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from cocue_reference import load_reference, record_options
from consistency.classification_paths import canonical_path

CUES = ("ECS", "RCS", "MVCS", "CCS")
WEIGHTS = np.array([.17, .30, .28, .15])
TOL = 1e-6


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def forbid_network(*args, **kwargs):
    raise RuntimeError("Network disabled: this analysis must use cached scores only")


def json_write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def csv_write(path, rows):
    rows = list(rows)
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class Cache:
    ids: list[str]
    scenarios: list[str]
    schemas: list[str]
    labels: list[list[str]]
    levels: list[list[int]]
    scores: np.ndarray
    valid: np.ndarray
    gold: np.ndarray
    tie_order: np.ndarray
    groups: np.ndarray
    group_names: list[str]
    saved_gcs: np.ndarray
    audit: dict
    tie_rule: np.ndarray | None = None
    tie_rag: np.ndarray | None = None
    tie_pool_rank: np.ndarray | None = None


def load_cache(source, expected_audit, limit=None, variant="full"):
    reference = load_reference()
    overrides = json.loads((ROOT / "paper_cocue/evidence/record_label_overrides.json").read_text())
    scope = json.loads((ROOT / "paper_cocue/evidence/evaluation_scope.json").read_text())
    excluded = set(scope["excluded_tables"])
    rows, seen, statuses = [], set(), Counter()
    excluded_count = 0
    for line in Path(source).open(encoding="utf-8-sig"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["table_name"].lower() in excluded:
            excluded_count += 1
            continue
        key = (r["table_name"].lower(), r["record_id"])
        if key in seen:
            raise ValueError(f"Duplicate record: {key}")
        seen.add(key)
        statuses[r["status"]] += 1
        if r["status"] != "ok" or not r.get("full_candidate_pool"):
            raise ValueError(f"Cannot silently omit a failed/incomplete record: {key}")
        if not r.get("candidate_pool_audit", {}).get("complete"):
            raise ValueError(f"Incomplete scoring audit: {key}")
        expected_disabled = set() if variant == "full" else {variant.upper()}
        if set(r["candidate_pool_audit"].get("disabled_modules", [])) != expected_disabled:
            raise ValueError(f"Unexpected disabled modules for {variant}")
        for cue, expected in zip(CUES, WEIGHTS):
            if abs(r["candidate_pool_audit"]["weights"][cue] - expected) > 1e-12:
                raise ValueError(f"Weight mismatch for {cue}")
        # A canonical label order makes within-schema permutations reproducible.
        pool = sorted(r["full_candidate_pool"], key=lambda c: (c["label"], c["level"]))
        if len({(c["label"], c["level"]) for c in pool}) != len(pool):
            raise ValueError("Duplicate category/grade candidates")
        targets = {label for label, _ in record_options(r, reference, overrides)}
        schema = r["candidate_generation_audit"].get("schema_sha256")
        if not schema:
            raise ValueError("A compact-input hash is required for blocked permutations")
        compact = []
        for c in pool:
            if c.get("hcs_policy", {}).get("applied_adjustment", 0) != 0:
                raise ValueError("Full cache contains nonzero historical adjustments")
            values = [c["module_scores"].get(cue) for cue in CUES]
            if any(v is not None and (isinstance(v, bool) or not np.isfinite(v) or not 0 <= v <= 1) for v in values):
                raise ValueError("Invalid cached score")
            compact.append((c["label"], c["level"], values, c["gcs"],
                            c.get("rule_score_normalized") or 0., c.get("rag_score") or 0.,
                            int(c.get("candidate_pool_rank") or 0), canonical_path(c["label"]) in targets))
        rows.append((r["record_id"], r["table_name"].lower(), schema, compact))
        if limit and len(rows) >= limit:
            break
    n, k = len(rows), max(len(r[3]) for r in rows)
    scores = np.full((n, k, 4), np.nan)
    valid, gold = np.zeros((n, k), bool), np.zeros((n, k), bool)
    saved = np.full((n, k), -np.inf)
    tie_order = np.zeros((n, k), dtype=int)
    tie_rule = np.zeros((n, k))
    tie_rag = np.zeros((n, k))
    tie_pool_rank = np.full((n, k), np.inf)
    ids, scenarios, schemas, labels, levels = [], [], [], [], []
    for i, (rid, scenario, schema, pool) in enumerate(rows):
        ids.append(rid); scenarios.append(scenario); schemas.append(schema)
        labels.append([c[0] for c in pool]); levels.append([c[1] for c in pool])
        for j, c in enumerate(pool):
            valid[i, j] = True
            gold[i, j] = c[7]
            scores[i, j] = [np.nan if v is None else v for v in c[2]]
            saved[i, j] = c[3]
            tie_rule[i, j], tie_rag[i, j], tie_pool_rank[i, j] = c[4:7]
        order = sorted(range(len(pool)), key=lambda j: (pool[j][4], pool[j][5], -pool[j][6]), reverse=True)
        tie_order[i] = order + list(range(len(pool), k))
    names = sorted(set(scenarios))
    groups = np.array([names.index(t) for t in scenarios])
    audit = {
        "records": n, "candidates": int(valid.sum()), "scenarios": len(names),
        "unique_compact_inputs": len(set(schemas)), "status_counts": dict(statuses),
        "excluded_records": excluded_count,
        "unavailable_scores": {cue: int(np.sum(valid & np.isnan(scores[:, :, j]))) for j, cue in enumerate(CUES)},
        "per_scenario": [{"scenario": t, "records": scenarios.count(t),
                          "unique_compact_inputs": len({s for s, x in zip(schemas, scenarios) if x == t})} for t in names],
    }
    if not limit:
        assert n == 16379
        if variant == "full":
            assert valid.sum() == 111274
        assert digest(source) == expected_audit["runs"][variant]["sha256"]
    return Cache(ids, scenarios, schemas, labels, levels, scores, valid, gold,
                 tie_order, groups, names, saved, audit, tie_rule, tie_rag, tie_pool_rank)


def fuse(scores, valid, removed=(), neutral=()):
    """Delete terms from both numerator/denominator; retain real support gate.

    neutral is a diagnostic reproduction of the previous intervention only.
    Production comparisons use removed, never neutral.
    """
    weights = WEIGHTS.copy()
    for cue in removed:
        weights[CUES.index(cue)] = 0.
    avail = np.isfinite(scores) & (weights > 0)
    utility = np.where(np.isfinite(scores), scores, 0.).copy()
    utility[:, :, 2:] = 1. - utility[:, :, 2:]
    for cue in neutral:
        j = CUES.index(cue)
        avail[:, :, j] = valid & (weights[j] > 0)
        utility[:, :, j] = 1.
    denominator = np.sum(avail * weights, axis=2)
    # Preserve production's order of operations (normalized term, then sum).
    # Dividing the final numerator can change a sixth-decimal rounding tie.
    normalized = np.divide(avail * weights, denominator[:, :, None],
                           out=np.zeros_like(utility), where=denominator[:, :, None] > 0)
    result = np.sum(normalized * np.where(avail, utility, 0.), axis=2)
    support = np.any(avail[:, :, :2] & (scores[:, :, :2] > 0), axis=2)
    if neutral:
        support |= np.any(avail[:, :, [CUES.index(c) for c in neutral]], axis=2)
    result[~support] = 0.
    return np.where(valid, np.round(result, 6), -np.inf)


def evaluate(cache, gcs, removed=(), require_margin=True):
    tie_order = cache.tie_order
    if set(removed) & {'ECS', 'RCS'}:
        if cache.tie_rule is None or cache.tie_rag is None or cache.tie_pool_rank is None:
            raise ValueError('Tie-break metadata is required to remove retrieval/rule scoring completely')
        rule = np.zeros_like(cache.tie_rule) if 'RCS' in removed else cache.tie_rule
        rag = np.zeros_like(cache.tie_rag) if 'ECS' in removed else cache.tie_rag
        tie_order = np.lexsort((cache.tie_pool_rank, -rag, -rule), axis=1)
    presorted = np.take_along_axis(gcs, tie_order, axis=1)
    order = np.take_along_axis(tie_order, np.argsort(-presorted, axis=1, kind="stable"), axis=1)
    ranked_gold = np.take_along_axis(cache.gold, order, axis=1)
    has_gold = ranked_gold.any(axis=1)
    rank = np.where(has_gold, ranked_gold.argmax(axis=1) + 1, 0)
    rr = np.divide(1., rank, out=np.zeros(len(rank)), where=(rank > 0) & (rank <= 5))
    positive = np.max(np.where(cache.gold & cache.valid, gcs, -np.inf), axis=1)
    negative = np.max(np.where(~cache.gold & cache.valid, gcs, -np.inf), axis=1)
    margin = positive - negative
    if require_margin and not np.all(np.isfinite(margin)):
        raise ValueError("Margin needs admissible and inadmissible candidates for every record")
    return {"correct": ranked_gold[:, 0], "rank": rank, "rr": rr, "margin": margin,
            "winner": order[:, 0], "order": order,
            "top1_score": np.take_along_axis(gcs, order[:, :1], axis=1)[:, 0],
            "top2_score": np.take_along_axis(gcs, order[:, 1:2], axis=1)[:, 0]}


def metric_summary(cache, result, baseline=None):
    correct = result["correct"]
    row = {"records": len(correct), "correct": int(correct.sum()),
           "top1_accuracy": float(correct.mean()), "mrr_at_5": float(result["rr"].mean()),
           "scenario_macro_top1": float(np.mean([correct[cache.groups == j].mean() for j in range(len(cache.group_names))])),
           "mean_margin": float(result["margin"].mean())}
    if baseline is not None:
        row.update(corrections=int(np.sum(correct & ~baseline["correct"])),
                   harms=int(np.sum(~correct & baseline["correct"])),
                   label_changes=int(np.sum(result["winner"] != baseline["winner"])),
                   target_rank_improved=int(np.sum(result["rank"] < baseline["rank"])),
                   target_rank_worsened=int(np.sum(result["rank"] > baseline["rank"])),
                   delta_top1=float(correct.mean() - baseline["correct"].mean()),
                   delta_mrr5=float(result["rr"].mean() - baseline["rr"].mean()))
    return row


def scenario_bootstrap_delta(cache, full, other, seed, repeats=10000):
    # Descriptive cluster resampling of the selected scenarios, not a population claim.
    count = len(cache.group_names)
    sizes = np.bincount(cache.groups, minlength=count)
    correct_delta = np.bincount(cache.groups, weights=full["correct"].astype(int) - other["correct"].astype(int), minlength=count)
    rr_delta = np.bincount(cache.groups, weights=full["rr"] - other["rr"], minlength=count)
    draws = np.random.default_rng(seed).integers(0, count, size=(repeats, count))
    totals = sizes[draws].sum(axis=1)
    return {"resamples": repeats, "unit": "scenario", "seed": seed,
            "delta_top1_percentile_95": np.quantile(correct_delta[draws].sum(axis=1) / totals, [.025, .975]).tolist(),
            "delta_mrr5_percentile_95": np.quantile(rr_delta[draws].sum(axis=1) / totals, [.025, .975]).tolist(),
            "interpretation": "Sensitivity to resampling these selected scenarios; not a held-out generalization interval"}


def permutation_groups(cache):
    """Same input/candidate layout shares one permutation in the primary control."""
    groups = defaultdict(list)
    for i in range(len(cache.ids)):
        available = tuple(np.flatnonzero(cache.valid[i] & np.isfinite(cache.scores[i, :, 3])).tolist())
        signature = (cache.schemas[i], tuple(zip(cache.labels[i], cache.levels[i])), available)
        groups[signature].append(i)
    return [(np.array(indices), np.array(signature[2], dtype=int)) for signature, indices in groups.items()]


def permute_ccs(cache, rng, mode, groups=None):
    raw = cache.scores[:, :, 3]
    out = raw.copy()
    if mode == "schema_block":
        for indices, available in groups or permutation_groups(cache):
            permutation = rng.permutation(available)
            out[np.ix_(indices, available)] = raw[np.ix_(indices, permutation)]
    elif mode == "record_independent":
        available = cache.valid & np.isfinite(raw)
        # Sort available indices first; missing scores remain in their original slots.
        destination = np.argsort(~available, axis=1, kind="stable")
        keys = rng.random(raw.shape)
        keys[~available] = np.inf
        source = np.argsort(keys, axis=1, kind="stable")
        row = np.arange(len(raw))[:, None]
        shuffled = raw[row, source]
        positions = np.arange(raw.shape[1])[None, :] < available.sum(axis=1)[:, None]
        rr, cc = np.nonzero(positions)
        out[rr, destination[rr, cc]] = shuffled[rr, cc]
    else:
        raise ValueError(mode)
    return out


def distribution_summary(values, observed):
    values = np.asarray(values)
    return {"observed": float(observed), "mean": float(values.mean()), "std": float(values.std(ddof=1)),
            "median": float(np.median(values)), "min": float(values.min()), "max": float(values.max()),
            "permutation_reference_95": np.quantile(values, [.025, .975]).tolist(),
            "observed_minus_mean": float(observed - values.mean()),
            "shuffles_at_least_observed": int(np.sum(values >= observed - 1e-12)),
            "monte_carlo_upper_tail": float((1 + np.sum(values >= observed - 1e-12)) / (len(values) + 1))}


def holm(values):
    items = sorted(values.items(), key=lambda p: p[1])
    out, previous = {}, 0.
    for i, (key, p) in enumerate(items):
        previous = max(previous, min(1., (len(items) - i) * p))
        out[key] = previous
    return out


def shuffle_experiment(cache, full, repeats, seed, output):
    groups = permutation_groups(cache)
    observed = metric_summary(cache, full)
    all_rows, summaries = [], {}
    # Fixed availability means a CCS permutation changes only its additive term.
    avail = np.isfinite(cache.scores)
    denominator = np.sum(avail * WEIGHTS, axis=2)
    support = np.any(avail[:, :, :2] & (cache.scores[:, :, :2] > 0), axis=2)
    utility = np.nan_to_num(cache.scores).copy()
    utility[:, :, 2:] = 1 - utility[:, :, 2:]
    normalized = np.divide(avail * WEIGHTS, denominator[:, :, None],
                           out=np.zeros_like(utility), where=denominator[:, :, None] > 0)
    non_ccs = np.sum(np.where(avail[:, :, :3], utility[:, :, :3], 0.) * normalized[:, :, :3], axis=2)
    for mode_index, mode in enumerate(("schema_block", "record_independent")):
        rows = []
        by_scenario = {t: [] for t in cache.group_names}
        for run in range(repeats):
            run_seed = seed + mode_index * 1000000 + run
            shuffled = permute_ccs(cache, np.random.default_rng(run_seed), mode, groups)
            score = non_ccs + np.where(np.isfinite(shuffled), normalized[:, :, 3] * (1 - shuffled), 0.)
            score[~support] = 0.
            score = np.where(cache.valid, np.round(score, 6), -np.inf)
            result = evaluate(cache, score)
            metrics = metric_summary(cache, result, full)
            rows.append({"mode": mode, "run": run, "seed": run_seed, **metrics})
            for j, t in enumerate(cache.group_names):
                by_scenario[t].append(float(result["correct"][cache.groups == j].mean()))
            if (run + 1) % 100 == 0:
                print(f"CCS {mode}: {run + 1}/{repeats}", flush=True)
        metrics = ("top1_accuracy", "mrr_at_5", "mean_margin", "scenario_macro_top1")
        stats = {key: distribution_summary([r[key] for r in rows], observed[key]) for key in metrics}
        # The first three comparisons form the predeclared randomization family.
        adjusted = holm({k: stats[k]["monte_carlo_upper_tail"] for k in metrics[:3]})
        for k, value in adjusted.items():
            stats[k]["holm_adjusted_upper_tail"] = value
        summaries[mode] = {"repeats": repeats, "seed_start": seed + mode_index * 1000000,
                           "metrics": stats, "mean_corrections_vs_full": float(np.mean([r["corrections"] for r in rows])),
                           "mean_harms_vs_full": float(np.mean([r["harms"] for r in rows])),
                           "by_scenario_top1": {t: distribution_summary(v, full["correct"][cache.groups == j].mean())
                                                for j, (t, v) in enumerate(by_scenario.items())}}
        all_rows.extend(rows)
    csv_write(output / "ccs_shuffle_trials.csv", all_rows)
    return {"primary": "schema_block", "candidate_layout_blocks": len(groups),
            "schema_blocks": len(set(cache.schemas)), "conditions": summaries,
            "interval_meaning": "Central 95% of shuffled-score results, not confidence intervals for model generalization",
            "null_interpretation": "Conditional score-to-candidate alignment control; no model or counterfactual probes rerun"}, all_rows


def route(scores, valid, result, policy, threshold=.8, lower=.6, gap=0.):
    high = result["top1_score"] >= threshold
    q = np.sum((scores >= threshold) & valid, axis=1)
    if policy == "winner_threshold":
        direct = high
    elif policy == "unique_threshold":
        direct = q == 1
    elif policy == "winner_margin":
        direct = high & (result["top1_score"] - result["top2_score"] >= gap - 1e-12)
    else:
        raise ValueError(policy)
    ambiguity = high & ~direct
    secondary = ~high & (result["top1_score"] >= lower)
    low = ~high & (result["top1_score"] < lower)
    assert np.all(direct.astype(int) + ambiguity + secondary + low == 1)
    correct = result["correct"]
    return {"policy": policy, "threshold": float(threshold), "lower": float(lower), "gap": float(gap),
            "records": len(high), "direct": int(direct.sum()), "coverage": float(direct.mean()),
            "direct_correct": int(np.sum(direct & correct)), "direct_errors": int(np.sum(direct & ~correct)),
            "direct_accuracy": float(correct[direct].mean()) if np.any(direct) else None,
            "manual_ambiguity": int(ambiguity.sum()), "manual_low": int(low.sum()),
            "secondary_eligible": int(secondary.sum()), "further_handling": int(np.sum(~direct)),
            "correct_sent_to_further_handling": int(np.sum(~direct & correct)),
            "errors_sent_to_further_handling": int(np.sum(~direct & ~correct))}, direct


def acceptance_controls(cache, scores, full, output):
    rows, masks = [], {}
    presets = [("winner_threshold", .8, 0.), ("unique_threshold", .8, 0.)]
    presets += [("winner_margin", .8, gap) for gap in (.01, .02, .03, .05, .10, .15, .20)]
    for policy, threshold, gap in presets:
        row, mask = route(scores, cache.valid, full, policy, threshold, gap=gap)
        rows.append(row)
        masks[(policy, threshold, gap)] = mask
    target = rows[1]["direct"]
    eligible = full["top1_score"] >= .8
    gaps = full["top1_score"] - full["top2_score"]
    # Boundaries are chosen only from scores/counts; no correctness labels select them.
    candidates = []
    for value in np.unique(gaps[eligible]):
        candidates.extend([float(value), float(value + 1e-9)])
    counts = [(int(np.sum(eligible & (gaps >= value - 1e-12))), value) for value in candidates]
    below = max((x for x in counts if x[0] <= target), key=lambda x: (x[0], -x[1]))
    above = min((x for x in counts if x[0] >= target), key=lambda x: (x[0], x[1]))
    matched = []
    for direction, (_, value) in (("at_or_below_target", below), ("at_or_above_target", above)):
        row, mask = route(scores, cache.valid, full, "winner_margin", gap=value)
        row.update(match_direction=direction, target_direct=target)
        matched.append(row)
    sweeps = []
    for threshold in np.round(np.arange(.60, .951, .01), 2):
        for policy in ("winner_threshold", "unique_threshold"):
            sweeps.append(route(scores, cache.valid, full, policy, threshold)[0])
    for gap in np.round(np.arange(0., .501, .005), 3):
        sweeps.append(route(scores, cache.valid, full, "winner_margin", gap=gap)[0])
    by_scenario = []
    for row in rows:
        mask = masks[(row["policy"], row["threshold"], row["gap"])]
        for j, scenario in enumerate(cache.group_names):
            select = cache.groups == j
            direct = select & mask
            by_scenario.append({"scenario": scenario, "policy": row["policy"], "gap": row["gap"],
                                "records": int(select.sum()), "direct": int(direct.sum()),
                                "coverage": float(direct.sum() / select.sum()),
                                "direct_errors": int(np.sum(direct & ~full["correct"]))})
    csv_write(output / "acceptance_policies.csv", rows)
    csv_write(output / "acceptance_sweep.csv", sweeps)
    csv_write(output / "acceptance_by_scenario.csv", by_scenario)
    csv_write(output / "acceptance_matched_coverage.csv", matched)
    return {"operating_points": rows, "matched_coverage": matched,
            "matching_protocol": "Score/count-only retrospective coverage matching; keep tied scores together; no label-optimized threshold",
            "secondary_review": "Eligibility only; no reviewer calls or saved verdict reuse"}, sweeps


def build_figures(output, ablations, shuffle, trials, policies):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    directory = output / "figures"
    directory.mkdir()
    def save(fig, name):
        fig.savefig(directory / (name + ".pdf"), bbox_inches="tight")
        fig.savefig(directory / (name + ".png"), dpi=180, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    labels = [r["condition"].replace("drop_", "w/o ") for r in ablations]
    for ax, metric, title in zip(axes, ("top1_accuracy", "mrr_at_5"), ("Top-1 accuracy (%)", "MRR@5")):
        scale = 100 if metric == "top1_accuracy" else 1
        bars = ax.barh(labels, [r[metric] * scale for r in ablations], color=["#0072B2"] + ["#77818C"] * 4)
        ax.invert_yaxis(); ax.set_xlim(0, scale * 1.17); ax.set_xlabel(title)
        ax.bar_label(bars, labels=[f"{r[metric] * scale:.2f}" if scale == 100 else f"{r[metric]:.6f}" for r in ablations], padding=4)
    save(fig, "01_true_deletion")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for ax, metric, title in zip(axes, ("top1_accuracy", "mean_margin"), ("Top-1 accuracy (%)", "Mean admissible-minus-inadmissible margin")):
        scale = 100 if metric == "top1_accuracy" else 1
        vals = np.array([r[metric] for r in trials if r["mode"] == "schema_block"]) * scale
        ax.hist(vals, bins=30, color="#77818C", edgecolor="white", label="Schema-block shuffle")
        observed = shuffle["conditions"]["schema_block"]["metrics"][metric]["observed"] * scale
        ax.axvline(observed, color="#D55E00", lw=2, ls="--", label="Observed CCS")
        ax.set_xlabel(title); ax.set_ylabel("Permutation runs"); ax.legend(fontsize=9)
    save(fig, "02_ccs_shuffle")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for policy, color, marker in (("winner_threshold", "#0072B2", "o"), ("unique_threshold", "#D55E00", "s")):
        points = [p for p in policies if p["policy"] == policy]
        x = [p["threshold"] for p in points]
        axes[0].plot(x, [100 * p["coverage"] for p in points], color=color, marker=marker, markevery=5, label=policy.replace("_", " "))
    axes[0].set_xlabel("Acceptance threshold"); axes[0].set_ylabel("Direct coverage (%)"); axes[0].set_ylim(0, 105); axes[0].legend(fontsize=8)
    points = [p for p in policies if p["policy"] == "winner_margin"]
    axes[1].plot([p["gap"] for p in points], [100 * p["coverage"] for p in points], color="#0072B2")
    axes[1].axhline(100 * next(p["coverage"] for p in policies if p["policy"] == "unique_threshold" and p["threshold"] == .8), ls="--", color="#D55E00", label="Unique, threshold 0.80")
    axes[1].set_xlabel("Minimum Top-1 / Top-2 score gap"); axes[1].set_ylabel("Direct coverage (%)"); axes[1].set_ylim(0, 105); axes[1].legend(fontsize=8)
    save(fig, "03_acceptance_controls")


def write_reports(output, summary):
    a = summary["ablations"]
    sh = summary["ccs_shuffle"]["conditions"]["schema_block"]
    p = summary["acceptance"]["operating_points"]
    lines = ["# Cached scoring controls", "", "## Protocol", "",
             "Hold the 18 scenarios, 16,379 records, references, candidate pools, and original scores fixed. Change only score fusion or acceptance policy. Use no new model calls.",
             "Ablations change scoring on fixed candidates. Removing ECS or RCS also removes its tie-break. Correctness uses full category paths.", "",
             "## Score ablation", "", "| Condition | Correct | Top-1 | MRR@5 | Macro Top-1 by scenario | Fixes / regressions on restoration |", "|---|---:|---:|---:|---:|---:|"]
    for r in a:
        restore = r.get("restoration", {})
        lines.append(f"| {r['condition']} | {r['correct']} | {100*r['top1_accuracy']:.4f}% | {r['mrr_at_5']:.8f} | {100*r['scenario_macro_top1']:.4f}% | {restore.get('corrections', '—')} / {restore.get('harms', '—')} |")
    lines += ['', '### Changes by scenario', '']
    with (output / 'ablation_by_scenario.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            corrections, harms = int(r['restoration_corrections']), int(r['restoration_harms'])
            if corrections or harms:
                lines.append(f"- {r['condition']} to full, {r['scenario']}: {corrections} fixes and {harms} regressions.")
    lines += ["", "## CCS permutations", "", "The main control shares a permutation across matching compressed inputs and candidate layouts. Independent record permutations are a sensitivity control. See summary.json for the repetition counts.",
              "", "| Metric | Observed CCS | Block permutation mean ± SD | Central 95% reference interval |", "|---|---:|---:|---:|"]
    for key in ("top1_accuracy", "mrr_at_5", "mean_margin"):
        s=sh["metrics"][key]; scale=100 if key == "top1_accuracy" else 1
        lines.append(f"| {key} | {s['observed']*scale:.6f} | {s['mean']*scale:.6f} ± {s['std']*scale:.6f} | [{s['permutation_reference_95'][0]*scale:.6f}, {s['permutation_reference_95'][1]*scale:.6f}] |")
    removed_ccs = next(r for r in a if r['condition'] == 'drop_CCS')
    margin = removed_ccs['restoration_margin']
    lines += ['', '### CCS deletion and permutation results', '',
              f"- Restoring CCS after deletion changes the correct Top-1 count by {removed_ccs['restoration']['corrections'] - removed_ccs['restoration']['harms']} and improves the correct rank for {removed_ccs['restoration']['target_rank_improved']} records.",
              f"- Mean normalized margin is {removed_ccs['mean_margin']:.8f} without CCS and {a[0]['mean_margin']:.8f} with it, a change of {margin['mean_change']:+.8f}. Margins widened for {margin['wider']}, narrowed for {margin['narrower']}, and stayed equal for {margin['same']} records.",
              f"- Observed CCS exceeds the block permutation mean by {100*sh['metrics']['top1_accuracy']['observed_minus_mean']:.4f} percentage points on Top-1 and {sh['metrics']['mean_margin']['observed_minus_mean']:.8f} on mean margin.",
              f"- Top-1 block permutation upper-tail probability is {sh['metrics']['top1_accuracy']['monte_carlo_upper_tail']:.6f} ({sh['metrics']['top1_accuracy']['holm_adjusted_upper_tail']:.6f} after Holm adjustment). The corresponding margin values are {sh['metrics']['mean_margin']['monte_carlo_upper_tail']:.6f} and {sh['metrics']['mean_margin']['holm_adjusted_upper_tail']:.6f}. The margin passes the 0.05 test. Top-1 does not.",
              '- The permutation result supports an association between CCS scores and their candidates. The deletion result measures the effect of including CCS in the cached ranking.']
    lines += ["", "Permutation reference intervals describe random reassignment of CCS scores within the cache.", "",
              "## Acceptance policies", "", "| Policy | Gap threshold | Direct accepts | Coverage | Direct errors | Manual due to ambiguity | Secondary review eligible | Manual due to low score |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in p:
        lines.append(f"| {r['policy']} | {r['gap']:.2f} | {r['direct']} | {100*r['coverage']:.2f}% | {r['direct_errors']} | {r['manual_ambiguity']} | {r['secondary_eligible']} | {r['manual_low']} |")
    winner, unique = p[:2]
    lines += ['', f"The uniqueness requirement routes {winner['direct']-unique['direct']} more records to review. Direct acceptance errors are {winner['direct_errors']} and {unique['direct_errors']} under the winner and uniqueness policies, respectively.",
              '', '### Margin comparison at similar coverage', '',
              '| Margin threshold (Top-1 ≥ 0.8) | Direct accepts | Coverage | Direct errors |', '|---|---:|---:|---:|']
    for r in summary['acceptance']['matched_coverage']:
        lines.append(f"| {r['gap']:.9f} | {r['direct']} | {100*r['coverage']:.4f}% | {r['direct_errors']} |")
    lines += ["", "The replay counts secondary review eligibility. Coverage thresholds use only scores and record counts.", "",
              "## Interpretation", "",
              "- Score ablation measures fixes, regressions, and rank changes when restoring a cue on the fixed pool.",
              "- Permutation controls assess how informative the correspondence of CCS scores and candidates is on this cache.",
              "- Acceptance comparisons measure coverage, errors, and review referrals.",
              "- The sample includes 18 unique compressed schema inputs.",
              "", "## Files", "", "Use summary.json for aggregates, ablation_records.csv for records, ablation_by_scenario.csv for scenarios, and ccs_shuffle_trials.csv for trials.",
              "Use protocol.json for hashes of inputs, reference labels, and the paper."]
    lines += ['', '## Claim Candidates', '',
              '- Claim: ECS, RCS, and MVCS contribute to fixed-pool scoring.',
              '  - Source evidence: ablation_summary.csv, ablation_by_scenario.csv, and ablation_records.csv.',
              '  - Report corrections, regressions, and affected scenarios after cue restoration.',
              '  - Independent runs are needed to verify retrieval and transfer to new scenarios.',
              '  - Uncertainty: Gains are concentrated in a few scenarios. See stats-appendix.md for scenario resampling.',
              '  - Freeze parameters before testing independent scenarios.',
              '  - Decision: retain for incremental fixed-pool ranking.', '',
              '- Claim: The association between CCS scores and candidates contains information.',
              '  - Source evidence: ccs_shuffle_trials.csv and adjusted block permutation results.',
              '  - Observed CCS separates correct and incorrect scores better than permuted assignment.',
              '  - Use the deletion control to assess gains over omitting CCS.',
              '  - Uncertainty: Permutation introduces noise and covers 18 unique inputs.',
              '  - Verify correction counts in independent difficult cases.',
              '  - Decision: report the candidate-score association.', '',
              '- Claim: Uniqueness-based acceptance increases manual referrals for ambiguity.',
              '  - Source evidence: acceptance_policies.csv and acceptance_matched_coverage.csv.',
              '  - Report cache coverage and referral counts.',
              '  - False acceptance and review time require separate evidence.',
              '  - Uncertainty: The three errors fell outside both direct acceptance sets. No secondary review was rerun.',
              '  - Use independent human evaluation on records with several high-scoring candidates.',
              '  - Decision: compare policies on new data.', '']
    (output / "analysis-report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    stats = ["# Statistical notes", "", "- Report record-level counts and macro averages across 18 scenarios. The cached records share schemas.",
             "- Fix candidate pools and original scores. Removed cues leave numerator, denominator, and any positive-support gate. Remove the ECS or RCS tie-break with its score. Normalize the remaining available scores.",
             "- Resample scenarios as groups 10,000 times. Percentile ranges describe the sensitivity of full-minus-ablation within the selected scenarios.",
             "- Use fixed repetition counts and seeds for block and record shuffles. Keep missing positions fixed and shuffle only available candidates.",
             "- Report permutation means, sample SD, ranges, and central 95% reference intervals. Calculate upper tails as (1 + count at least as large as observed) / (B + 1), with Holm adjustment for Top-1, MRR@5, and margin.",
             "- Permutation results condition on the cache and shuffling assumptions.",
             "- Report the scenario macro average as a secondary metric and retain unadjusted upper-tail probabilities.",
             "- Acceptance counts are exact within the cache. Equal scores retain the same treatment during coverage matching.", ""]
    for r in a[1:]:
        stats += [f"## {r['condition']}", "", "```json", json.dumps(r["cluster_resampling"], ensure_ascii=False, indent=2), "```", ""]
    for mode, data in summary["ccs_shuffle"]["conditions"].items():
        stats += [f"## {mode}", "", "```json", json.dumps(data["metrics"], ensure_ascii=False, indent=2), "```", ""]
    (output / "stats-appendix.md").write_text("\n".join(stats), encoding="utf-8")
    (output / "figure-catalog.md").write_text("""# Figure catalog

## 01_true_deletion
- Compare Top-1 and MRR@5 after removing individual scoring cues.
- Source: ablation_summary.csv, using all 16,379 cached records.
- Marks show exact cached values with fixed candidate generation.
- Compare the size and direction of score contributions.

## 02_ccs_shuffle
- Evaluate how observed CCS assignments compare with random reassignment.
- Source: schema_block in ccs_shuffle_trials.csv and observed statistics in summary.json.
- Bars show the permutation distribution. The dashed line marks the observed CCS result.
- Interpret the observed statistic against the distribution and report its effect size.

## 03_acceptance_controls
- Compare acceptance coverage and referrals on the same candidate pools.
- Source: acceptance_sweep.csv.
- The left panel varies the score threshold. The right varies the gap at GCS 0.80. Secondary review denotes eligibility.
- Read coverage together with error counts from acceptance_policies.csv.
""", encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "outputs/ablation-lastest/full/mysql_mcc_security_labels.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shuffles", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261127)
    args=parser.parse_args()
    if args.shuffles < 2:
        parser.error("At least two permutations are required")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty; choose a new directory")
    args.output.mkdir(parents=True, exist_ok=True)
    socket.create_connection=forbid_network
    socket.socket.connect=forbid_network
    socket.socket.connect_ex=forbid_network
    audit_file=ROOT / "paper_cocue/evidence/scope_18_scenarios_20261127/run_audit.json"
    protected=[args.input, ROOT / "outputs/excel_table_label_candidates.json",
               ROOT / "paper_cocue/evidence/record_label_overrides.json", ROOT / "paper_cocue/evidence/evaluation_scope.json"]
    protected += sorted((ROOT / "paper_cocue").rglob("*.tex"))
    protected += sorted((ROOT / "paper_cocue").rglob("*.bib"))
    protected += [ROOT / "paper_cocue/preamble.pdf"]
    before={str(p):digest(p) for p in protected}
    print("Loading full cached candidate pools...", flush=True)
    cache=load_cache(args.input, json.loads(audit_file.read_text()))
    scores=fuse(cache.scores, cache.valid)
    reproduction_delta = np.max(np.abs(scores[cache.valid] - cache.saved_gcs[cache.valid]))
    assert reproduction_delta <= TOL + 1e-12, reproduction_delta
    cache.audit['max_saved_gcs_reproduction_difference'] = float(reproduction_delta)
    full=evaluate(cache, scores)
    assert int(full["correct"].sum()) == 16376
    saved_full = evaluate(cache, cache.saved_gcs)
    cache.audit['full_winner_differences_from_saved_gcs'] = int(np.sum(full['winner'] != saved_full['winner']))
    assert cache.audit['full_winner_differences_from_saved_gcs'] == 0
    ablations=[{"condition":"full", **metric_summary(cache, full)}]
    scenario_rows=[]; record_rows=[]; neutral_rows=[]
    for index, cue in enumerate((None,) + CUES):
        condition="full" if cue is None else "drop_"+cue
        deleted_scores = scores if cue is None else fuse(cache.scores, cache.valid, removed=(cue,))
        result=full if cue is None else evaluate(cache, deleted_scores, removed=(cue,))
        if cue:
            row={"condition":condition, **metric_summary(cache, result, full),
                 "restoration":metric_summary(cache, full, result),
                 "cluster_resampling":scenario_bootstrap_delta(cache, full, result, args.seed+index)}
            ablations.append(row)
            retained_tie = evaluate(cache, deleted_scores)
            row['retained_tie_sensitivity'] = {
                'correct': int(retained_tie['correct'].sum()),
                'winner_differences': int(np.sum(retained_tie['winner'] != result['winner']))}
            difference = full['margin'] - result['margin']
            row['restoration_margin'] = {
                'mean_change': float(difference.mean()),
                'wider': int(np.sum(difference > TOL)),
                'narrower': int(np.sum(difference < -TOL)),
                'same': int(np.sum(np.abs(difference) <= TOL))}
            neutral=evaluate(cache, fuse(cache.scores, cache.valid, neutral=(cue,)))
            neutral_rows.append({"cue":cue, "neutral_one_correct":int(neutral["correct"].sum()),
                                 "true_deletion_correct":int(result["correct"].sum()),
                                 "neutral_vs_deletion_label_changes":int(np.sum(neutral["winner"]!=result["winner"]))})
        for j, t in enumerate(cache.group_names):
            mask=cache.groups==j
            scenario_rows.append({"condition":condition,"scenario":t,"records":int(mask.sum()),
                                  "correct":int(result["correct"][mask].sum()),
                                  "top1_accuracy":float(result["correct"][mask].mean()),
                                  "mrr_at_5":float(result["rr"][mask].mean()),
                                  "restoration_corrections":int(np.sum(mask & full["correct"] & ~result["correct"])),
                                  "restoration_harms":int(np.sum(mask & ~full["correct"] & result["correct"]))})
        for i,rid in enumerate(cache.ids):
            winner=result["winner"][i]
            record_rows.append({"condition":condition,"record_id":rid,"scenario":cache.scenarios[i],
                                "label":cache.labels[i][winner],"level":cache.levels[i][winner],
                                "gcs":float(result["top1_score"][i]),"correct":bool(result["correct"][i]),
                                "first_admissible_rank":int(result["rank"][i]),"mrr5":float(result["rr"][i]),
                                "margin":float(result["margin"][i])})
    csv_write(args.output / "ablation_summary.csv", [{k:v for k,v in r.items() if not isinstance(v,dict)} for r in ablations])
    csv_write(args.output / "ablation_by_scenario.csv", scenario_rows)
    csv_write(args.output / "ablation_records.csv", record_rows)
    csv_write(args.output / "neutral_one_sensitivity.csv", neutral_rows)
    print("True deletion completed.", flush=True)
    shuffle,trials=shuffle_experiment(cache, full, args.shuffles, args.seed, args.output)
    acceptance,sweeps=acceptance_controls(cache, scores, full, args.output)
    summary={"audit":cache.audit,"ablations":ablations,"neutral_one_sensitivity":neutral_rows,
             "ccs_shuffle":shuffle,"acceptance":acceptance}
    json_write(args.output / "summary.json", summary)
    build_figures(args.output, ablations, shuffle, trials, sweeps)
    write_reports(args.output, summary)
    after={str(p):digest(p) for p in protected}
    assert before == after, "A protected input or manuscript file changed during this run"
    protocol={"created_at":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
              "input":str(args.input.resolve()),"weights":dict(zip(CUES, WEIGHTS.tolist())),
              "candidate_pool":"fixed full-run pool; no candidate-generation ablation",
              "score_deletion":"Remove numerator/denominator term and corresponding cue tie-break; real remaining ECS/RCS support gate retained",
              "grade_metric":"Category-path accuracy only; no security-grade accuracy evaluated",
              "shuffles_per_mode":args.shuffles,"seed":args.seed,"network_disabled":True,"llm_calls":0,
              "protected_files_unchanged":True,"input_and_manuscript_hashes":before,
              "script_sha256":digest(__file__),"python":platform.python_version(),"numpy":np.__version__,
              "output_hashes":{str(p.relative_to(args.output)):digest(p) for p in sorted(args.output.rglob('*')) if p.is_file()}}
    json_write(args.output / "protocol.json", protocol)
    print(json.dumps({"output":str(args.output.resolve()),"ablations":ablations,
                      "shuffle":shuffle["conditions"]["schema_block"]["metrics"],
                      "acceptance":acceptance["operating_points"],"protected_files_unchanged":True},ensure_ascii=False,indent=2), flush=True)


if __name__ == "__main__":
    main()
