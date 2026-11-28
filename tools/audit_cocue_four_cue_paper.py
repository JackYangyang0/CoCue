"""Check the active manuscript and four-cue equivalence of saved results.

No model calls; raw predictions, reference labels and runtime settings are read-only.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from consistency.pipeline import compute_gcs
from cocue_reference import included, evidence_directory

PAPER = ROOT / "paper_cocue"
CUES = ("ECS", "RCS", "MVCS", "CCS")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    sources, figures = {}, set()

    def visit(path):
        path = path.resolve()
        if path in sources:
            return
        text = re.sub(r"(?<!\\)%[^\n]*", "", path.read_text())
        sources[path] = text
        for target in re.findall(r"\\input\{([^}]+)\}", text):
            visit(PAPER / (target if target.endswith(".tex") else target + ".tex"))
        for target in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text):
            figure = PAPER / target
            assert figure.is_file(), figure
            figures.add(figure)

    visit(PAPER / "preamble.tex")
    combined = "\n".join(sources.values())
    labels = re.findall(r"\\label\{([^}]+)\}", combined)
    refs = re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", combined)
    assert len(labels) == len(set(labels)), "Duplicate labels"
    assert not set(refs) - set(labels), "Unresolved cross-references"
    assert not any("cold_start" in str(p) or "figs/experiments" in str(p) for p in figures)
    for name in ("method.tex", "introduction.tex", "background_motivation.tex"):
        assert not re.search(r"\\hcs\b|\bHCS\b|five cues", sources[PAPER / name])
    assert r"\input{appendix_hcs}" in sources[PAPER / "preamble.tex"]

    audit = json.loads((evidence_directory() / "run_audit.json").read_text())
    summary = json.loads((evidence_directory() / "summary.json").read_text())
    for run in audit["runs"].values():
        assert digest(Path(run["source"])) == run["sha256"], "Changed raw input"
    expected_weights = {"ECS": .17, "RCS": .30, "MVCS": .28, "CCS": .15}
    for tag, run in audit["runs"].items():
        for weights in run["weights"]:
            assert {k: weights[k] for k in CUES} == expected_weights, tag

    records = candidates = nonzero_history = 0
    differences = []
    full_source = Path(audit["runs"]["full"]["source"])
    for line in full_source.open():
        row = json.loads(line)
        if not included(row):
            continue
        records += 1
        for candidate in row["full_candidate_pool"]:
            candidates += 1
            scores = {k: candidate["module_scores"].get(k) for k in CUES}
            actual = compute_gcs(scores, expected_weights)
            if abs(actual - candidate["gcs"]) > 1e-6:
                differences.append(row["record_id"])
            nonzero_history += candidate["hcs_policy"]["applied_adjustment"] != 0
    assert not differences and nonzero_history == 0
    assert records == summary["total_records"] == 16379
    assert candidates == audit["runs"]["full"]["history_audit"]["candidates"] == 111274

    history_dir = ROOT / "outputs/hcs_fixed_pool_20261127_full_history"
    history = json.loads((history_dir / "summary.json").read_text())
    protocol = json.loads((history_dir / "protocol.json").read_text())
    assert digest(history_dir / "summary.json") == protocol["output_hashes"]["summary.json"]
    assert protocol["input_hashes"][str(full_source)] == audit["runs"]["full"]["sha256"]
    assert history["eligible_history_records"] == 16
    assert history["counts"]["cold_correct"] == summary["full"]["top1_correct"]
    routing = next(r for r in audit["routing"] if r["threshold"] == .8)
    for key in ("direct", "direct_correct", "secondary_eligible", "manual_ambiguity", "manual_low"):
        assert routing[key] == history["counts"]["cold_" + key]
    for name in ("margin_table.tex", "cue_effect_table.tex"):
        table = PAPER / "figs/final_18" / name
        assert "HCS" not in sources[table]
        assert all(cue in sources[table] for cue in CUES)

    result = {
        "status": "passed", "scope": "Active four-cue paper and full-history appendix",
        "active_tex_sources": [str(p.relative_to(PAPER)) for p in sources],
        "active_figures": {str(p.relative_to(PAPER)): digest(p) for p in sorted(figures)},
        "records_checked": records, "candidates_checked": candidates,
        "gcs_changes_after_removing_hcs": len(differences),
        "original_nonzero_history_adjustments": nonzero_history,
        "four_cue_weights": expected_weights,
        "raw_result_hashes_unchanged": list(audit["runs"]),
        "cross_references_resolved": len(refs),
        "appendix_baseline_matches_main": True,
        "literature": "Existing citations unchanged; this check covers internal consistency, not a new citation audit.",
    }
    output = PAPER / "evidence/four_cue_consistency_audit.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("active_tex_sources", "active_figures")}, indent=2))


if __name__ == "__main__":
    main()
