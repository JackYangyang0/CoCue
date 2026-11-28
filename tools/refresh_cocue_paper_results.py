"""Recompute paper evidence from saved runs; no model or database requests."""
import hashlib
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import analyze_full_candidate_pool as analysis
from cocue_reference import load_reference, record_options, field_gold, OVERRIDES, included, evidence_directory, scope_config
from audit_cocue_cold_start import main as audit_main
from evaluate_cocue_baselines import evaluate_baselines

def export_csv(output, summary, rows):
    record_rows = []
    for r in rows:
        flat = {k: v for k, v in r.items() if k not in {"full", "baseline", "contribution_deltas", "retrieval", "execution_audit"}}
        flat.update({"retrieval_complete": (r["retrieval"] or {}).get("complete"),
                     "elapsed_seconds": (r.get("execution_audit") or {}).get("elapsed_seconds"),
                     "prediction_valid": (r.get("execution_audit") or {}).get("prediction_valid")})
        flat.update({f"{method}_{k}": v for method in ("full", "baseline") for k, v in r[method].items()})
        flat.update({"corrected": bool(r["full"]["top1"] and not r["baseline"]["top1"]),
                     "harmed": bool(r["baseline"]["top1"] and not r["full"]["top1"])})
        flat.update({f"margin_{m}": (r["contribution_deltas"] or {}).get(m) for m in analysis.MODULES})
        record_rows.append(flat)
    analysis.write_csv(output / "record_comparison.csv", record_rows)
    analysis.write_csv(output / "table_comparison.csv", [{
        "table_name": t, "records": s["total_records"],
        "full_top1": s["full"]["top1_accuracy"], "baseline_top1": s["ecs_rcs_baseline"]["top1_accuracy"],
        "full_mrr": s["full"]["mrr_full_pool"], "baseline_mrr": s["ecs_rcs_baseline"]["mrr_full_pool"],
        "corrections": s["corrections"], "harms": s["harms"], "net_corrections": s["net_corrections"],
    } for t, s in summary["by_table"].items()])
    analysis.write_csv(output / "module_contributions.csv", [
        {"scope": scope, "module": m, **v}
        for scope, s in [("ALL", summary), *summary["by_table"].items()]
        for m, v in s["contributions"]["modules"].items()
    ])
    analysis.write_csv(output / "candidate_recall.csv", [
        {"scope": scope, "stage": name, **v}
        for scope, s in [("ALL", summary), *summary["by_table"].items()]
        for name, v in s["retrieval"]["stages"].items()
    ])
    analysis.write_csv(output / "candidate_recall_records.csv", [
        {"table_name": r["table_name"], "record_id": r["record_id"], "status": r["status"],
         "collected": r["retrieval"] is not None,
         **{f"{name}_{key}": value for name, stage in (r["retrieval"] or {}).get("stages", {}).items() for key, value in stage.items()}}
        for r in rows
    ])

def main():
    if '--skip-audit' not in sys.argv:
        audit_main()
    dest = evidence_directory()
    dest.mkdir(parents=True, exist_ok=True)
    gold = load_reference(); overrides = json.loads(OVERRIDES.read_text())
    original = analysis.analyze_record
    def per_record(record, unused):
        t = record['table_name'].lower()
        return original(record, {t: field_gold(t, record_options(record, gold, overrides))})
    analysis.analyze_record = per_record
    original_read = analysis.read_jsonl
    def included_jsonl(path):
        for line, record in original_read(path):
            if included(record):
                yield line, record
    analysis.read_jsonl = included_jsonl
    full = ROOT / 'outputs/ablation-lastest/full/mysql_mcc_security_labels.jsonl'
    summary, rows = analysis.analyze_file(full, {})
    export_csv(dest, summary, rows)
    gold_path = ROOT / 'outputs/excel_table_label_candidates.json'
    summary['protocol'] = {
        'scope': scope_config(), 'reference_overrides': overrides,
        'gold_sha256': hashlib.sha256(gold_path.read_bytes()).hexdigest(),
        'reference_overrides_sha256': hashlib.sha256(OVERRIDES.read_bytes()).hexdigest(),
        'correctness': 'Exact category path only, record overrides replace scenario labels',
        'input': str(full), 'source_sha256': hashlib.sha256(full.read_bytes()).hexdigest(),
    }
    (dest/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    full_ids = set()
    n = 0
    for line in full.open():
        r = json.loads(line); key = (r['table_name'].lower(), r['record_id'])
        if not included(r): continue
        assert key not in full_ids; full_ids.add(key); n += 1
    baseline_payload = evaluate_baselines(summary, full_ids)
    metrics = baseline_payload['methods']
    (dest/'baseline_top1.json').write_text(json.dumps(baseline_payload,ensure_ascii=False,indent=2))
    print(json.dumps({'baselines':metrics,'full':summary['full'],'support_only':summary['ecs_rcs_baseline'],'comparison':summary.get('comparison'),'contributions':summary['contributions']},ensure_ascii=False))

if __name__=='__main__':main()
