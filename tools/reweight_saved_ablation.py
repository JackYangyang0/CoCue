"""Reweight saved candidate pools without rerunning scorers or secondary review."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from consistency.pipeline import compute_gcs, compute_effective_weights, gcs_contributions, decide_by_gcs
from evaluate_label_accuracy import read_candidate_gold, normalize_path, normalize_level

WEIGHTS = {"ECS": .17, "RCS": .30, "MVCS": .28, "CCS": .15, "HCS": .10}
SUMMARY_FIELDS = (
    "mcc_rank", "gcs_rank", "candidate_pool_rank", "candidate_sources",
    "rag_rank", "rag_score", "rule_rank", "rule_score", "gcs", "label", "level",
    "level_name", "module_scores", "module_score_semantics", "module_components",
)


def reweight_record(record):
    result = deepcopy(record)
    if record.get("status") != "ok":
        return result
    pool = result.get("full_candidate_pool")
    if not pool or not result.get("candidate_pool_audit", {}).get("complete"):
        raise ValueError("A complete saved candidate pool is required")
    disabled = set(result["candidate_pool_audit"]["disabled_modules"])
    for p in pool:
        if p["module_scores"].get("HCS") != 1 or p["hcs_policy"]["applied_adjustment"] != 0:
            raise ValueError("This reweighting requires neutral saved history scores")
        for module in disabled:
            if p["module_scores"].get(module) != 1:
                raise ValueError("Ablated module must retain its neutral-one score")
        p["gcs"] = compute_gcs(p["module_scores"], WEIGHTS, disabled)
        p["base_score_without_hcs"] = p["gcs"]
        p["effective_weights"] = compute_effective_weights(p["module_scores"], WEIGHTS, disabled)
        p["module_contributions"] = {
            **gcs_contributions(p["module_scores"], WEIGHTS, disabled), "HCS": 0.0,
        }
    pool.sort(key=lambda p: (
        p["gcs"], p.get("rule_score_normalized") or 0,
        p.get("rag_score") or 0, -int(p["candidate_pool_rank"]),
    ), reverse=True)
    for rank, p in enumerate(pool, 1):
        p["mcc_rank"] = p["gcs_rank"] = rank
        p["hcs_policy"]["within_tie_margin"] = pool[0]["gcs"] - p["gcs"] <= p["hcs_policy"]["tie_margin"]
    count = len(record["topk_summary"])
    if count < 1:
        raise ValueError("A successful result must include a ranked summary")
    result["topk_summary"] = [
        {**{key: deepcopy(p.get(key)) for key in SUMMARY_FIELDS},
         "decision": decide_by_gcs(p["gcs"])["action"]}
        for p in pool[:count]
    ]
    # The user requested that saved secondary verdicts and final actions be reused.
    result["topk_summary"][0]["decision"] = record["decision"]
    best = pool[0]
    result.update(security_label=best["label"], security_level=best["level"],
                  level_name=best["level_name"], gcs=best["gcs"])
    result["candidate_pool_audit"]["weights"] = dict(WEIGHTS)
    return result


def validate_record(old, new):
    changed = {"topk_summary", "full_candidate_pool", "candidate_pool_audit",
               "security_label", "security_level", "level_name", "gcs"}
    assert {k:v for k,v in old.items() if k not in changed} == {k:v for k,v in new.items() if k not in changed}
    if old.get("status") != "ok":
        assert old == new
        return
    before = {p["candidate_pool_rank"]:p for p in old["full_candidate_pool"]}
    pool = new["full_candidate_pool"]
    assert len(before) == len(pool)
    assert {k:v for k,v in old["candidate_pool_audit"].items() if k != "weights"} == {
        k:v for k,v in new["candidate_pool_audit"].items() if k != "weights"}
    mutable = {"gcs", "base_score_without_hcs", "effective_weights", "module_contributions",
               "mcc_rank", "gcs_rank", "hcs_policy"}
    for rank, p in enumerate(pool, 1):
        original = before[p["candidate_pool_rank"]]
        assert {k:v for k,v in p.items() if k not in mutable} == {k:v for k,v in original.items() if k not in mutable}
        assert p["mcc_rank"] == p["gcs_rank"] == rank
        assert abs(sum(p["module_contributions"].values()) - p["gcs"]) < 1e-6
    assert all(pool[i]["gcs"] >= pool[i+1]["gcs"] for i in range(len(pool)-1))
    assert (new["security_label"], new["security_level"], new["gcs"]) == (pool[0]["label"], pool[0]["level"], pool[0]["gcs"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/ablation-lastest")
    args = parser.parse_args()
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    backup = args.root.parent / ("ablation_backup_" + stamp + "_before_reweight")
    backup.mkdir()
    gold = read_candidate_gold(ROOT / "outputs/excel_table_label_candidates.json")
    gold = {t:{(f.label, f.level) for f in fs} for t,fs in gold.items()}
    staged = []
    report = {}
    for tag in ("full", "ecs", "rcs", "mvcs", "ccs", "hcs"):
        path = args.root / tag / "mysql_mcc_security_labels.jsonl"
        if not path.exists():
            continue
        saved = backup / tag / path.name
        saved.parent.mkdir(parents=True)
        shutil.copy2(path, saved)
        temp = path.with_name(path.name + ".reweighted.tmp")
        counts = {"records": 0, "correct": 0, "label_changes": 0, "failed": 0}
        seen = set()
        with saved.open(encoding="utf-8-sig") as reader, temp.open("w", encoding="utf-8") as writer:
            for line in reader:
                if not line.strip():
                    continue
                old = json.loads(line)
                key = old.get("recovery_id") or (old["table_name"], old["record_id"])
                if key in seen:
                    raise ValueError("Duplicate record identity")
                seen.add(key)
                new = reweight_record(old)
                validate_record(old, new)
                counts["records"] += 1
                counts["failed"] += new["status"] != "ok"
                counts["label_changes"] += (old.get("security_label"),old.get("security_level")) != (new.get("security_label"),new.get("security_level"))
                pair = (normalize_path(new.get("security_label")), normalize_level(new.get("security_level")))
                counts["correct"] += new["status"] == "ok" and pair in gold[new["table_name"].lower()]
                writer.write(json.dumps(new, ensure_ascii=False) + "\n")
        counts["accuracy"] = counts["correct"] / counts["records"]
        report[tag] = counts
        staged.append((temp,path))
        print(tag, json.dumps(counts), flush=True)
    for temp,path in staged:
        temp.replace(path)
    manifest = {"operation": "offline_candidate_reweighting", "weights": WEIGHTS,
                "backup_directory": str(backup), "secondary_review": "preserved_without_new_calls",
                "record_decisions": "preserved", "results": report}
    (args.root / ("reweight_manifest_" + stamp + ".json")).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("BACKUP", backup, flush=True)


if __name__ == "__main__":
    main()
