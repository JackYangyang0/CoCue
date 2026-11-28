"""Read-only audit of the expanded cold-start runs and fixed-pool cue effects."""
import json
import hashlib
import sys
from pathlib import Path
from collections import Counter, defaultdict
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_label_accuracy import read_candidate_gold, normalize_path, normalize_level
from consistency.pipeline import compute_gcs
from cocue_reference import load_reference, record_options, OVERRIDES, included, evidence_directory, scope_config

def route(pool, threshold, review_threshold=0.60, valid=True):
    """Count distinct full-pool label/grade pairs; ambiguity overrides acceptance."""
    if not valid or not pool:
        return 'manual_low'
    scores = {}
    for c in pool:
        key = (normalize_path(c.get('label')), normalize_level(c.get('level')))
        scores[key] = max(scores.get(key, -1), c['gcs'])
    high = sum(score >= threshold for score in scores.values())
    if high >= 2:
        return 'manual_ambiguity'
    if high == 1:
        return 'direct'
    return 'secondary_eligible' if max(scores.values()) >= review_threshold else 'manual_low'

def main():
    root = ROOT / 'outputs/ablation-lastest'
    output = evidence_directory()
    output.mkdir(parents=True, exist_ok=True)
    gold_path = ROOT / 'outputs/excel_table_label_candidates.json'
    gold = load_reference()
    overrides = json.loads(OVERRIDES.read_text())
    pair = lambda c:(normalize_path(c.get('label')),normalize_level(c.get('level')))
    metrics = {'gold_sha256':hashlib.sha256(gold_path.read_bytes()).hexdigest(),'runs':{},'fixed_pool_removals':{}}
    metrics['reference_overrides_sha256'] = hashlib.sha256(OVERRIDES.read_bytes()).hexdigest()
    metrics['correctness'] = 'Exact category path; security grade is not evaluated'
    metrics['scope'] = scope_config()
    metrics['reference_overrides'] = overrides
    full_ids = None
    for tag in ['full','ecs','rcs','mvcs','ccs']:
        path = root / tag / 'mysql_mcc_security_labels.jsonl'
        initial_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        counters=Counter(); groups=defaultdict(Counter); history=Counter(); ids=set(); weights=set()
        routing = {round(i/100,2):Counter() for i in range(60,96)}
        effects={m:Counter() for m in ['ECS','RCS','MVCS','CCS','HCS']}
        for line in path.open(encoding='utf-8'):
            r=json.loads(line); t=r['table_name'].lower(); key=(t,r['record_id'])
            if not included(r): continue
            assert key not in ids; ids.add(key)
            assert t in gold, t
            pool=r.get('full_candidate_pool') or []; options=record_options(r, gold, overrides)
            correct=lambda c:pair(c) in options
            rank=next((i for i,c in enumerate(pool,1) if correct(c)),None)
            vals={'n':1,'failed':int(r.get('status')!='ok'),
                  'top1':int(rank==1),'top3':int(rank is not None and rank<=3),
                  'top5':int(rank is not None and rank<=5),
                  'mrr5':1/rank if rank is not None and rank<=5 else 0}
            counters.update(vals); groups[t].update(vals)
            if tag == 'full':
                for threshold, counts in routing.items():
                    category = route(pool, threshold, valid=r.get('status')=='ok')
                    counts[category] += 1
                    counts['n'] += 1
                    if category == 'direct':
                        counts['direct_correct'] += int(rank == 1)
                    counts['winner_only_high'] += int(bool(pool) and pool[0]['gcs'] >= threshold)
            if not pool: continue
            weights.add(json.dumps(r['candidate_pool_audit']['weights'],sort_keys=True))
            for c in pool:
                a=c.get('module_availability',{}).get('HCS',{})
                history['candidates']+=1
                history['defaulted_no_evidence']+=int(a.get('defaulted') is True and a.get('evidence_available') is False)
                history['nonzero_adjustment']+=int(c['hcs_policy']['applied_adjustment']!=0)
                history['nonneutral_score']+=int(c['module_scores']['HCS']!=1)
            if tag=='full':
                w=r['candidate_pool_audit']['weights']
                for m in effects:
                    ranked=sorted(pool,key=lambda c:(compute_gcs(c['module_scores'],w,{m}),
                        c.get('rule_score_normalized') or 0,c.get('rag_score') or 0,-c['candidate_pool_rank']),reverse=True)
                    removed_rank=next((i for i,c in enumerate(ranked,1) if correct(c)),None)
                    effects[m].update({'n':1,'corrections':int(correct(pool[0]) and not correct(ranked[0])),
                        'harms':int(not correct(pool[0]) and correct(ranked[0])),
                        'rank_improved':int(rank is not None and removed_rank is not None and rank<removed_rank),
                        'rank_worsened':int(rank is not None and removed_rank is not None and rank>removed_rank),
                        'delta_mrr5':vals['mrr5']-(1/removed_rank if removed_rank is not None and removed_rank<=5 else 0)})
        if full_ids is None: full_ids=ids
        assert ids==full_ids, 'Record identity mismatch'
        final_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        assert initial_hash == final_hash, f'Source changed during audit: {path}'
        metrics['runs'][tag]={'counts':dict(counters),'by_scenario':dict(groups),'history_audit':dict(history),
                             'weights':[json.loads(w) for w in weights],
                             'source':str(path),'sha256':final_hash}
        if tag=='full':
            metrics['fixed_pool_removals']={m:dict(v) for m,v in effects.items()}
            metrics['routing'] = [{'threshold':t, **dict(c)} for t,c in routing.items()]
            for c in routing.values():
                assert sum(c[k] for k in ['direct','manual_ambiguity','secondary_eligible','manual_low']) == c['n']
                assert c['direct'] + c['manual_ambiguity'] == c['winner_only_high']
            metrics['routing_protocol'] = {'review_threshold':0.60, 'accept_comparison':'>=',
                'direct':'exactly one distinct full-pool category/grade pair meets threshold',
                'manual_ambiguity':'at least two distinct pairs meet threshold',
                'secondary_eligible':'none meets accept threshold; leading score >= 0.60',
                'manual_low':'leading score < 0.60 or failed labeling',
                'review_outcomes':'not replayed; cached review decisions are not reused'}
    (output/'run_audit.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:{'counts':v['counts'],'history_audit':v['history_audit'],'scenarios':len(v['by_scenario'])} for k,v in metrics['runs'].items()},indent=2))
    print(json.dumps(metrics['fixed_pool_removals'],indent=2))
if __name__=='__main__':main()
