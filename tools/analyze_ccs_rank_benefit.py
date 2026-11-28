"""Audit CCS rank changes on fixed full pools; never rerun the model."""
import json
import sys
import hashlib
import csv
import statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from consistency.pipeline import compute_gcs
from evaluate_label_accuracy import normalize_path
from cocue_reference import included, load_reference, record_options, OVERRIDES, evidence_directory

def main():
    gold=load_reference(); overrides=json.loads(OVERRIDES.read_text())
    source=ROOT/'outputs/ablation-lastest/full/mysql_mcc_security_labels.jsonl'
    totals={'n':0,'improved':0,'worsened':0,'unchanged':0,'top1_corrections':0,'top1_harms':0}
    changed=[]; rr_delta=0.0; margin_rows=[]
    for line in source.open():
        r=json.loads(line)
        if not included(r): continue
        targets={label for label,_ in record_options(r,gold,overrides)}
        pool=r['full_candidate_pool']; w=r['candidate_pool_audit']['weights']
        neutral=sorted([dict(c,gcs=compute_gcs(c['module_scores'],w,{'CCS'})) for c in pool],key=lambda c:(c['gcs'],
            c.get('rule_score_normalized')or 0,c.get('rag_score')or 0,-c['candidate_pool_rank']),reverse=True)
        rank=lambda items:next((i for i,c in enumerate(items,1) if normalize_path(c['label']) in targets),None)
        before,after=rank(neutral),rank(pool)
        assert before is not None and after is not None
        def margin(items):
            correct=[c['gcs'] for c in items if normalize_path(c['label']) in targets]
            incorrect=[c['gcs'] for c in items if normalize_path(c['label']) not in targets]
            assert correct and incorrect
            return max(correct)-max(incorrect)
        before_margin,after_margin=margin(neutral),margin(pool)
        delta=after_margin-before_margin
        margin_rows.append({'record_id':r['record_id'],'table_name':r['table_name'],
                            'neutral_margin':before_margin,'full_margin':after_margin,
                            'delta':delta,'change':'improved' if delta>1e-6 else 'worsened' if delta < -1e-6 else 'unchanged'})
        totals['n']+=1; totals['improved']+=after<before; totals['worsened']+=after>before; totals['unchanged']+=after==before
        totals['top1_corrections']+=after==1 and before!=1
        totals['top1_harms']+=after!=1 and before==1
        rr_delta+=(1/after if after<=5 else 0)-(1/before if before<=5 else 0)
        if before!=after:
            changed.append({'record_id':r['record_id'],'table_name':r['table_name'],
                            'without_ccs_rank':before,'with_ccs_rank':after,'targets':sorted(targets)})
    dest=evidence_directory()
    summary=json.loads((dest/'summary.json').read_text())
    margin_change={'n':len(margin_rows),'tolerance':1e-6,
                  'definition':'Maximum correct-category GCS minus maximum incorrect-category GCS, reselected separately in each condition',
                  'mean_before':statistics.mean(x['neutral_margin'] for x in margin_rows),
                  'mean_after':statistics.mean(x['full_margin'] for x in margin_rows),
                  'mean_delta':statistics.mean(x['delta'] for x in margin_rows),
                  'median_delta':statistics.median(x['delta'] for x in margin_rows)}
    for name in ('improved','worsened','unchanged'):
        margin_change[name]=sum(x['change']==name for x in margin_rows)
        margin_change[name+'_ratio']=margin_change[name]/len(margin_rows)
    with (dest/'ccs_paired_margins.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(margin_rows[0]))
        writer.writeheader(); writer.writerows(margin_rows)
    result={'counts':totals,'delta_mrr5':rr_delta/totals['n'],'changed_records':changed,
            'paired_margin_change':margin_change,
            'margin':summary['contributions']['modules']['CCS'],
            'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'protocol':summary['protocol'],'intervention':'Neutral-one CCS utility, original weight retained; other scores and candidates fixed'}
    (dest/'ccs_rank_benefit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
