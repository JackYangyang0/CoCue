"""Apply cached historical neighbor agreement to the revised four-cue scores."""
import json
import numpy as np
import analyze_cached_controls as c
from revise_cocue_evidence import RAW, FULL, score, metrics

out=c.ROOT/'outputs/paper_revision_equal_share_20261128'
source=c.ROOT/'outputs/hcs_fixed_pool_20261127_full_history/paired_results.jsonl'
audit=json.loads((c.ROOT/'paper_cocue/evidence/scope_18_scenarios_20261127/run_audit.json').read_text())
c.WEIGHTS=RAW.copy()
cache=c.load_cache(c.ROOT/'outputs/ablation-lastest/full/mysql_mcc_security_labels.jsonl',audit)
s=score(cache); full=c.evaluate(cache,s)
lookup={(t,r):i for i,(t,r) in enumerate(zip(cache.scenarios,cache.ids))}
h=np.full(s.shape,np.nan); seen=set()
for line in source.open():
    r=json.loads(line); key=(r['table_name'],r['record_id'])
    if key not in lookup: continue
    assert key not in seen; seen.add(key)
    i=lookup[key]
    assert r['schema_sha256']==cache.schemas[i]
    candidates={(x['label'],x['level']):x for x in r['candidates']}
    for j,key2 in enumerate(zip(cache.labels[i],cache.levels[i])):
        x=candidates[key2]
        for k,cue in enumerate(c.CUES):
            original=x['module_scores'][cue]
            assert (original is None and np.isnan(cache.scores[i,j,k])) or original==cache.scores[i,j,k]
        value=x['module_scores']['HCS']; h[i,j]=np.nan if value is None else value
assert len(seen)==len(cache.ids)
near=(s.max(axis=1)[:,None]-s <= .03+1e-12)&cache.valid&np.isfinite(h)
adjust=np.where(near,np.round(.02*(1-np.nan_to_num(h,nan=1)),6),0.)
new=np.where(cache.valid,np.round(np.clip(s-adjust,0,1),6),-np.inf)
result=c.evaluate(cache,new)
delta=result['margin']-full['margin']
summary={'four_cue':metrics(cache,full),'with_hcs':metrics(cache,result,full),
 'label_changes':int(np.sum(result['winner']!=full['winner'])),
 'adjusted_candidates':int(np.sum(adjust>0)), 'adjusted_records':int(np.sum((adjust>0).any(axis=1))),
 'margin_change':float(delta.mean()),'wider':int(np.sum(delta>1e-6)), 'narrower':int(np.sum(delta < -1e-6)), 'same':int(np.sum(np.abs(delta)<=1e-6)),
 'routing_before':c.route(s,cache.valid,full,'unique_threshold')[0],
 'routing_after':c.route(new,cache.valid,result,'unique_threshold')[0],
 'source_sha256':c.digest(source),'weights':dict(zip(c.CUES,FULL.tolist())),
 'protocol':'Existing target-derived historical library; reuse all cached neighbor agreements; recompute near-leading membership and bounded deductions under revised four-cue weights'}
c.json_write(out/'hcs_extension.json',summary)
print(json.dumps(summary,indent=2))
