"""Recompute four-cue evidence with equal redistribution after cue deletion.

Cached predictions only. No inference calls or changes to source data/GT.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import socket
import numpy as np
import analyze_cached_controls as c

RAW = np.array([.17, .30, .28, .15])
FULL = np.array([.195, .325, .305, .175])

def weights_after_deletion(cue=None):
    w = FULL.copy()
    if cue:
        i = c.CUES.index(cue)
        w += w[i] / 3
        w[i] = 0
    assert np.isclose(w.sum(), 1)
    return w

def score(cache, cue=None):
    c.WEIGHTS = weights_after_deletion(cue)
    return c.fuse(cache.scores, cache.valid, removed=() if cue is None else (cue,))

def metrics(cache, result, full=None):
    finite = np.isfinite(result['margin'])
    row = dict(records=len(cache.ids), correct=int(result['correct'].sum()),
               top1_accuracy=float(result['correct'].mean()), mrr_at_5=float(result['rr'].mean()),
               scenario_macro_top1=float(np.mean([result['correct'][cache.groups == j].mean() for j in range(len(cache.group_names))])),
               mean_margin=float(result['margin'][finite].mean()) if finite.any() else None,
               margin_records=int(finite.sum()), candidate_recall=float(cache.gold.any(axis=1).mean()),
               mean_candidates=float(cache.valid.sum(axis=1).mean()))
    if full:
        row['restoration_corrections'] = int(np.sum(full['correct'] & ~result['correct']))
        row['restoration_harms'] = int(np.sum(~full['correct'] & result['correct']))
        a = np.where(full['rank'] > 0, full['rank'], np.inf)
        b = np.where(result['rank'] > 0, result['rank'], np.inf)
        row['restoration_rank_improved'] = int(np.sum(a < b))
        row['restoration_rank_worsened'] = int(np.sum(a > b))
    return row

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--shuffles', type=int, default=1000)
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        p.error('Choose an empty output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    socket.create_connection = c.forbid_network
    socket.socket.connect = c.forbid_network
    audit = json.loads((c.ROOT/'paper_cocue/evidence/scope_18_scenarios_20261127/run_audit.json').read_text())
    sources = {v:c.ROOT/f'outputs/ablation-lastest/{v}/mysql_mcc_security_labels.jsonl' for v in ('full','ecs','rcs','mvcs','ccs')}
    protected = list(sources.values()) + [c.ROOT/'outputs/excel_table_label_candidates.json', c.ROOT/'paper_cocue/evidence/record_label_overrides.json', c.ROOT/'paper_cocue/evidence/evaluation_scope.json']
    before = {str(s):c.digest(s) for s in protected}
    c.WEIGHTS = RAW.copy()
    print('Loading full cache', flush=True)
    cache = c.load_cache(sources['full'], audit)
    reproduction = np.max(np.abs(c.fuse(cache.scores, cache.valid)[cache.valid]-cache.saved_gcs[cache.valid]))
    assert reproduction <= 1.00001e-6
    scores = score(cache)
    full = c.evaluate(cache, scores)
    assert full['correct'].sum() == 16376
    rows, scenario_rows, record_rows = [], [], []
    fixed = {}
    for cue in (None,) + c.CUES:
        name = 'full' if cue is None else 'drop_'+cue
        result = c.evaluate(cache, score(cache, cue), removed=() if cue is None else (cue,))
        fixed[name] = result
        rows.append(dict(protocol='fixed_pool', condition=name, weights=weights_after_deletion(cue).tolist(), **metrics(cache, result, full)))
        for j,t in enumerate(cache.group_names):
            mask = cache.groups == j
            scenario_rows.append(dict(protocol='fixed_pool',condition=name,scenario=t,records=int(mask.sum()),correct=int(result['correct'][mask].sum()),top1_accuracy=float(result['correct'][mask].mean()),mrr_at_5=float(result['rr'][mask].mean())))
        for i,rid in enumerate(cache.ids):
            record_rows.append(dict(condition=name,record_id=rid,scenario=cache.scenarios[i],correct=bool(result['correct'][i]),rank=int(result['rank'][i]),margin=float(result['margin'][i])))
    print('Fixed-pool deletion complete', flush=True)
    for cue in c.CUES:
        v = cue.lower()
        print('Loading branch-disabled cache: '+v, flush=True)
        c.WEIGHTS = RAW.copy()
        other = c.load_cache(sources[v], audit, variant=v)
        if cue in ('ECS','RCS'):
            first = json.loads(sources[v].open().readline())
            gen = first['candidate_generation_audit']
            assert gen['enabled'][cue] is False, gen
        result = c.evaluate(other, score(other, cue), removed=(cue,), require_margin=False)
        lookup = {(t,r):i for i,(t,r) in enumerate(zip(cache.scenarios,cache.ids))}
        ix = [lookup[(t,r)] for t,r in zip(other.scenarios,other.ids)]
        aligned = {k:v[ix] for k,v in full.items()}
        rows.append(dict(protocol='branch_disabled',condition='drop_'+cue,weights=weights_after_deletion(cue).tolist(),**metrics(other,result,aligned)))
        for j,t in enumerate(other.group_names):
            mask = other.groups == j
            scenario_rows.append(dict(protocol='branch_disabled',condition='drop_'+cue,scenario=t,records=int(mask.sum()),correct=int(result['correct'][mask].sum()),top1_accuracy=float(result['correct'][mask].mean()),mrr_at_5=float(result['rr'][mask].mean())))
    comparators=[]
    for name,w,rawscore in [('Semantic first',None,cache.tie_rag),('ECS + RCS',np.array([.195,.325,0,0]),None),('MVCS-only order',None,1-np.nan_to_num(cache.scores[:,:,2],nan=1.)),('CoCue',FULL,None)]:
        if w is not None:
            c.WEIGHTS = w
            s = c.fuse(cache.scores,cache.valid)
        else:
            s = np.where(cache.valid,rawscore,-np.inf)
        result = c.evaluate(cache,s)
        comparators.append(dict(condition=name,**metrics(cache,result,full)))
    c.WEIGHTS=FULL.copy()
    available=np.isfinite(cache.scores)
    den=(available*FULL).sum(axis=2)
    utility=np.nan_to_num(cache.scores).copy(); utility[:,:,2:]=1-utility[:,:,2:]
    terms=np.divide(available*FULL,den[:,:,None],out=np.zeros_like(utility),where=den[:,:,None]>0)*utility
    positive=np.argmax(np.where(cache.gold,scores,-np.inf),axis=1)
    negative=np.argmax(np.where(cache.valid & ~cache.gold,scores,-np.inf),axis=1)
    index=np.arange(len(cache.ids))
    pair_terms=terms[index,positive]-terms[index,negative]
    assert np.max(np.abs(pair_terms.sum(axis=1)-full['margin'])) <= 1.00001e-6
    contributions=[]
    for j,cue in enumerate(c.CUES):
        delta=terms[index,positive,j]-terms[index,negative,j]
        contributions.append(dict(cue=cue,positive=int((delta>1e-9).sum()),negative=int((delta < -1e-9).sum()),zero=int((np.abs(delta)<=1e-9).sum()),mean=float(delta.mean())))
    margin_delta=full['margin']-fixed['drop_CCS']['margin']
    ccs_margin=dict(full=float(full['margin'].mean()),deleted=float(fixed['drop_CCS']['margin'].mean()),change=float(margin_delta.mean()),wider=int((margin_delta>1e-6).sum()),narrower=int((margin_delta < -1e-6).sum()),same=int((np.abs(margin_delta)<=1e-6).sum()))
    c.csv_write(args.output/'ablations.csv',rows)
    c.csv_write(args.output/'by_scenario.csv',scenario_rows)
    c.csv_write(args.output/'fixed_pool_records.csv',record_rows)
    c.csv_write(args.output/'comparators.csv',comparators)
    c.csv_write(args.output/'contributions.csv',contributions)
    c.WEIGHTS=FULL.copy()
    shuffle,trials=c.shuffle_experiment(cache,full,args.shuffles,20261128,args.output)
    acceptance,sweeps=c.acceptance_controls(cache,scores,full,args.output)
    summary=dict(weights=dict(zip(c.CUES,FULL.tolist())),audit=cache.audit,ablations=rows,comparators=comparators,contributions=contributions,ccs_margin=ccs_margin,ccs_shuffle=shuffle,acceptance=acceptance)
    c.json_write(args.output/'summary.json',summary)
    after={str(s):c.digest(s) for s in protected}
    assert before==after
    c.json_write(args.output/'protocol.json',dict(weights=summary['weights'],deletion='Remove scoring term and associated tie-break; distribute its full weight equally among remaining three; normalize available scores only',fixed_pool='Full candidate pools and score caches held fixed',branch_disabled='Separate saved runs with the named module and its candidate-generation branch disabled, rescored with equal redistribution',llm_calls=0,seed=20261128,shuffles=args.shuffles,raw_gcs_reproduction_max=float(reproduction),source_hashes=before,source_hashes_unchanged=True))
    print('Completed: '+str(args.output),flush=True)

if __name__=='__main__':
    main()
