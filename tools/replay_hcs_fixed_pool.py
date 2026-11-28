"""Replay only HCS on frozen pools, using isolated or complete history.

No database or LLM calls. Source-disjointness is checked mechanically; it does
not establish independent collection or adjudication of the history labels.
"""
import argparse
import copy
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from consistency.base import LabelingInput, compact_data_description_for_scoring
from consistency.history_consistency import HistoryConsistency, HistoryLabelStore
from consistency.pipeline import apply_guarded_hcs_scoring, compute_gcs
from cocue_reference import OVERRIDES, SCOPE, included, load_reference, record_options
from evaluate_label_accuracy import normalize_path
from audit_cocue_cold_start import route


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def stable(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), default=str)


def read_rows(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)


def source_name(row):
    return str(row.get('table_name') or '').strip().strip('`').casefold()


def fingerprints(raw):
    context = raw.get('database_context') or {}
    values = raw.get('masked_record')
    if not isinstance(values, dict):
        values = {k: v for k, v in raw.items() if k not in {
            'table_name', 'table_comment', 'database_context', 'field_comments'}}
    fields = context.get('fields') or [{'field_name': k} for k in values]
    names = sorted(str(f['field_name']).casefold() for f in fields if f.get('field_name'))
    return stable(names), stable(values)


class CachedHistoryStore(HistoryLabelStore):
    """Reuse retrieval across candidates only; exactly the existing TF-IDF retriever."""
    def retrieve(self, query, top_k=5, exclude_table=None):
        key = (query, top_k, exclude_table)
        if key != getattr(self, '_key', None):
            self._items = super().retrieve(query, top_k, exclude_table)
            self._key = key
        return self._items


def replay_pool(row, labeling_input, history):
    original = row['full_candidate_pool']
    audit = row['candidate_pool_audit']
    states, details = [], []
    for candidate in original:
        assert candidate['hcs_policy']['applied_adjustment'] == 0
        assert abs(compute_gcs(candidate['module_scores'], audit['weights'])-candidate['gcs']) <= 1e-6
        result = history.compute(labeling_input, {'candidate_label': {
            'label': candidate['label'], 'security_level': candidate['level']}})
        scores = dict(candidate['module_scores'], HCS=result.score)
        states.append({'candidate_summary': {'module_scores': scores},
                       'GCS': {'weights': dict(audit['weights']), 'ablated_modules': []}})
        details.append(result.details)
    apply_guarded_hcs_scoring(states, audit['hcs_tie_margin'], audit['hcs_max_adjustment'])
    replay = []
    for candidate, state in zip(original, states):
        new = copy.deepcopy(candidate)
        new['module_scores'] = state['candidate_summary']['module_scores']
        new['gcs'] = state['GCS']['score']
        new['hcs_policy'] = state['GCS']['hcs_policy']
        for cue in ('ECS', 'RCS', 'MVCS', 'CCS'):
            assert new['module_scores'][cue] == candidate['module_scores'][cue]
        replay.append(new)
    replay.sort(key=lambda c: (c['gcs'], c.get('rule_score_normalized') or 0,
                              c.get('rag_score') or 0, -c['candidate_pool_rank']), reverse=True)
    return replay, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', type=Path, default=ROOT/'outputs/ablation-lastest/full/mysql_mcc_security_labels.jsonl')
    parser.add_argument('--history', type=Path, default=ROOT/'data/history_labels.jsonl')
    parser.add_argument('--history-policy', choices=['source_disjoint', 'full'], default='source_disjoint',
                        help='full retains every history entry; per-record same-source exclusion still applies')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists(): raise ValueError('Use a new output directory to preserve previous experiments')
    frozen = [args.full, args.history, OVERRIDES, SCOPE, ROOT/'outputs/excel_table_label_candidates.json']
    hashes = {str(p): digest(p) for p in frozen}
    original_sources, record_ids, wanted = set(), set(), set()
    for r in read_rows(args.full):
        original_sources.add(source_name(r)); record_ids.add(r['record_id'])
        if included(r): wanted.add((source_name(r), r['record_id']))
    inputs = {}; input_files = []
    for name in ('baseline_rag', 'baseline_rule_based', 'baseline_simple_rule_based', 'baseline_llm_direct'):
        p = ROOT/f'outputs/ablation-lastest/baselines/{name}/{name}.json'
        if not p.exists(): continue
        input_files.append(p); hashes[str(p)] = digest(p)
        for r in json.loads(p.read_text())['results']:
            key = (source_name(r), r['record_id'])
            b = r.get('baseline_result') or {}
            desc = (b.get('input') or {}).get('data_description')
            meta = b.get('metadata') or {}
            if key in wanted and desc and meta.get('raw'):
                previous = inputs.get(key)
                if previous:
                    assert stable(previous['metadata']['raw']) == stable(meta['raw']), f'Conflicting input: {key}'
                else: inputs[key] = {'description': desc, 'metadata': meta, 'source': str(p)}
        if wanted <= inputs.keys(): break
    assert wanted <= inputs.keys(), f'Missing verified input records: {wanted-inputs.keys()}'
    schemas, values = set(), set()
    for item in inputs.values():
        schema, value = fingerprints(item['metadata']['raw']); schemas.add(schema); values.add(value)
    retained, rejected, overlap_audit = [], [], []
    for r in read_rows(args.history):
        reasons = []
        if not source_name(r): reasons.append('missing_source_identifier')
        if source_name(r) in original_sources: reasons.append('source_in_original_evaluation')
        if r.get('record_id') in record_ids: reasons.append('record_id_overlap')
        raw = r.get('raw') or {}
        if not raw: reasons.append('missing_raw_evidence')
        schema, value = fingerprints(raw)
        if schema in schemas: reasons.append('field_structure_overlap')
        if value in values: reasons.append('record_content_overlap')
        if reasons:
            overlap_audit.append({'record_id': r.get('record_id'), 'table_name': source_name(r), 'reasons': reasons})
        if reasons and args.history_policy == 'source_disjoint': rejected.append(overlap_audit[-1])
        else: retained.append(r)
    if not retained: raise ValueError('No eligible history after isolation; no warm-start result can be reported')
    args.output_dir.mkdir(parents=True)
    snapshot = args.output_dir/f'history_{args.history_policy}.jsonl'
    snapshot.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in retained))
    protocol = {
        'status': 'running', 'created_at': datetime.now().astimezone().isoformat(),
        'intervention': 'Only HCS recomputed; original candidate pools, all other cue scores, weights and tie breakers fixed',
        'history_top_k': 5, 'minimum_similarity': .05,
        'history_policy': args.history_policy, 'exclude_current_table_per_record': True,
        'history_origin': 'Author-designated history_labels; source metadata retained without relabeling',
        'independence': ('Complete existing history library replay; NOT an independent-history evaluation'
                         if args.history_policy == 'full' else
                         'Source/record/schema isolation checked; independent collection and annotation NOT established'),
        'history_source_counts': dict(Counter(r.get('history_source', '') for r in retained)),
        'overlap_checked_against_original_sources': sorted(original_sources),
        'history_overlap_audit': overlap_audit,
        'retained_history_records': len(retained), 'retained_sources': [source_name(r) for r in retained],
        'rejected_history': rejected, 'history_snapshot_sha256': digest(snapshot),
        'scope': json.loads(SCOPE.read_text()), 'reference_overrides': json.loads(OVERRIDES.read_text()),
        'input_hashes': hashes, 'input_join': 'ID plus exact masked-record recovery hash plus compact-schema hash',
        'correctness': 'Exact category path only; no Top-3/Top-5 result reported',
        'code_hashes': {str(p): digest(p) for p in [Path(__file__), ROOT/'consistency/history_consistency.py', ROOT/'consistency/pipeline.py']},
    }
    (args.output_dir/'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2))
    (args.output_dir/'replay_script_snapshot.py').write_text(Path(__file__).read_text())
    store = CachedHistoryStore(history_path=snapshot, records=retained)
    history = HistoryConsistency(store, top_k=5, min_retrieval_score=.05, exclude_current_table=True)
    gold, overrides = load_reference(), json.loads(OVERRIDES.read_text())
    counts, scenarios = Counter(), defaultdict(Counter)
    changed, seen = [], set()
    def write_result(out, row): out.write(json.dumps(row, ensure_ascii=False)+'\n')
    with (args.output_dir/'paired_results.jsonl').open('w') as out:
        for r in read_rows(args.full):
            if not included(r): continue
            key = (source_name(r), r['record_id']); assert key not in seen; seen.add(key)
            item = inputs[key]; raw = item['metadata']['raw']; masked = raw['masked_record']
            recovery = 'sha256:'+hashlib.sha256(f"{r['table_name']}\n{stable(masked)}".encode()).hexdigest()
            assert recovery == r['recovery_id'], f'Input identity mismatch: {key}'
            sh = hashlib.sha256(compact_data_description_for_scoring(item['description']).encode()).hexdigest()
            assert sh == r['candidate_generation_audit']['schema_sha256'], f'Schema mismatch: {key}'
            before = r['full_candidate_pool']
            after, evidence = replay_pool(r, LabelingInput(item['description'], item['metadata']), history)
            # GT is consulted only after prediction; history retrieval never sees it.
            targets = {label for label, _ in record_options(r, gold, overrides)}
            ok = lambda c: normalize_path(c['label']) in targets
            correct_before, correct_after = ok(before[0]), ok(after[0])
            rank = lambda pool: next((i for i,c in enumerate(pool, 1) if ok(c)), None)
            margin = lambda pool: max(c['gcs'] for c in pool if ok(c))-max(c['gcs'] for c in pool if not ok(c))
            adjusted = sum(abs(c['hcs_policy']['applied_adjustment']) > 1e-6 for c in after)
            delta = margin(after)-margin(before)
            cold_route, history_route = route(before,.8), route(after,.8)
            record_counts = {
                'n': 1, 'cold_correct': int(correct_before), 'history_correct': int(correct_after),
                'corrections': int(correct_after and not correct_before), 'harms': int(correct_before and not correct_after),
                'top1_label_changed': int(before[0]['label'] != after[0]['label']),
                'adjusted_records': int(adjusted > 0), 'adjusted_candidates': adjusted,
                'candidates': len(before), 'history_neighbor_records': int(any(d.get('evidence_available') for d in evidence)),
                'margin_widened': int(delta > 1e-6), 'margin_narrowed': int(delta < -1e-6), 'margin_unchanged': int(abs(delta) <= 1e-6),
                'margin_delta_sum': delta,
                'cold_'+cold_route: 1, 'history_'+history_route: 1,
                'cold_direct_correct': int(cold_route == 'direct' and correct_before),
                'history_direct_correct': int(history_route == 'direct' and correct_after),
            }
            counts.update(record_counts); scenarios[key[0]].update(record_counts)
            result = {'record_id': r['record_id'], 'table_name': r['table_name'], 'recovery_id': recovery,
                      'input_source': item['source'], 'schema_sha256': sh,
                      'correct_before': correct_before, 'correct_after': correct_after,
                      'target_rank_before': rank(before), 'target_rank_after': rank(after),
                      'margin_before': margin(before), 'margin_after': margin(after),
                      'top1_before': before[0]['label'], 'top1_after': after[0]['label'],
                      'neighbors': [{'record_id': x['history_record']['record_id'], 'table_name': x['history_record']['table_name'],
                                     'similarity': x['retrieval_score']} for x in evidence[0].get('retrieved_history', [])],
                      'candidates': [{'rank': i, 'candidate_pool_rank': c['candidate_pool_rank'], 'label': c['label'],
                                      'level': c['level'], 'gcs': c['gcs'], 'module_scores': c['module_scores'],
                                      'hcs_policy': c['hcs_policy']} for i,c in enumerate(after,1)]}
            write_result(out, result)
            if before[0]['label'] != after[0]['label']: changed.append({k:v for k,v in result.items() if k not in {'candidates','neighbors'}})
            if counts['n'] % 1000 == 0: print(f"Replayed {counts['n']}/{len(wanted)} records", flush=True)
    assert seen == wanted
    for path, before_hash in hashes.items(): assert digest(path) == before_hash, f'Input changed: {path}'
    summary = {'counts': dict(counts), 'by_scenario': dict(scenarios),
               'cold_top1': counts['cold_correct']/counts['n'], 'history_top1': counts['history_correct']/counts['n'],
               'mean_margin_change': counts['margin_delta_sum']/counts['n'], 'changed_top1_records': changed,
               'eligible_history_records': len(retained), 'eligible_history_sources': [source_name(r) for r in retained],
               'interpretation_scope': protocol['independence']}
    (args.output_dir/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    protocol['status'] = 'complete'; protocol['records'] = counts['n']
    protocol['output_hashes'] = {p.name:digest(p) for p in [args.output_dir/'paired_results.jsonl', args.output_dir/'summary.json']}
    (args.output_dir/'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in {'by_scenario','changed_top1_records'}},ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
