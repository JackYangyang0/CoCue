"""Offline metrics for mechanism controls; missing predictions stay in denominators."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from mechanism_validation_core import (
    INDEPENDENT, RELATIONS, load_bundle, rank_candidates, write_csv, write_json,
)


def evaluate_ranking(record: dict, order: list[int]) -> dict:
    targets = set(record['targets'])
    rank = next((rank for rank, index in enumerate(order, 1)
                 if record['candidates'][index]['label'] in targets), None)
    return {'top1': int(rank == 1), 'rr5': 1 / rank if rank is not None and rank <= 5 else 0.0,
            'rr_pool': 1 / rank if rank is not None else 0.0,
            'first_correct_rank': rank,
            'prediction': record['candidates'][order[0]]['label'] if order else None}


def aggregate_metrics(rows: list[dict], reference: dict) -> dict:
    if not rows:
        return {'records': 0}
    scenarios, groups = defaultdict(list), defaultdict(list)
    for row in rows:
        scenarios[row['table_name']].append(row)
        groups[row['group_id']].append(row)
    mean = lambda values: sum(values) / len(values)
    return {'records': len(rows), 'valid_predictions': sum(r['valid'] for r in rows),
            'coverage': mean([r['valid'] for r in rows]),
            'top1_accuracy': mean([r['top1'] for r in rows]),
            'mrr_at_5': mean([r['rr5'] for r in rows]),
            'mrr_full_pool': mean([r['rr_pool'] for r in rows]),
            'macro_scenario_top1': mean([mean([r['top1'] for r in bucket]) for bucket in scenarios.values()]),
            'unique_input_groups': len(groups),
            'group_balanced_top1': mean([mean([r['top1'] for r in bucket]) for bucket in groups.values()]),
            'group_balanced_mrr5': mean([mean([r['rr5'] for r in bucket]) for bucket in groups.values()]),
            'corrections_vs_cached_full': sum(r['top1'] == 1 and reference[(r['table_name'], r['record_id'])]['top1'] == 0 for r in rows),
            'harms_vs_cached_full': sum(r['top1'] == 0 and reference[(r['table_name'], r['record_id'])]['top1'] == 1 for r in rows)}


def load_predictions(work: Path, stage: str, manifest: dict, history: list[dict]) -> tuple[dict, dict]:
    from run_mechanism_validation import successful_responses
    path = work / f'{stage}_plan.json'
    if not path.exists():
        return {}, {'status': 'not_started', 'successful_requests': 0}
    plan = json.loads(path.read_text(encoding='utf-8'))
    if plan['bundle_files'] != manifest['files']:
        raise ValueError(f'{stage} plan belongs to a different dataset')
    success = successful_responses(history)
    output = {}
    keys = {job['request_key'] for job in plan['jobs']}
    for job in plan['jobs']:
        response = success.get(job['request_key'])
        if response:
            output[(job['variant'], job['group_id'], job['case_id'])] = response['values']
    attempts = [row for row in history if row['request_key'] in keys]
    usage_rows = [r['usage'] for r in attempts if isinstance(r.get('usage'), dict)]
    used = {key: sum(u.get(key, 0) or 0 for u in usage_rows)
            for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
    metadata = {'status': 'complete' if all(key in success for key in keys) else 'incomplete',
                'expected_unique_requests': len(keys), 'successful_requests': sum(key in success for key in keys),
                'recorded_attempts_including_retries': len(attempts),
                'cumulative_request_seconds': sum(r.get('elapsed_seconds', 0) for r in attempts),
                'usage_reported_attempts': len(usage_rows), 'reported_tokens': used if usage_rows else None,
                'configuration': plan['configuration']}
    metadata['by_variant'] = {}
    for variant in sorted({job['variant'] for job in plan['jobs']}):
        selected_keys = {job['request_key'] for job in plan['jobs'] if job['variant'] == variant}
        selected = [row for row in attempts if row['request_key'] in selected_keys]
        reported = [row['usage'] for row in selected if isinstance(row.get('usage'), dict)]
        metadata['by_variant'][variant] = {
            'expected_requests': len(selected_keys),
            'successful_requests': sum(key in success for key in selected_keys),
            'attempts': len(selected),
            'cumulative_request_seconds': sum(row.get('elapsed_seconds', 0) for row in selected),
            'usage_reported_attempts': len(reported),
            'reported_tokens': {key: sum(u.get(key, 0) or 0 for u in reported)
                                for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')} if reported else None}
    return output, metadata


def automatic_probe_items(groups: list[dict], cases: list[dict]) -> list[dict]:
    """Use every scored candidate. No expert file or reference label is consulted."""
    lookup = {g['group_id']: g for g in groups}
    rows = []
    for case in cases:
        group = lookup[case['group_id']]
        # Only key-order changes can be certified here; deletion has no assumed direction.
        preserving = json.loads(group['schema_evidence']) == json.loads(case['edited_evidence'])
        for candidate in group['candidates']:
            rows.append({'case_id': case['case_id'], 'group_id': case['group_id'],
                         'family': case['family'], 'probe': case['name'],
                         'candidate_index': candidate['candidate_index'], 'label': candidate['label'],
                         'semantics_preserving': preserving})
    return rows


def delta_relation(before: float | None, after: float | None, threshold: float) -> str:
    if before is None or after is None:
        return 'undetermined'
    delta = after - before
    if delta > threshold + 1e-12:
        return 'increase'
    if delta < -threshold - 1e-12:
        return 'decrease'
    return 'stable'


def probe_summary(rows: list[dict]) -> dict:
    comparable = [r for r in rows if r['joint_relation'] is not None and r['separate_relation'] is not None]
    determined = [r for r in comparable if r['joint_relation'] != 'undetermined' and r['separate_relation'] != 'undetermined']
    numeric = [r for r in rows if r['original_support'] is not None and r['edited_support'] is not None]
    preserving = [r for r in rows if r['semantics_preserving']]
    ratio = lambda count, total: count / total if total else None
    result = {'candidate_probe_items': len(rows),
              'paired_model_predictions': len(comparable),
              'paired_model_coverage': ratio(len(comparable), len(rows)),
              'paired_determinate_predictions': len(determined),
              'paired_determinate_coverage': ratio(len(determined), len(rows)),
              'joint_vs_separate_agreement': ratio(sum(r['joint_relation'] == r['separate_relation'] for r in determined), len(determined)),
              'numeric_support_pairs': len(numeric),
              'mean_support_change': ratio(sum(r['edited_support'] - r['original_support'] for r in numeric), len(numeric)),
              'mean_absolute_support_change': ratio(sum(abs(r['edited_support'] - r['original_support']) for r in numeric), len(numeric)),
              'semantics_preserving_items': len(preserving)}
    for mode in ('joint', 'separate'):
        field = f'{mode}_relation'
        predicted = [r for r in rows if r[field] is not None]
        determined_mode = [r for r in predicted if r[field] != 'undetermined']
        invariant_predictions = [r for r in preserving if r[field] is not None]
        invariant_determined = [r for r in invariant_predictions if r[field] != 'undetermined']
        metric = {'response_coverage': ratio(len(predicted), len(rows)),
                  'determinate_coverage': ratio(len(determined_mode), len(rows)),
                  'relation_counts': {relation: sum(r[field] == relation for r in predicted) for relation in RELATIONS},
                  'invariance_response_coverage': ratio(len(invariant_predictions), len(preserving)),
                  # Missing/undetermined items cannot count as a stable prediction.
                  'invariance_stable_rate': ratio(sum(r[field] == 'stable' for r in preserving), len(preserving)) if invariant_predictions else None,
                  'invariance_change_rate_among_determinate': ratio(sum(r[field] in ('decrease', 'increase') for r in invariant_determined), len(invariant_determined))}
        result[mode] = metric
    return result


def analyze(work: Path) -> dict:
    from run_mechanism_validation import exclusive_lock, read_journal
    with exclusive_lock(work):
        manifest, groups, records, cases = load_bundle(work)
        history = read_journal(work / 'responses.jsonl')
        rerank, rerank_cost = load_predictions(work, 'rerank', manifest, history)
        probes, probe_cost = load_predictions(work, 'probes', manifest, history)
        reference, by_condition = {}, defaultdict(list)
        for record in records:
            evaluation = evaluate_ranking(record, rank_candidates(record['candidates']))
            reference[(record['table_name'], record['record_id'])] = evaluation
            base = {k: record[k] for k in ('table_name', 'record_id', 'group_id')}
            by_condition['cached_full'].append(dict(base, condition='cached_full', valid=True, **evaluation))
            penalties = [c['scores']['MVCS'] for c in record['candidates']]
            mvcs_order = rank_candidates(record['candidates'], penalties)
            by_condition['cached_mvcs_only'].append(dict(base, condition='cached_mvcs_only', valid=bool(mvcs_order),
                                                       **evaluate_ranking(record, mvcs_order)))
            for variant in ('generic', 'roles'):
                values = rerank.get((variant, record['group_id'], None))
                for fusion in (False, True):
                    condition = ('fusion_replace_mvcs_' if fusion else 'rerank_') + variant
                    order = rank_candidates(record['candidates'], values, fusion) if values is not None else []
                    by_condition[condition].append(dict(base, condition=condition, valid=bool(order),
                                                       **evaluate_ranking(record, order)))
        summaries, per_scenario = {}, []
        for condition, rows in by_condition.items():
            metrics = aggregate_metrics(rows, reference)
            metrics['status'] = 'complete' if metrics['valid_predictions'] == len(rows) else (
                'not_started' if rerank_cost['status'] == 'not_started' else 'incomplete_or_abstained')
            if condition.startswith('cached_'):
                metrics['status'] = 'cached_reference'
            # Do not display missing, unrun experiments as measured zero accuracy.
            if metrics['status'] == 'not_started':
                metrics = {'status': 'not_started', 'records': len(rows), 'top1_accuracy': None, 'mrr_at_5': None}
            summaries[condition] = metrics
            if metrics['status'] != 'not_started':
                for table in sorted({r['table_name'] for r in rows}):
                    per_scenario.append(dict(condition=condition, table_name=table,
                        **aggregate_metrics([r for r in rows if r['table_name'] == table], reference)))
                summaries[condition]['independent_scenarios'] = aggregate_metrics(
                    [r for r in rows if r['table_name'] in INDEPENDENT], reference)
        comparisons = {}
        for left, right in [('rerank_generic', 'rerank_roles'), ('fusion_replace_mvcs_generic', 'fusion_replace_mvcs_roles'),
                            ('fusion_replace_mvcs_roles', 'cached_full')]:
            if summaries[left]['status'] == 'not_started' or summaries[right]['status'] == 'not_started':
                comparisons[f'{left}_to_{right}'] = {'status': 'not_started'}
                continue
            pairs = list(zip(by_condition[left], by_condition[right]))
            comparisons[f'{left}_to_{right}'] = {
                'records': len(pairs), 'both_valid': sum(a['valid'] and b['valid'] for a, b in pairs),
                'corrections': sum(a['top1'] == 0 and b['top1'] == 1 for a, b in pairs),
                'harms': sum(a['top1'] == 1 and b['top1'] == 0 for a, b in pairs),
                'mrr5_improved': sum(b['rr5'] > a['rr5'] for a, b in pairs),
                'mrr5_worsened': sum(b['rr5'] < a['rr5'] for a, b in pairs)}
            paired = [(a, b) for a, b in pairs if a['valid'] and b['valid']]
            comparisons[f'{left}_to_{right}']['common_valid_only'] = {
                'records': len(paired),
                'corrections': sum(a['top1'] == 0 and b['top1'] == 1 for a, b in paired),
                'harms': sum(a['top1'] == 1 and b['top1'] == 0 for a, b in paired)}
        items = automatic_probe_items(groups, cases)
        lookup = {c['case_id']: c for c in cases}
        probe_rows = []
        sensitivity = {}
        for threshold in (.05, .10, .20):
            current = []
            for row in items:
                case = lookup[row['case_id']]
                gid, index = case['group_id'], row['candidate_index'] - 1
                joint = probes.get(('joint_relation', gid, case['case_id']))
                before = probes.get(('original_support', gid, None))
                after = probes.get(('edited_support', gid, case['case_id']))
                current.append(dict(row, family=case['family'], threshold=threshold,
                    joint_relation=joint[index] if joint else None,
                    original_support=before[index] if before else None,
                    edited_support=after[index] if after else None,
                    separate_relation=delta_relation(before[index], after[index], threshold) if before and after else None))
            sensitivity[str(threshold)] = probe_summary(current)
            if threshold == .1:
                probe_rows = current
        probe_result = {'status': probe_cost['status'], 'default_delta_threshold': .1,
            'mode': 'automatic_diagnostics',
            'overall': probe_summary(probe_rows), 'delta_sensitivity': sensitivity,
            'by_family': {family: probe_summary([r for r in probe_rows if r['family'] == family])
                          for family in sorted({r['family'] for r in probe_rows})},
            'by_probe': {name: probe_summary([r for r in probe_rows if r['probe'] == name])
                         for name in sorted({r['probe'] for r in probe_rows})}}
        result = {'records': len(records), 'scenarios': manifest['scenarios'],
                  'unique_request_groups': len(groups), 'weights': manifest['settings']['weights'],
                  'ranking': summaries, 'paired_comparisons': comparisons, 'probe_diagnostics': probe_result,
                  'cost': {'rerank': rerank_cost, 'probes': probe_cost},
                  'interpretation': [
                      'New generic/role rerankers have the same candidates, model configuration, calls and response cap.',
                      'Role evidence is the explicit intervention. Historical CoCue cost is not matched or reconstructed.',
                      'Fusion replacements are conditional fixed-pool controls, not full pipeline reruns.',
                      'MRR@5 is truncated at five; MRR full pool is also reported.',
                      'Failed/abstained predictions remain in the record denominator; not-started conditions have null metrics.',
                      'Group-balanced metrics account for repeated identical prompt inputs; they are not confidence intervals.',
                      'Probe diagnostics use no manual labels. Model agreement is measured among determinate pairs and is not a correctness estimate.',
                      'Invariance metrics apply only when parsed original and edited evidence are identical. Deletion has no assumed expected direction.',
                      'Per-probe diagnostics are new measurements, not recovered components of cached aggregate CCS.'
                  ]}
        write_json(work / 'summary.json', result)
        write_csv(work / 'ranking_by_scenario.csv', per_scenario)
        write_csv(work / 'ranking_per_record.csv', [r for condition, rows in by_condition.items()
                                                   if summaries[condition]['status'] != 'not_started' for r in rows])
        write_csv(work / 'probe_per_item.csv', probe_rows)
        lines = ['# Mechanism controls', '', f"Records: {len(records)}. Scenarios: {manifest['scenarios']}. Unique request inputs: {len(groups)}.", '',
                 '| Condition | Status | Top-1 | MRR@5 |', '|---|---|---:|---:|']
        for name, item in summaries.items():
            acc = f"{100 * item['top1_accuracy']:.4f}%" if item.get('top1_accuracy') is not None else 'Pending'
            mrr = f"{item['mrr_at_5']:.6f}" if item.get('mrr_at_5') is not None else 'Pending'
            lines.append(f"| {name} | {item['status']} | {acc} | {mrr} |")
        lines += ['', f"Automated probe diagnostics cover {probe_result['overall']['candidate_probe_items']} candidate-variant pairs.", '',
                  'generic and roles are new experiments with the same budget. cached_full is a reference from an earlier run with a potentially different request cost.',
                  'CCS reports agreement, coverage of assessable cases, and stability under serialization changes. These are model-based diagnostics.']
        (work / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        return {'ranking': {key: {k: v for k, v in value.items() if k in ('status', 'top1_accuracy', 'mrr_at_5', 'records')}
                            for key, value in summaries.items()},
                'automatic_probe_items': probe_result['overall']['candidate_probe_items'],
                'summary_path': str(work / 'summary.md')}
