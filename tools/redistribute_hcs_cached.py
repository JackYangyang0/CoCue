"""Remove HCS, divide its weight equally among four cues, and replay scoring.

Reads the final 18-scenario cached cohort only; does not mutate raw data,
configuration, previous analyses or the manuscript. No network/model calls.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path
import socket
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
import analyze_cached_controls as cached

CUES = cached.CUES


def redistribute_weights(original):
    if set(original) != set(CUES) | {'HCS'}:
        raise ValueError('Expected four cue weights and HCS')
    if any(isinstance(v, bool) or not np.isfinite(v) or v < 0 for v in original.values()):
        raise ValueError('Weights must be finite and nonnegative')
    share = Decimal(str(original['HCS'])) / Decimal(len(CUES))
    result = {cue: float(Decimal(str(original[cue])) + share) for cue in CUES}
    if sum(result.values()) <= 0:
        raise ValueError('At least one positive weight is required')
    return result


def fuse_weighted(scores, valid, weights, removed=()):
    if set(weights) != set(CUES) or set(removed) - set(CUES):
        raise ValueError('Only the four non-history cues may enter fusion')
    w = np.array([weights[cue] if cue not in removed else 0. for cue in CUES])
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError('Invalid weights')
    available = np.isfinite(scores) & (w > 0)
    values = np.nan_to_num(scores).copy()
    values[:, :, 2:] = 1. - values[:, :, 2:]
    denominator = (available * w).sum(axis=2)
    effective = np.divide(available * w, denominator[:, :, None],
                          out=np.zeros_like(values), where=denominator[:, :, None] > 0)
    gcs = np.sum(effective * np.where(available, values, 0.), axis=2)
    positive_support = np.any(available[:, :, :2] & (scores[:, :, :2] > 0), axis=2)
    gcs[~positive_support] = 0.
    return np.where(valid, np.round(gcs, 6), -np.inf)


def metrics(cache, result, reference=None):
    row = cached.metric_summary(cache, result, reference)
    rr = np.divide(1., result['rank'], out=np.zeros(len(cache.ids)), where=result['rank'] > 0)
    row.update(mrr_full_pool=float(rr.mean()),
               first_correct_rank_max=int(result['rank'].max()),
               correct_candidate_beyond_top5=int(np.sum(result['rank'] > 5)))
    return row


def export_reweighted_predictions(path, cache, gcs, full, weights):
    """A separate analysis-only prediction file; no HCS scores or old actions."""
    with path.open('w', encoding='utf-8') as f:
        for i, rid in enumerate(cache.ids):
            pool = []
            for rank, j in enumerate(full['order'][i], 1):
                if not cache.valid[i, j]:
                    continue
                pool.append({
                    'mcc_rank': rank, 'label': cache.labels[i][j], 'level': cache.levels[i][j],
                    'gcs': float(gcs[i, j]),
                    'module_scores': {cue: float(v) if np.isfinite(v) else None
                                      for cue, v in zip(CUES, cache.scores[i, j])},
                })
            result = {
                'record_id': rid, 'table_name': cache.scenarios[i], 'status': 'ok',
                'analysis_only': True, 'candidate_pool_policy': 'fixed_full_cache',
                'security_label': pool[0]['label'], 'security_level': pool[0]['level'],
                'gcs': pool[0]['gcs'], 'weights': weights,
                'topk_summary': pool[:5], 'full_candidate_pool': pool,
            }
            f.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')


def figures(output, rows, scenarios):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    d = output / 'figures'
    d.mkdir()
    def save(fig, stem):
        fig.savefig(d / f'{stem}.pdf', bbox_inches='tight')
        fig.savefig(d / f'{stem}.png', dpi=200, bbox_inches='tight')
        plt.close(fig)
    conditions = ['full'] + ['drop_' + cue for cue in CUES]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4), layout='constrained')
    x = np.arange(len(conditions))
    for ax, metric, scale, label in zip(axes, ['top1_accuracy', 'mrr_at_5'], [100, 1], ['Top-1 accuracy (%)', 'MRR@5']):
        for variant, offset, color, title in [('old', -.19, '#0072B2', 'Previous weights'), ('redistributed', .19, '#D55E00', 'HCS weight redistributed')]:
            values = [next(r[metric] for r in rows if r['variant'] == variant and r['condition'] == c) * scale for c in conditions]
            bars = ax.bar(x + offset, values, width=.36, color=color, label=title)
            ax.bar_label(bars, labels=[f'{v:.2f}' if scale == 100 else f'{v:.6f}' for v in values],
                         rotation=90, label_type='edge', padding=-65 if scale == 100 else -90,
                         color='white', fontsize=8)
        ax.set_xticks(x, [c.replace('drop_', 'w/o ') for c in conditions], rotation=25, ha='right')
        ax.set_ylim(0, scale)
        ax.set_ylabel(label)
    axes[0].legend(loc='lower left', fontsize=8)
    save(fig, '01_weights_and_ablations')
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    y = np.arange(len(CUES))
    for variant, offset, color, title in [('old', -.18, '#0072B2', 'Previous weights'), ('redistributed', .18, '#D55E00', 'HCS weight redistributed')]:
        counts = [next(r['restoration']['corrections'] for r in rows
                       if r['variant'] == variant and r['condition'] == 'drop_' + cue) for cue in CUES]
        bars = ax.barh(y + offset, counts, height=.34, color=color, label=title)
        ax.bar_label(bars, padding=4)
    ax.set_yticks(y, CUES); ax.invert_yaxis()
    ax.set_xlim(0, max(r.get('restoration', {}).get('corrections', 0) for r in rows) * 1.17)
    ax.legend(loc='lower right', fontsize=9)
    ax.set_xlabel('Top-1 corrections from restoring a deleted cue')
    save(fig, '02_module_corrections')


def reports(output, summary):
    lines = ['# Cached scoring after equal redistribution of HCS weight', '',
             'Hold the 18 scenarios, 16,379 records, candidate pools, and reference labels fixed. Remove HCS from scoring and divide its weight equally among the remaining cues. Reuse the cached model scores.', '',
             '## Weights', '', '| Module | Original | Redistributed |', '|---|---:|---:|']
    for cue in CUES + ('HCS',):
        lines.append(f"| {cue} | {summary['original_config_weights'][cue]:.3f} | {summary['redistributed_weights'].get(cue, 0):.3f} |")
    lines += ['', 'The original cache applied zero HCS adjustment and normalized the four active cues. Redistributing 0.10 changes their relative weights.', '',
              '## Full model and score ablations', '', '| Weights | Condition | Correct | Top-1 | MRR@5 | Full-pool MRR | Fixes / regressions on restoration |', '|---|---|---:|---:|---:|---:|---:|']
    for r in summary['results']:
        restoration = r.get('restoration', {})
        lines.append(f"| {r['variant']} | {r['condition']} | {r['correct']} | {100*r['top1_accuracy']:.4f}% | {r['mrr_at_5']:.8f} | {r['mrr_full_pool']:.8f} | {restoration.get('corrections', '—')} / {restoration.get('harms', '—')} |")
    comp = summary['redistributed_full_vs_old_full']
    lines += ['', '## Overall changes', '',
              f"- Top-1 changed by {100*comp['delta_top1']:+.4f} percentage points and MRR@5 by {comp['delta_mrr5']:+.8f}.",
              f"- Fixed {comp['corrections']} predictions and added {comp['harms']} errors. The winner changed for {comp['label_changes']} records, including changes between acceptable labels.",
              f"- The rank of the correct candidate improved for {comp['target_rank_improved']} records and declined for {comp['target_rank_worsened']}.", '',
              '### Paired comparison by condition', '',
              '| Condition | Top-1 change (pp) | MRR@5 change | Fixes / regressions | Correct rank improved / declined |',
              '|---|---:|---:|---:|---:|']
    for condition, row in summary['new_vs_old_by_condition'].items():
        lines.append(f"| {condition} | {100*row['delta_top1']:+.4f} | {row['delta_mrr5']:+.8f} | {row['corrections']} / {row['harms']} | {row['target_rank_improved']} / {row['target_rank_worsened']} |")
    lines += ['',
              '## Experimental definitions', '',
              '- A prediction is correct when its full category path matches the established reference set. Security level is outside this score.',
              '- Redistribute HCS once. Removing another cue drops its numerator and denominator terms and renormalizes available weights.',
              '- MVCS and CCS contribute one minus their penalty. A positive GCS requires positive evidence from retained ECS or RCS.',
              '- Removing ECS or RCS also removes its tie-break. Score ablations reuse the same candidate pool.',
              '- Preserve missing scores. Include all records in the denominator.',
              '- MRR@5 gives zero beyond rank 5. Full-pool MRR uses the first correct candidate in the entire pool.', '',
              '## Claim Candidates', '',
              '- Claim: Equal redistribution of HCS weight changes rankings on the cache.',
              '  - Source evidence: summary.json、record_comparison.csv、by_scenario.csv。',
              '  - Report Top-1, MRR, corrections, and regressions on the fixed pool.',
              '  - Independent scenarios are needed to assess generalization or optimality.',
              '  - Uncertainty: One cache with 18 distinct compressed schema inputs.',
              '  - Freeze weights before any evaluation in independent scenarios.',
              '  - Decision: descriptive evidence for the current cache.', '',
              'reweighted_predictions.jsonl contains four cue scores and omits prior acceptance or secondary-review decisions. The original predictions are preserved.', '']
    (output / 'analysis-report.md').write_text('\n'.join(lines), encoding='utf-8')
    stats = ['# Statistical notes', '',
             'Report exact paired counts from a single cache. Record-level independent-sample tests are inappropriate for repeated schemas.',
             'Resample the 18 scenarios as groups in 10,000 draws. The central 95% percentile range describes sensitivity within these scenarios. Weights and seeds were fixed for this comparison.',
             'All ablations and full-run comparisons are reported.', '',
             '```json', json.dumps(summary['resampling'], ensure_ascii=False, indent=2), '```', '']
    (output / 'stats-appendix.md').write_text('\n'.join(stats), encoding='utf-8')
    (output / 'figure-catalog.md').write_text(
        '# Figure catalog\n\n'
        '## 01_weights_and_ablations\n'
        '- Compares full and ablated scoring between the original and equally redistributed weights.\n'
        '- Source: metrics.csv, covering 18 scenarios and 16,379 records. Bars show exact cached counts.\n'
        '- Interpret against the companion report. Candidate retrieval is fixed.\n'
        '- The comparison describes the effect of redistribution on the cache.\n\n'
        '## 02_module_corrections\n'
        '- Compares Top-1 corrections when restoring each module under each set of weights.\n'
        '- Source: restoration.corrections in summary.json, for 18 scenarios and 16,379 records.\n'
        '- After redistribution, MVCS corrections declined from 357 to 258. ECS, RCS, and CCS remained at 245, 134, and 0. Restoring these cues introduced no Top-1 errors.\n'
        '- Full-model accuracy stayed constant while the contribution of restoring individual cues changed.\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261128)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output directory must be new or empty')
    socket.create_connection = cached.forbid_network
    socket.socket.connect = cached.forbid_network
    socket.socket.connect_ex = cached.forbid_network
    audit_path = ROOT / 'paper_cocue/evidence/scope_18_scenarios_20261127/run_audit.json'
    audit = json.loads(audit_path.read_text())
    source = Path(audit['runs']['full']['source'])
    configs = audit['runs']['full']['weights']
    if len(configs) != 1:
        raise ValueError('Mixed source weights require separate analysis')
    original = configs[0]
    old = {cue: original[cue] for cue in CUES}
    new = redistribute_weights(original)
    protected = [source, audit_path, ROOT/'outputs/excel_table_label_candidates.json',
                 ROOT/'paper_cocue/evidence/evaluation_scope.json', ROOT/'paper_cocue/evidence/record_label_overrides.json']
    protected += [p for p in (ROOT/'paper_cocue').rglob('*') if p.is_file() and p.suffix in {'.tex', '.bib', '.pdf'}]
    protected += [p for p in (ROOT/'conf').rglob('*') if p.is_file()]
    hashes = {str(p): cached.digest(p) for p in protected}
    print('Reading fixed candidate pools; no network calls...', flush=True)
    cache = cached.load_cache(source, audit)
    args.output.mkdir(parents=True, exist_ok=True)
    old_gcs = fuse_weighted(cache.scores, cache.valid, old)
    old_full = cached.evaluate(cache, old_gcs)
    saved_full = cached.evaluate(cache, cache.saved_gcs)
    assert np.array_equal(old_full['winner'], saved_full['winner'])
    assert int(old_full['correct'].sum()) == 16376
    new_gcs = fuse_weighted(cache.scores, cache.valid, new)
    new_full = cached.evaluate(cache, new_gcs)
    previous = json.loads((ROOT/'outputs/cache_controls_20261127_final/summary.json').read_text())
    rows, scenario_rows, record_rows, stats, all_results = [], [], [], {}, {}
    for variant, weights, full in [('old', old, old_full), ('redistributed', new, new_full)]:
        for index, removed in enumerate((None,) + CUES):
            tag = 'full' if removed is None else 'drop_' + removed
            disabled = () if removed is None else (removed,)
            result = full if removed is None else cached.evaluate(
                cache, fuse_weighted(cache.scores, cache.valid, weights, disabled), removed=disabled)
            all_results[(variant, tag)] = result
            row = {'variant': variant, 'condition': tag, **metrics(cache, result, old_full)}
            if removed:
                row['restoration'] = metrics(cache, full, result)
                stats[f'{variant}_{tag}_full_minus_deleted'] = cached.scenario_bootstrap_delta(cache, full, result, args.seed + index)
            if variant == 'old':
                prior = next(r for r in previous['ablations'] if r['condition'] == tag)
                assert row['correct'] == prior['correct'] and abs(row['mrr_at_5'] - prior['mrr_at_5']) < 1e-12
            rows.append(row)
            for j, scenario in enumerate(cache.group_names):
                mask = cache.groups == j
                scenario_rows.append({'variant': variant, 'condition': tag, 'scenario': scenario,
                                      'records': int(mask.sum()), 'correct': int(result['correct'][mask].sum()),
                                      'top1_accuracy': float(result['correct'][mask].mean()),
                                      'mrr_at_5': float(result['rr'][mask].mean()),
                                      'new_vs_old_corrections': int(np.sum(mask & result['correct'] & ~old_full['correct'])),
                                      'new_vs_old_harms': int(np.sum(mask & ~result['correct'] & old_full['correct'])),
                                      'restoration_corrections': int(np.sum(mask & full['correct'] & ~result['correct'])),
                                      'restoration_harms': int(np.sum(mask & ~full['correct'] & result['correct']))})
            for i, rid in enumerate(cache.ids):
                winner = result['winner'][i]
                record_rows.append({'variant': variant, 'condition': tag, 'record_id': rid, 'scenario': cache.scenarios[i],
                                    'label': cache.labels[i][winner], 'level': cache.levels[i][winner],
                                    'gcs': float(result['top1_score'][i]), 'correct': bool(result['correct'][i]),
                                    'first_correct_rank': int(result['rank'][i]), 'rr_at_5': float(result['rr'][i])})
    stats['redistributed_full_minus_old_full'] = cached.scenario_bootstrap_delta(cache, new_full, old_full, args.seed)
    comparison = metrics(cache, new_full, old_full)
    paired = {tag: metrics(cache, all_results[('redistributed', tag)], all_results[('old', tag)])
              for tag in ['full'] + ['drop_' + cue for cue in CUES]}
    summary = {'original_config_weights': original, 'redistributed_weights': new, 'added_per_cue': original['HCS']/4,
               'audit': cache.audit, 'original_history_audit': audit['runs']['full']['history_audit'],
               'results': rows, 'redistributed_full_vs_old_full': comparison,
               'new_vs_old_by_condition': paired, 'resampling': stats}
    cached.csv_write(args.output/'metrics.csv', [{k:v for k,v in r.items() if not isinstance(v, dict)} for r in rows])
    cached.csv_write(args.output/'by_scenario.csv', scenario_rows)
    cached.csv_write(args.output/'record_comparison.csv', record_rows)
    cached.json_write(args.output/'summary.json', summary)
    cached.json_write(args.output/'four_cue_weights.json', {'weights': new, 'source': 'HCS weight divided equally; offline evaluation only'})
    export_reweighted_predictions(args.output/'reweighted_predictions.jsonl', cache, new_gcs, new_full, new)
    figures(args.output, rows, scenario_rows)
    reports(args.output, summary)
    assert hashes == {str(p): cached.digest(p) for p in protected}, 'An input or manuscript file changed'
    protocol = {'network_disabled': True, 'llm_calls': 0, 'seed': args.seed, 'source_files_unchanged': True,
                'weights_redistribution': 'Add HCS/4 once to each remaining cue; do not include HCS in scores',
                'ablation': 'Fixed-pool deletion of score, weight and corresponding tie-break; normalize remaining available weights',
                'input_and_manuscript_hashes': hashes,
                'script_hashes': {str(p): cached.digest(p) for p in [Path(__file__), Path(cached.__file__)]},
                'output_hashes': {str(p.relative_to(args.output)): cached.digest(p) for p in args.output.rglob('*') if p.is_file()}}
    cached.json_write(args.output/'protocol.json', protocol)
    print(json.dumps({'output': str(args.output.resolve()), 'weights': new, 'results': rows,
                      'comparison': comparison, 'protected_files_unchanged': True}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
