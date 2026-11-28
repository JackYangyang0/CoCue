"""Exploratory, fully logged weight sensitivity; never edit paper/config/GT.

Search existing cached scores, not a fresh test set. Requiring all ablations to
lose is a retrospective diagnostic, not independent evidence of usefulness.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import itertools
import json
from pathlib import Path
import socket
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
import analyze_cached_controls as cached
from redistribute_hcs_cached import fuse_weighted, metrics

CUES = cached.CUES
CURRENT = np.array([.195, .325, .305, .175])


def simplex_grid(units=40):
    if units < 4:
        raise ValueError('Need at least four positive grid units')
    for a in range(1, units - 2):
        for b in range(1, units - a - 1):
            for c in range(1, units - a - b):
                yield np.array([a, b, c, units-a-b-c], dtype=float) / units


def compress(cache):
    feature = np.concatenate((np.nan_to_num(cache.scores, nan=-1).reshape(len(cache.ids), -1),
                              cache.valid, cache.gold, cache.tie_order, cache.tie_rule, cache.tie_rag,
                              np.nan_to_num(cache.tie_pool_rank, posinf=-1)), axis=1)
    _, indices, inverse, counts = np.unique(feature, axis=0, return_index=True, return_inverse=True, return_counts=True)
    arrays = ['scores', 'valid', 'gold', 'tie_order', 'groups', 'saved_gcs', 'tie_rule', 'tie_rag', 'tie_pool_rank']
    fields = {name: getattr(cache, name)[indices] for name in arrays}
    for name in ['ids', 'scenarios', 'schemas', 'labels', 'levels']:
        fields[name] = [getattr(cache, name)[i] for i in indices]
    mini = replace(cache, **fields)
    group_counts = np.zeros((len(indices), len(cache.group_names)), dtype=int)
    np.add.at(group_counts, (inverse, cache.groups), 1)
    assert np.array_equal(counts, group_counts.sum(axis=1))
    return mini, counts, group_counts, inverse


def weighted_metrics(result, counts, group_counts):
    n = int(counts.sum())
    correct = int(counts @ result['correct'])
    rr = np.divide(1., result['rank'], out=np.zeros(len(counts)), where=result['rank'] > 0)
    return {'correct': correct, 'top1': correct/n, 'mrr5': float(counts @ result['rr'] / n),
            'mrr': float(counts @ rr / n),
            'macro_top1': float(np.mean((group_counts.T @ result['correct']) / group_counts.sum(axis=0)))}


def trial(cache, counts, group_counts, weights):
    w = dict(zip(CUES, weights.tolist()))
    full = cached.evaluate(cache, fuse_weighted(cache.scores, cache.valid, w))
    row = dict(w)
    row.update({f'full_{key}': value for key, value in weighted_metrics(full, counts, group_counts).items()})
    for cue in CUES:
        result = cached.evaluate(cache, fuse_weighted(cache.scores, cache.valid, w, (cue,)), removed=(cue,))
        row.update({f'drop_{cue}_{key}': value for key, value in weighted_metrics(result, counts, group_counts).items()})
        row[f'net_{cue}'] = row['full_correct'] - row[f'drop_{cue}_correct']
        row[f'corrections_{cue}'] = int(counts @ (full['correct'] & ~result['correct']))
        row[f'harms_{cue}'] = int(counts @ (~full['correct'] & result['correct']))
    row['all_four_net_positive'] = all(row[f'net_{cue}'] > 0 for cue in CUES)
    row['distance_to_current'] = float(np.linalg.norm(weights - CURRENT))
    return row


def selection_key(row):
    # No ablation gap is maximized. Full-model quality comes first.
    return (-row['full_correct'], -round(row['full_mrr5'], 12), row['distance_to_current'],
            tuple(row[cue] for cue in CUES))


def local_neighbors(row, lookup, units):
    w = np.array([row[cue] for cue in CUES])
    output = []
    for take, give in itertools.permutations(range(4), 2):
        proposal = w.copy(); proposal[take] -= 1/units; proposal[give] += 1/units
        found = lookup.get(tuple(np.round(proposal, 9)))
        if found is not None:
            output.append(found)
    return output


def detailed_case(cache, row, name, output):
    weights = {cue: row[cue] for cue in CUES}
    full = cached.evaluate(cache, fuse_weighted(cache.scores, cache.valid, weights))
    summaries, scenario_rows, records = [], [], []
    for cue in (None,) + CUES:
        removed = () if cue is None else (cue,)
        condition = 'full' if cue is None else 'drop_' + cue
        result = full if cue is None else cached.evaluate(cache, fuse_weighted(cache.scores, cache.valid, weights, removed), removed=removed)
        summary = {'case': name, 'condition': condition, **metrics(cache, result, full)}
        if cue:
            summary['restoration'] = metrics(cache, full, result)
        assert summary['correct'] == row['full_correct' if cue is None else f'drop_{cue}_correct']
        assert abs(summary['mrr_at_5'] - row['full_mrr5' if cue is None else f'drop_{cue}_mrr5']) < 1e-12
        summaries.append(summary)
        for j, scenario in enumerate(cache.group_names):
            mask = cache.groups == j
            scenario_rows.append({'case': name, 'condition': condition, 'scenario': scenario,
                                  'records': int(mask.sum()), 'correct': int(result['correct'][mask].sum()),
                                  'top1': float(result['correct'][mask].mean()), 'mrr5': float(result['rr'][mask].mean()),
                                  'restoration_corrections': int(np.sum(mask & full['correct'] & ~result['correct'])),
                                  'restoration_harms': int(np.sum(mask & ~full['correct'] & result['correct']))})
        for i, rid in enumerate(cache.ids):
            winner = result['winner'][i]
            records.append({'case': name, 'condition': condition, 'record_id': rid, 'scenario': cache.scenarios[i],
                            'label': cache.labels[i][winner], 'level': cache.levels[i][winner],
                            'gcs': float(result['top1_score'][i]), 'correct': bool(result['correct'][i]),
                            'first_correct_rank': int(result['rank'][i]), 'rr5': float(result['rr'][i])})
    cached.csv_write(output / f'{name}_records.csv', records)
    cached.csv_write(output / f'{name}_by_scenario.csv', scenario_rows)
    return summaries


def figures(output, grid, cases, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    d = output/'figures'; d.mkdir()
    def save(fig, stem):
        fig.savefig(d/f'{stem}.pdf', bbox_inches='tight')
        fig.savefig(d/f'{stem}.png', dpi=180, bbox_inches='tight'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.3), layout='constrained')
    x = np.array([r['full_top1'] for r in grid])*100
    y = np.array([r['net_CCS'] for r in grid])/summary['records']*100
    feasible = np.array([r['preserves_full'] and r['all_four_net_positive'] for r in grid])
    ax.scatter(x[~feasible], y[~feasible], s=12, color='#77818C', alpha=.25, label='Other grid settings')
    if np.any(feasible):
        ax.scatter(x[feasible], y[feasible], s=24, color='#D55E00', alpha=.6, label='Preserved full; all deletions lower')
    ax.axhline(0, color='black', lw=.8)
    ax.axvline(summary['baseline']['full_top1']*100, color='#0072B2', ls='--', label='Current full accuracy')
    ax.set_xlabel('Full Top-1 accuracy (%)'); ax.set_ylabel('Full minus w/o CCS (percentage points)')
    ax.legend(fontsize=8); save(fig, '01_complete_grid')
    fig, ax = plt.subplots(figsize=(9, 4), layout='constrained')
    labels = ['full'] + ['drop_'+c for c in CUES]
    for name, color, marker in [('current', '#0072B2', 'o'), ('performance_selected', '#77818C', 's'), ('feasible_example', '#D55E00', '^')]:
        if name not in cases:
            continue
        ax.plot(range(5), [next(r['top1_accuracy'] for r in cases[name] if r['condition']==c)*100 for c in labels],
                color=color, marker=marker, label=name.replace('_', ' '))
    ax.set_xticks(range(5), [x.replace('drop_', 'w/o ') for x in labels]); ax.set_ylim(0, 101)
    ax.set_ylabel('Top-1 accuracy (%)'); ax.legend(fontsize=8); save(fig, '02_selected_cases')


def report(output, summary, cases):
    lines = ['# Exploratory sensitivity to four-cue weights', '',
             '**The weight search and accuracy estimates use the same cached reference labels. This is retrospective analysis of the cache.**', '',
             f"Grid step {1/summary['units']:.3f}. All four positive weights sum to 1 across {summary['grid_count']} settings. HCS is excluded. Hold candidates, references, and scores fixed. On ablation, remove the score and its tie-break before normalizing.", '',
             f"The current full run gets {summary['baseline']['full_correct']}/{summary['records']} correct. The grid includes {summary['preserved_count']} settings that preserve full accuracy and {summary['feasible_count']} that also outperform all four ablations.", '',
             'Select weights by full correct count, then full MRR@5, then proximity to the current weights. Report the post hoc setting that satisfies all four net-gain constraints separately.', '',
             '## Representative settings', '', '| Setting | ECS | RCS | MVCS | CCS |', '|---|---:|---:|---:|---:|']
    for name, row in summary['selected'].items():
        lines.append('| '+name+' | '+' | '.join(f'{row[c]:.4f}' for c in CUES)+' |')
    for name, rows in cases.items():
        lines += ['', f'## {name}', '', '| Condition | Correct | Top-1 | MRR@5 | Full-pool MRR | Fixes / regressions after restoration |', '|---|---:|---:|---:|---:|---:|']
        for r in rows:
            rr = r.get('restoration', {})
            lines.append(f"| {r['condition']} | {r['correct']} | {100*r['top1_accuracy']:.4f}% | {r['mrr_at_5']:.8f} | {r['mrr_full_pool']:.8f} | {rr.get('corrections','—')} / {rr.get('harms','—')} |")
    lines += ['', '## Neighborhood stability', '', json.dumps(summary['neighborhood'], ensure_ascii=False, indent=2), '',
              'Move 0.025 weight from one module to another. Report the proportion of eligible grid neighbors satisfying the constraint.', '',
              '## Claim Candidates', '',
              '- Claim: The cache may contain settings with preserved full accuracy and losses from each of the four ablations.',
              '  - Source evidence: all_combinations.csv, summary.json, and record- and scenario-level CSV files for each representative setting.',
              '  - Report the grid search, effect sizes, and local sensitivity.',
              '  - Independent experiments are required for significance or confirmation of effectiveness.',
              '  - Uncertainty: Weight selection and scoring use the same references and 18 distinct input structures.',
              '  - Select by full quality on a development split and evaluate once on separate scenarios.',
              '  - Decision: exploratory only.', '']
    (output/'analysis-report.md').write_text('\n'.join(lines), encoding='utf-8')
    (output/'stats-appendix.md').write_text(
        '# Statistical notes\n\nThe output retains all grid points. Accuracy and MRR describe the fixed cache.'
        ' The analysis makes no new LLM calls.\n\n'
        'The selected weights use observed references, so the analysis omits ordinary significance tests and post hoc confidence intervals.'
        ' Independent evaluation is required to assess selection bias.\n\n'
        'Computational grouping combines identical scores, availability, target masks, and tie-breaks while retaining counts.'
        ' Representative settings are verified on all 16,379 records.\n', encoding='utf-8')
    (output/'figure-catalog.md').write_text(
        '# Figures\n\n## 01_complete_grid\n'
        'Shows full accuracy and the CCS ablation gap across the complete grid. '
        'Each point is a weight setting. The axes are full accuracy and the full minus w/o CCS difference in percentage points. '
        'Highlighted settings preserve full accuracy and show losses under all four ablations. They illustrate sensitivity.\n\n'
        '## 02_selected_cases\n'
        'Compares the current settings, settings chosen by full performance, and an example selected under four net-gain constraints. '
        'All points describe the same 16,379 cached records. '
        'Use the comparison to see how post hoc constraints change observed contributions.\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--units', type=int, default=40)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Choose a new/empty output directory')
    if args.units < 4:
        parser.error('units must be at least four')
    socket.create_connection = cached.forbid_network
    socket.socket.connect = cached.forbid_network
    socket.socket.connect_ex = cached.forbid_network
    audit_path = ROOT/'paper_cocue/evidence/scope_18_scenarios_20261127/run_audit.json'
    audit = json.loads(audit_path.read_text()); source = Path(audit['runs']['full']['source'])
    protected = [source, audit_path, ROOT/'outputs/excel_table_label_candidates.json',
                 ROOT/'paper_cocue/evidence/evaluation_scope.json', ROOT/'paper_cocue/evidence/record_label_overrides.json']
    protected += [p for p in (ROOT/'paper_cocue').rglob('*') if p.is_file() and p.suffix in {'.tex','.bib','.pdf'}]
    protected += [p for p in (ROOT/'conf').rglob('*') if p.is_file()]
    hashes = {str(p): cached.digest(p) for p in protected}
    args.output.mkdir(parents=True, exist_ok=True)
    cached.json_write(args.output/'search_plan.json', {
        'grid_units': args.units, 'positive_weights_only': True, 'sum_weights': 1,
        'full_accuracy_floor': 16376/16379, 'primary_selection': 'maximize full correct, then MRR@5, then proximity to current',
        'retrospective_constraint': 'full >= current AND each deleted score has lower Top-1 than full',
        'selection_is_exploratory': True, 'do_not_update_paper_or_defaults': True,
        'local_stability': 'all valid single-unit transfers between two weights'})
    print('Loading and compressing exact scoring patterns...', flush=True)
    cache = cached.load_cache(source, audit)
    mini, counts, groups, inverse = compress(cache)
    baseline = trial(mini, counts, groups, CURRENT)
    assert baseline['full_correct'] == 16376
    grid = []
    for index, weights in enumerate(simplex_grid(args.units), 1):
        row = trial(mini, counts, groups, weights)
        row['preserves_full'] = row['full_correct'] >= baseline['full_correct']
        row['index'] = index; grid.append(row)
        if index % 500 == 0:
            print(f'Grid settings evaluated: {index}', flush=True)
    cached.csv_write(args.output/'all_combinations.csv', grid)
    feasible = [r for r in grid if r['preserves_full'] and r['all_four_net_positive']]
    selected = {'current': baseline, 'performance_selected': min(grid + [baseline], key=selection_key)}
    if feasible:
        selected['feasible_example'] = min(feasible, key=selection_key)
    lookup = {tuple(np.round([r[c] for c in CUES], 9)): r for r in grid}
    neighborhood = {}
    for name, row in selected.items():
        neighbors = local_neighbors(row, lookup, args.units)
        neighborhood[name] = {
            'neighbors': len(neighbors), 'preserve_full': sum(r['preserves_full'] for r in neighbors),
            'preserve_full_and_all_positive': sum(r['preserves_full'] and r['all_four_net_positive'] for r in neighbors),
            'full_correct_range': [min(r['full_correct'] for r in neighbors), max(r['full_correct'] for r in neighbors)] if neighbors else None,
        }
        cached.csv_write(args.output/f'{name}_neighbors.csv', neighbors)
    cases = {name: detailed_case(cache, row, name, args.output) for name, row in selected.items()}
    summary = {'records': len(cache.ids), 'scenarios': len(cache.group_names), 'compressed_patterns': len(counts),
               'units': args.units, 'grid_count': len(grid), 'baseline': baseline,
               'preserved_count': sum(r['preserves_full'] for r in grid), 'feasible_count': len(feasible),
               'maximum_full_correct': max(r['full_correct'] for r in grid),
               'selected': selected, 'detailed_cases': cases, 'neighborhood': neighborhood,
               'selection_uses_evaluation_gt': True}
    cached.json_write(args.output/'summary.json', summary)
    cached.csv_write(args.output/'feasible_settings.csv', sorted(feasible, key=selection_key))
    figures(args.output, grid, cases, summary); report(args.output, summary, cases)
    assert hashes == {str(p): cached.digest(p) for p in protected}, 'Protected file changed'
    cached.json_write(args.output/'protocol.json', {
        'network_disabled': True, 'llm_calls': 0, 'protected_files_unchanged': True,
        'input_hashes': hashes, 'script_sha256': cached.digest(__file__),
        'dependency_hashes': {str(ROOT/'tools'/f): cached.digest(ROOT/'tools'/f) for f in ['analyze_cached_controls.py','redistribute_hcs_cached.py']},
        'output_hashes': {str(p.relative_to(args.output)):cached.digest(p) for p in args.output.rglob('*') if p.is_file()}})
    print(json.dumps({key: summary[key] for key in ['grid_count','preserved_count','feasible_count','maximum_full_correct','selected','neighborhood']}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
