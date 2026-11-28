"""Plot paired CCS score separation, using the audited fixed-pool results."""
import json
import matplotlib.pyplot as plt
from cocue_reference import evidence_directory
from plot_cocue_experiments import Output, style, BLUE, GREEN, ORANGE, GRAY


def draw(out, benefit):
    data = benefit['paired_margin_change']
    assert data['n'] == benefit['counts']['n']
    assert sum(data[k] for k in ('improved', 'worsened', 'unchanged')) == data['n']
    name = 'ccs_margin_gain'
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), layout='constrained')
    labels = ['CCS neutralized', 'Full CoCue']
    means = [data['mean_before'], data['mean_after']]
    bars = axes[0].bar(labels, means, color=[GRAY, BLUE], width=.55)
    axes[0].bar_label(bars, labels=[f'{v:.4f}' for v in means], padding=4, fontsize=9)
    axes[0].set_ylim(0, max(means)*1.35)
    axes[0].set_yticks([0, .1, .2, .3])
    axes[0].set_ylabel('Mean correct–incorrect score margin')
    axes[0].set_xlabel(f"Mean paired change: {data['mean_delta']:+.4f}")
    for label, value in zip(labels, means):
        out.values(name, label, 'Mean margin', value, 'GCS')
    keys = ['improved', 'worsened', 'unchanged']
    values = [100*data[k+'_ratio'] for k in keys]
    bars = axes[1].barh(['Widened', 'Narrowed', 'Unchanged'], values,
                        color=[GREEN, ORANGE, GRAY], height=.55,
                        hatch=['', '//', '..'])
    axes[1].bar_label(bars, labels=[f'{v:.2f}%' for v in values], padding=4, fontsize=9)
    axes[1].set_xlim(0, 100)
    axes[1].set_xticks([0, 25, 50, 75, 100])
    axes[1].invert_yaxis()
    axes[1].set_xlabel('Records by paired margin change (%)')
    for key, value in zip(keys, values):
        out.values(name, key, 'Paired margin change', value, '%')
        out.values(name, key, 'Records', data[key], 'records')
    out.save(fig, name,
             f"Paired CCS score-margin changes over {data['n']:,} records in the final 18-scenario cohort. "
             "Candidate pools and other cached cue scores are fixed; neutralized CCS retains its weight with utility one. "
             "The highest correct and incorrect scores are reselected in each condition. "
             "Left: mean margins. Right: paired changes, with absolute changes at most 1e-6 treated as unchanged. "
             "Top-1 correctness is unchanged.")


if __name__ == '__main__':
    from pathlib import Path
    style()
    out = Output(Path(__file__).resolve().parents[1]/'paper_cocue/figs/final_18')
    draw(out, json.loads((evidence_directory()/'ccs_rank_benefit.json').read_text()))
