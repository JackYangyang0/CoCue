"""Generate paper tables and vector figures from equal-share cached controls."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'outputs/paper_revision_equal_share_20261128'
DEST=ROOT/'paper_cocue/figs/review_revision_20261128'
DEST.mkdir(parents=True,exist_ok=True)
S=json.loads((DATA/'summary.json').read_text())
N=S['audit']['records']
BLUE='#0072B2'; ORANGE='#D55E00'; GRAY='#8B949E'; GREEN='#009E73'
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,'axes.labelsize':10,'legend.fontsize':9,'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})

def save(fig,name):
    for ext in ('pdf','png'):
        fig.savefig(DEST/f'{name}.{ext}',dpi=180,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)

def table(name,caption,label,headers,rows,spec):
    tex=[r'\begin{table}[tbp]',r'\centering\small',r'\setlength{\tabcolsep}{4pt}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\begin{tabular}{'+spec+'}',r'\toprule',' & '.join(headers)+r' \\',r'\midrule']
    if name=='ablation_table':
        tex[-1]=r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}'
        tex += [' & '.join(map(str,rows[0]))+r' \\',r'\midrule']
        rows=rows[1:]
    tex += [' & '.join(map(str,row))+r' \\' for row in rows]
    tex += [r'\bottomrule',r'\end{tabular}',r'\end{table}','']
    (DEST/f'{name}.tex').write_text('\n'.join(tex))

names={'ba_asset_account':'Asset accounts','ba_person_info':'Personal information','ba_product_info':'Product information I','ba_security_account':'Securities accounts','ba_single_account_relate':'Single-account relationships','bd_agency_client':'Agency clients','bd_agency_option_trade':'Agency option trades','bd_agency_product_sum_client':'Client product-trade summaries','bd_agency_stock_position':'Agency stock positions','bd_agency_stock_sum_cust_risk':'Stock-trade summaries by client risk','bd_agency_stock_trade':'Agency stock trades','bd_bond_position':'Bond positions','bd_position_profit':'Position profit','bd_product_info':'Product information II','bd_repurchase_contract':'Repurchase contracts','bd_risk_letter':'Risk notices','bd_smt_contract':'SMT contracts','securities_code_mapping':'Securities-code mapping'}
scenario=list(csv.DictReader((DATA/'by_scenario.csv').open(encoding='utf-8-sig')))
scenario=[r for r in scenario if r['condition']=='full']
total_correct=sum(int(r['correct']) for r in scenario)
table('scenarios_table','Scenario composition and full-model Top-1 results.','tab:scenario-composition',['Business scenario','Records','Correct','Accuracy (\\%)'],[[names[r['scenario']],f"{int(r['records']):,}",f"{int(r['correct']):,}",f"{100*float(r['top1_accuracy']):.2f}"] for r in scenario]+[['Total',f'{N:,}',f'{total_correct:,}',f'{100*total_correct/N:.2f}']],'lrrr')

fixed=[r for r in S['ablations'] if r['protocol']=='fixed_pool']
branch=[r for r in S['ablations'] if r['protocol']=='branch_disabled']
rows=[]
for r in fixed:
    other=r if r['condition']=='full' else next(b for b in branch if b['condition']==r['condition'])
    name='Full' if r['condition']=='full' else r['condition'].replace('drop_','w/o ')
    rows.append([name,f"{100*other['top1_accuracy']:.2f}",f"{other['mrr_at_5']:.6f}",f"{100*r['top1_accuracy']:.2f}",f"{r['mrr_at_5']:.6f}"])
table('ablation_table','True cue deletion with equal redistribution. Separate runs disable the associated discovery or scoring operation; fixed-pool replays retain the full pools and other scores.','tab:cue-removal',['Configuration',r'\multicolumn{2}{c}{Separate runs}',r'\multicolumn{2}{c}{Fixed pools}'],[[ '',r'Top-1 (\%)','MRR@5',r'Top-1 (\%)','MRR@5']]+rows,r'lrr@{\hspace{12pt}}rr')
table('weights_table','Weights after deleting one cue and distributing its weight equally among the other three. Values are rounded for display.','tab:ablation-weights',['Configuration','ECS','RCS','MVCS','CCS'],[[('Full' if r['condition']=='full' else r['condition'].replace('drop_','w/o '))]+[f'{v:.6f}' for v in r['weights']] for r in fixed],'lrrrr')
table('cue_effect_table','Effects of restoring each cue on the full candidate pools.','tab:cue-effects',['Cue','Corrections','Harms','Ranks improved','Ranks worsened'],[[r['condition'][5:],r['restoration_corrections'],r['restoration_harms'],r['restoration_rank_improved'],r['restoration_rank_worsened']] for r in fixed[1:]],'lrrrr')

fig,ax=plt.subplots(figsize=(5,2.7),layout='constrained')
x=np.arange(4)
for shift,rows,color,label in [(-.19,branch,GRAY,'Separate runs'),(.19,fixed[1:],BLUE,'Fixed pools')]:
    bars=ax.bar(x+shift,[r['restoration_corrections'] for r in rows],width=.35,color=color,label=label)
    ax.bar_label(bars,padding=3,fontsize=9)
ax.set_xticks(x,['ECS','RCS','MVCS','CCS']);ax.set_ylabel('Top-1 corrections on restoration');ax.set_ylim(0,450);ax.legend(loc='upper right');save(fig,'cue_effects')

table('comparator_table','Alternative orders on the same full candidate pools. All use saved scores and shared tie-breaking rules.','tab:ranking-controls',['Ordering','Correct','Top-1 (\\%)','MRR@5'],[[r['condition'],f"{r['correct']:,}",f"{100*r['top1_accuracy']:.2f}",f"{r['mrr_at_5']:.6f}"] for r in S['comparators']],'lrrr')
fig,ax=plt.subplots(figsize=(5,2.6),layout='constrained')
bars=ax.barh([r['condition'] for r in S['comparators']],[100*r['top1_accuracy'] for r in S['comparators']],color=[GRAY,GRAY,GRAY,BLUE])
ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Top-1 accuracy (%)')
for b,r in zip(bars,S['comparators']):ax.text(b.get_width()-2,b.get_y()+b.get_height()/2,f"{100*r['top1_accuracy']:.2f}",va='center',ha='right',color='white',fontsize=10)
save(fig,'ranking')

con=S['contributions']
table('margin_table','Signed cue contributions for the strongest admissible and inadmissible candidates in the full ranking.','tab:cue-margins',['Cue','Positive (\\%)','Negative (\\%)','Neutral (\\%)','Mean'],[[r['cue']]+[f"{100*r[k]/N:.2f}" for k in ('positive','negative','zero')]+[f"{r['mean']:+.6f}"] for r in con],'lrrrr')
fig,axes=plt.subplots(1,2,figsize=(5.8,2.9),layout='constrained',gridspec_kw={'width_ratios':[1.35,1]})
left=np.zeros(4)
for key,label,color in [('positive','Positive',BLUE),('negative','Negative',ORANGE),('zero','Neutral','#D9DEE3')]:
    v=np.array([100*r[key]/N for r in con]);axes[0].barh([r['cue'] for r in con],v,left=left,color=color,label=label);left+=v
axes[0].invert_yaxis();axes[0].set_xlim(0,100);axes[0].set_xlabel('Records (%)');axes[0].legend(loc='upper center',bbox_to_anchor=(.5,1.20),ncols=3,fontsize=8,handlelength=1,columnspacing=.7)
bars=axes[1].barh([r['cue'] for r in con],[r['mean'] for r in con],color=BLUE)
axes[1].invert_yaxis();axes[1].set_xlim(0,.16);axes[1].set_xlabel('Mean signed contribution')
axes[1].bar_label(bars,labels=[f"{r['mean']:.3f}" for r in con],padding=3,fontsize=9)
save(fig,'margins')

sh=S['ccs_shuffle']['conditions']['schema_block']['metrics']
rows=[]
for key,title,scale in [('top1_accuracy','Top-1 (\\%)',100),('mrr_at_5','MRR@5',1),('mean_margin','Mean margin',1)]:
    d=sh[key];fmt='.2f' if scale==100 else '.6f'
    rows.append([title,format(d['observed']*scale,fmt),format(d['mean']*scale,fmt),'['+', '.join(format(v*scale,fmt) for v in d['permutation_reference_95'])+']',f"{d['holm_adjusted_upper_tail']:.4f}"])
table('shuffle_table','Candidate-wise CCS permutation, with shared permutations within compact-input blocks (1,000 trials). Intervals describe the central 95\\% of permuted results.','tab:ccs-shuffle',['Metric','Observed','Shuffle mean','95\\% reference','Adjusted $p$'],rows,'lrrrr')
trials=list(csv.DictReader((DATA/'ccs_shuffle_trials.csv').open(encoding='utf-8-sig')));trials=[r for r in trials if r['mode']=='schema_block']
fig,axes=plt.subplots(1,2,figsize=(5.8,2.8),layout='constrained')
for ax,key,label,scale in zip(axes,['top1_accuracy','mean_margin'],['Top-1 accuracy (%)','Mean candidate margin'],[100,1]):
    ax.hist([float(r[key])*scale for r in trials],bins=22,color=GRAY,edgecolor='white',label='Shuffled CCS')
    ax.axvline(sh[key]['observed']*scale,color=ORANGE,lw=1.7,ls='--',label='Observed CCS');ax.set_xlabel(label);ax.set_ylabel('Permutation draws')
    ax.legend(fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.01))
save(fig,'ccs_shuffle')

ops=S['acceptance']['operating_points'];chosen=[ops[0],ops[1],ops[5],ops[7]]
labels=['Leading score','Unique candidate','Gap $\\geq0.05$','Gap $\\geq0.15$']
table('routing_table','Acceptance controls at a leading-score threshold of 0.80. The lower review boundary is 0.60.','tab:acceptance-policy',['Policy','Direct','Coverage (\\%)','Direct errors','Further handling'],[[label,f"{r['direct']:,}",f"{100*r['coverage']:.2f}",r['direct_errors'],f"{r['further_handling']:,}"] for label,r in zip(labels,chosen)],'lrrrr')
sweeps=list(csv.DictReader((DATA/'acceptance_sweep.csv').open(encoding='utf-8-sig')))
fig,axes=plt.subplots(1,2,figsize=(5.8,2.8),layout='constrained')
for policy,label,color in [('winner_threshold','Leading score',BLUE),('unique_threshold','Unique candidate',ORANGE)]:
    points=[p for p in sweeps if p['policy']==policy]
    axes[0].plot([float(p['threshold']) for p in points],[100*float(p['coverage']) for p in points],label=label,color=color)
axes[0].set_xlabel('Acceptance threshold');axes[0].set_ylabel('Direct coverage (%)');axes[0].set_ylim(0,100);axes[0].legend(fontsize=8)
points=[p for p in sweeps if p['policy']=='winner_margin']
axes[1].plot([float(p['gap']) for p in points],[100*float(p['coverage']) for p in points],color=BLUE,label='Minimum score gap')
axes[1].axhline(100*ops[1]['coverage'],color=ORANGE,ls='--',label='Unique at 0.80')
axes[1].set_xlabel('Top-1 − Top-2 score gap');axes[1].set_ylabel('Direct coverage (%)');axes[1].set_ylim(0,100);axes[1].legend(fontsize=8)
save(fig,'acceptance')

hpath=DATA/'hcs_extension.json'
if hpath.exists():
    h=json.loads(hpath.read_text())
    table('hcs_extension_table','Optional historical adjustment under the same four-cue weights.','tab:hcs-extension',['Configuration','Top-1 (\\%)','Direct','Coverage (\\%)','Direct errors'],[[name,f"{100*m['top1_accuracy']:.2f}",f"{r['direct']:,}",f"{100*r['coverage']:.2f}",r['direct_errors']] for name,m,r in [('Four cues',h['four_cue'],h['routing_before']),('With history',h['with_hcs'],h['routing_after'])]],'lrrrr')
(DEST/'manifest.json').write_text(json.dumps({'source':str(DATA),'weights':S['weights'],'records':N,'figures':['cue_effects','ranking','margins','ccs_shuffle','acceptance']},indent=2))
print(DEST)
