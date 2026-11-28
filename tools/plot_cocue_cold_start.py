"""Plot audited cold-start results and ambiguity-aware routing; compare matched-cohort baselines.

Run audit_cocue_cold_start.py and analyze_full_candidate_pool.py first.
No model calls, database connections, or changes to raw experiment files.
"""
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cocue_reference import evidence_directory, OVERRIDES, scope_config
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from plot_cocue_experiments import Output, style, digest, BLUE, GREEN, ORANGE, GRAY, LIGHT, INK
from plot_ccs_margin_gain import draw as draw_ccs_margin_gain

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = evidence_directory()
DEST = ROOT / 'paper_cocue/figs/final_18'
MODULES = ['ECS', 'RCS', 'MVCS', 'CCS']
SCENARIOS = {
    'ba_asset_account':'Asset accounts', 'ba_person_info':'Personal information',
    'ba_product_info':'Product information (BA)', 'ba_security_account':'Securities accounts',
    'ba_single_account_relate':'Single-account relationships', 'bd_agency_client':'Agency clients',
    'bd_agency_option_contract':'Agency option contracts', 'bd_agency_option_trade':'Agency option trades',
    'bd_agency_product_sum_client':'Client product-trade summaries',
    'bd_agency_stock_position':'Agency stock positions',
    'bd_agency_stock_sum_cust_risk':'Stock-trade summaries by client risk',
    'bd_agency_stock_trade':'Agency stock trades', 'bd_bond_position':'Bond positions',
    'bd_position_profit':'Position profit', 'bd_product_info':'Product information (BD)',
    'bd_repurchase_contract':'Repurchase contracts', 'bd_risk_letter':'Risk notices',
    'bd_smt_contract':'SMT contracts', 'securities_code_mapping':'Securities-code mapping',
}

def table(name, caption, label, headers, rows, spec):
    text = [r'\begin{table}[tbp]', r'\centering\small', r'\setlength{\tabcolsep}{4pt}',
            rf'\caption{{{caption}}}', rf'\label{{{label}}}', rf'\begin{{tabular}}{{{spec}}}',
            r'\toprule', ' & '.join(headers) + r' \\', r'\midrule']
    text += [' & '.join(map(str, row)) + r' \\' for row in rows]
    text += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    (DEST / (name + '.tex')).write_text('\n'.join(text), encoding='utf-8')

def finish(out, audit, summary):
    with (DEST/'figure_data.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['figure','series','metric','value','unit'])
        w.writeheader(); w.writerows(out.records)
    with (DEST/'routing_counts.csv').open('w', newline='', encoding='utf-8') as f:
        cols = ['threshold','n','direct','direct_correct','manual_ambiguity','secondary_eligible','manual_low','winner_only_high']
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        w.writerows({k:r.get(k,0) for k in cols} for r in audit['routing'])
    manifest = {'audit_sha256':digest(EVIDENCE/'run_audit.json'),
                'summary_sha256':digest(EVIDENCE/'summary.json'),
                'baseline_metrics_sha256':digest(EVIDENCE/'baseline_top1.json'),
                'reference_overrides_sha256':audit['reference_overrides_sha256'],
                'scope':audit['scope'], 'ccs_rank_benefit_sha256':digest(EVIDENCE/'ccs_rank_benefit.json'),
                'sources':{k:{f:v[f] for f in ['source','sha256']} for k,v in audit['runs'].items()},
                'gold_sha256':audit['gold_sha256'], 'routing_protocol':audit['routing_protocol'],
                'unit':'records, with shared structural evidence within 18 scenarios',
                'error_bars':'none; one saved scoring run per configuration, followed by offline reweighting',
                'qa':out.qa, 'figures':[{'name':n,'caption':c,'sha256':digest(DEST/(n+'.pdf'))} for n,c in out.figures]}
    (DEST/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    tiles=[]
    for name,_ in out.figures:
        with Image.open(DEST/(name+'.png')) as im:
            thumb=im.convert('RGB'); thumb.thumbnail((1000,570),Image.Resampling.LANCZOS)
            tile=Image.new('RGB',(1040,620),'white');tile.paste(thumb,((1040-thumb.width)//2,35))
            ImageDraw.Draw(tile).text((20,10),name,fill=INK);tiles.append(tile)
    sheet=Image.new('RGB',(2080,620*((len(tiles)+1)//2)),LIGHT)
    for i,tile in enumerate(tiles):sheet.paste(tile,((i%2)*1040,(i//2)*620))
    sheet.save(DEST/'overview.png')
    includes=[]
    for name,caption in out.figures:
        includes += [r'\begin{figure}[tbp]',r'\centering',
            rf'\includegraphics[width=\linewidth]{{figs/final_18/{name}.pdf}}',
            rf'\caption{{{caption}}}',rf'\label{{fig:{name}}}',r'\end{figure}','']
    (DEST/'latex_includes.tex').write_text('\n'.join(includes),encoding='utf-8')

def main():
    audit=json.loads((EVIDENCE/'run_audit.json').read_text())
    s=json.loads((EVIDENCE/'summary.json').read_text())
    for v in audit['runs'].values():assert digest(v['source'])==v['sha256'], 'Raw results changed; rerun audit'
    assert digest(ROOT/'outputs/excel_table_label_candidates.json')==audit['gold_sha256']==s['protocol']['gold_sha256']
    runs=audit['runs']; n=runs['full']['counts']['n']; assert s['total_records']==n
    assert s['full']['top1_correct']==runs['full']['counts']['top1']
    assert digest(OVERRIDES)==audit['reference_overrides_sha256']==s['protocol']['reference_overrides_sha256']
    assert audit['scope']==scope_config()==s['protocol']['scope']
    style(); out=Output(DEST)

    original_save = out.save
    def save_figure(fig, name, caption):
        for ax in fig.axes:
            title=ax.get_title(loc='left')
            if title and not ax.get_xlabel():
                ax.set_xlabel(title.split(') ',1)[-1])
            ax.set_title('',loc='left')
        original_save(fig,name,caption)
    out.save=save_figure

    # Current-cohort ranking comparison, separate from historical baselines.
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.0),layout='constrained')
    for ax,metric,title in zip(axes,['top1_accuracy','mrr_at_5'],['(a) Classification Top-1 accuracy','(b) MRR@5']):
        vals=[s['ecs_rcs_baseline'][metric],s['full'][metric]]
        bars=ax.bar(['ECS + RCS','CoCue'],vals,color=[GRAY,BLUE],width=.55)
        ax.set_ylim(0,1.14);ax.set_yticks([0,.25,.5,.75,1]);ax.set_title(title,loc='left');ax.grid(axis='y',color=LIGHT)
        ax.bar_label(bars,labels=[f'{v*100:.2f}%' if metric=='top1_accuracy' else f'{v:.6f}' for v in vals],padding=5)
        for label,v in zip(['ECS + RCS','CoCue'],vals):out.values('ranking',label,metric,v,'fraction')
    out.save(fig,'ranking','Fixed-pool ranking on 16,379 records using the same cached candidate scores.')

    fig,ax=plt.subplots(figsize=(7.2,5.8),layout='constrained')
    groups=runs['full']['by_scenario']; names=list(groups)
    vals=[groups[k]['top1']/groups[k]['n']*100 for k in names]
    bars=ax.barh([SCENARIOS[k] for k in names],vals,color=[ORANGE if v<100 else BLUE for v in vals],height=.65)
    ax.bar_label(bars,labels=[f'{v:.2f}%' for v in vals],padding=3,fontsize=8)
    ax.invert_yaxis();ax.set_xlim(0,114);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('Classification Top-1 accuracy (%)');ax.grid(axis='x',color=LIGHT)
    for k,v in zip(names,vals):out.values('scenarios',k,'Top-1',v,'%')
    out.save(fig,'scenarios','Classification Top-1 accuracy across 18 securities scenarios. Risk notices contain 131 records and securities-code mapping contains 248; each other scenario contains 1,000.')

    ret=s['retrieval']; fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),layout='constrained')
    for name,label,color in [('ECS','Semantic',BLUE),('RCS','Rules',ORANGE),('FUSED','Fused',GREEN)]:
        vals=[ret['common_budget_curve'][str(k)][name]*100 for k in [1,3]]+[ret['stages'][name]['recall_all_records']*100]
        axes[0].plot([0,1,2],vals,'o-',label=label,color=color,lw=1.6)
        for k,v in zip(['1','3','all'],vals):out.values('candidates',name,'Prefix '+k,v,'%')
    axes[0].set(xticks=[0,1,2],xticklabels=['First 1','First 3','Entire list'],ylim=(0,106),yticks=[0,25,50,75,100],ylabel='Candidate coverage (%)')
    axes[0].set_title('(a) Coverage by prefix',loc='left');axes[0].legend(loc='lower right');axes[0].grid(color=LIGHT)
    vals=[ret['stages'][k]['mean_returned_candidates'] for k in ['ECS','RCS','FUSED']]
    bars=axes[1].bar(['Semantic','Rules','Fused'],vals,color=[BLUE,ORANGE,GREEN],width=.55)
    axes[1].bar_label(bars,fmt='%.2f',padding=4);axes[1].set_ylim(0,8);axes[1].set_ylabel('Mean number of candidates');axes[1].set_title('(b) Candidate budget',loc='left');axes[1].grid(axis='y',color=LIGHT)
    for k,v in zip(['ECS','RCS','FUSED'],vals):out.values('candidates',k,'Mean size',v,'candidates')
    out.save(fig,'candidates','Candidate coverage and list sizes before reranking. Entire-list coverage uses each channel\'s returned list; prefix coverage uses its original generation order.')

    tags=list(runs); labels=['CoCue','w/o ECS','w/o RCS','w/o MVCS','w/o CCS']
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),layout='constrained')
    for ax,metric,title,scale in zip(axes,['top1','mrr5'],['(a) Classification Top-1 accuracy (%)','(b) MRR@5'],[100,1]):
        vals=[runs[k]['counts'][metric]/n*scale for k in tags]
        bars=ax.barh(labels,vals,color=[BLUE]+[GRAY]*4,height=.6)
        ax.bar_label(bars,labels=[f'{v:.2f}' if scale==100 else f'{v:.6f}' for v in vals],padding=3,fontsize=8)
        ax.invert_yaxis();ax.set_xlim(0,scale*1.18);ax.set_xticks(np.linspace(0,scale,5));ax.set_title(title,loc='left');ax.grid(axis='x',color=LIGHT)
        for k,v in zip(tags,vals):out.values('ablations',k,metric,v,'%' if scale==100 else 'fraction')
    out.save(fig,'ablations','Separate module-removal runs, with cached candidate scores aggregated under the current weights. All runs use the same 16,379 records.')

    mods=s['contributions']['modules']; fig,axes=plt.subplots(1,2,figsize=(7.2,3.3),layout='constrained')
    left=np.zeros(len(MODULES))
    for key,label,color in [('positive_ratio','Positive',GREEN),('negative_ratio','Negative',ORANGE),('neutral_ratio','Neutral',LIGHT)]:
        vals=np.array([mods[m][key]*100 for m in MODULES]);axes[0].barh(MODULES,vals,left=left,color=color,label=label,height=.6);left+=vals
        for m,v in zip(MODULES,vals):out.values('margins',m,key,float(v),'%')
    axes[0].invert_yaxis();axes[0].set_xlim(0,100);axes[0].set_xlabel('Records (%)');axes[0].set_title('(a) Margin contribution sign',loc='left');axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=3,fontsize=7)
    vals=[mods[m]['mean_margin_contribution'] for m in MODULES]
    bars=axes[1].barh(MODULES,vals,color=BLUE,height=.6);axes[1].bar_label(bars,labels=[f'{v:+.4f}' for v in vals],padding=3,fontsize=8)
    axes[1].invert_yaxis();axes[1].set_xlim(0,.145);axes[1].set_xticks([0,.04,.08,.12]);axes[1].set_xlabel('Mean signed contribution');axes[1].set_title('(b) Score separation',loc='left');axes[1].grid(axis='x',color=LIGHT)
    for m,v in zip(MODULES,vals):out.values('margins',m,'Mean margin',v,'GCS')
    out.save(fig,'margins','Four-cue contributions to the score difference between the highest-ranked admissible and inadmissible candidates over 16,379 records.')

    effects=audit['fixed_pool_removals']; fig,ax=plt.subplots(figsize=(7.2,3.0),layout='constrained')
    ys=np.arange(len(MODULES))
    for key,offset,color in [('corrections',-.18,GREEN),('harms',.18,ORANGE)]:
        vals=[effects[m][key] for m in MODULES];bars=ax.barh(ys+offset,vals,height=.32,color=color,label=key.capitalize())
        ax.bar_label(bars,padding=4,fontsize=8)
        for m,v in zip(MODULES,vals):out.values('cue_effects',m,key,v,'records')
    ax.set_yticks(ys,MODULES);ax.invert_yaxis();ax.set_xlim(0,1750);ax.set_xticks([0,500,1000,1500]);ax.set_xlabel('Records whose Top-1 correctness changes');ax.legend(loc='lower right');ax.grid(axis='x',color=LIGHT)
    out.save(fig,'cue_effects','Corrections and harms when restoring each cue from a neutral-one baseline on 16,379 records. Other scores and the complete candidate pools remain unchanged.')

    benefit=json.loads((EVIDENCE/'ccs_rank_benefit.json').read_text())
    assert benefit['source_sha256']==runs['full']['sha256']
    assert benefit['protocol']==s['protocol']
    draw_ccs_margin_gain(out, benefit)
    changes=benefit['changed_records']
    assert benefit['counts']['worsened']==0
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.0),layout='constrained')
    y=np.arange(len(changes))
    axes[0].scatter([c['without_ccs_rank'] for c in changes],y,marker='s',color=GRAY,label='CCS neutralized',zorder=3)
    axes[0].scatter([c['with_ccs_rank'] for c in changes],y,marker='o',color=BLUE,label='Full CoCue',zorder=3)
    for i,c in enumerate(changes):
        axes[0].plot([c['without_ccs_rank'],c['with_ccs_rank']],[i,i],color=LIGHT,zorder=1)
        out.values('ccs_benefit',c['record_id'],'Without CCS rank',c['without_ccs_rank'],'rank')
        out.values('ccs_benefit',c['record_id'],'With CCS rank',c['with_ccs_rank'],'rank')
    axes[0].set_yticks(y,[c['record_id'].rsplit('_',1)[-1] for c in changes])
    axes[0].set_ylabel('Securities-code mapping record')
    axes[0].set_xticks([1,2,3,4,5]);axes[0].set_xlim(.7,5.3)
    axes[0].set_xlabel('Target rank (lower is better)')
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.22),fontsize=7,ncol=1)
    margin=benefit['margin']
    vals=[100*margin[k] for k in ['positive_ratio','negative_ratio','neutral_ratio']]
    bars=axes[1].barh(['Positive','Negative','Neutral'],vals,color=[GREEN,ORANGE,GRAY],height=.55)
    axes[1].bar_label(bars,labels=[f'{v:.2f}%' for v in vals],padding=4,fontsize=8)
    axes[1].set_xlim(0,112);axes[1].set_xticks([0,25,50,75,100]);axes[1].invert_yaxis()
    axes[1].set_xlabel('Records by CCS margin sign (%)')
    for label,v in zip(['Positive','Negative','Neutral'],vals):out.values('ccs_benefit',label,'Margin sign',v,'%')
    out.save(fig,'ccs_benefit','CCS fixed-pool rank changes on the three post-hoc-reannotated securities-code-mapping records under the revised reference (left), and its score-margin sign over all 16,379 records (right). No Top-1 correctness changes; all other target ranks are unchanged.')

    curve=audit['routing']; fig,axes=plt.subplots(1,2,figsize=(7.2,3.4),layout='constrained')
    xx=[r['threshold'] for r in curve]
    categories=['direct','manual_ambiguity','secondary_eligible','manual_low']
    axes[0].stackplot(xx,*[[r.get(k,0)/n*100 for r in curve] for k in categories],
                     colors=[GREEN,ORANGE,BLUE,GRAY],labels=['Direct','Manual: multiple','Secondary review','Manual: low'])
    axes[0].set(xlim=(.6,.95),ylim=(0,100),xlabel='Acceptance threshold',ylabel='Records (%)')
    axes[0].set_title('(a) Full-pool routing',loc='left');axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=2,fontsize=7)
    for key,label,color in [('direct','Direct coverage',GREEN),('winner_only_high','Winner-only coverage',GRAY)]:
        axes[1].plot(xx,[r.get(key,0)/n*100 for r in curve],label=label,color=color,ls='--' if key=='winner_only_high' else '-')
    axes[1].plot(xx,[r['direct_correct']/r['direct']*100 if r.get('direct') else np.nan for r in curve],label='Direct-set accuracy',color=BLUE)
    axes[1].set(xlim=(.6,.95),ylim=(0,105),yticks=[0,25,50,75,100],xlabel='Acceptance threshold',ylabel='Percentage (%)')
    axes[1].set_title('(b) Coverage and correctness',loc='left');axes[1].legend(loc='lower left',fontsize=7);axes[1].grid(color=LIGHT)
    for ax in axes:ax.axvline(.8,color=INK,lw=.8,ls=':');ax.set_xticks([.6,.7,.8,.9,.95])
    for r in curve:
        for k in categories+['direct_correct','winner_only_high']:out.values('acceptance',str(r['threshold']),k,r.get(k,0),'records')
    out.save(fig,'acceptance','Offline routing over complete candidate pools with the lower review boundary fixed at 0.60. Direct acceptance requires exactly one candidate at or above the acceptance threshold; multiple qualifying candidates go to manual review.')

    metrics=json.loads((EVIDENCE/'baseline_top1.json').read_text())['methods']
    keys=['simple_rule_based','rule_based','llm_direct','llm_rag','cocue']
    for metric in metrics.values():
        assert metric['n']==n, 'Baseline record cohorts must match'
        assert digest(metric['source'])==metric['sha256'], 'Baseline source changed; recompute metrics'
    labels=['Simple Rule','Rule-Based','LLM Direct','LLM-RAG','CoCue']
    vals=[metrics[k]['correct']/metrics[k]['n']*100 for k in keys]
    fig,ax=plt.subplots(figsize=(7.2,3.0),layout='constrained')
    bars=ax.barh(labels,vals,color=[GRAY,GRAY,GRAY,ORANGE,BLUE],height=.6)
    ax.bar_label(bars,labels=[f'{v:.2f}%' for v in vals],padding=4)
    ax.invert_yaxis();ax.set_xlim(0,112);ax.set_xticks([0,25,50,75,100])
    ax.set_xlabel('Top-1 classification accuracy (%)');ax.grid(axis='x',color=LIGHT)
    for k,v in zip(keys,vals):out.values('baselines',k,'Top-1',v,'%')
    out.save(fig,'baselines','Record-weighted Top-1 classification accuracy after shared catalog-only normalization on the same 16,379 records across 18 securities scenarios.')
    table('baseline_table','Record-weighted Top-1 accuracy after catalog-only normalization (16,379 records, 18 scenarios).','tab:effectiveness',
          ['Method','Correct','Accuracy (\\%)'],
          [[label,f"{metrics[k]['correct']:,}",f'{v:.2f}'] for k,label,v in zip(keys,labels,vals)],'lrr')

    rows=[]
    for k,label in zip(tags,[r'\method{}',r'w/o \ecs{}',r'w/o \rcs{}',r'w/o \mvcs{}',r'w/o \ccs{}']):
        c=runs[k]['counts'];rows.append([label,f'{100*c["top1"]/n:.2f}',f'{c["mrr5"]/n:.6f}'])
    table('ablation_table','Classification Top-1 accuracy and MRR@5 on the same 16,379 records. Accuracy values are percentages.','tab:cue-removal',['Configuration','Top-1','MRR@5'],rows,'lrr')
    rows=[[m]+[f'{mods[m][k]*100:.2f}' for k in ['positive_ratio','negative_ratio','neutral_ratio']]+[f'{mods[m]["mean_margin_contribution"]:+.6f}'] for m in MODULES]
    table('margin_table','Per-cue admissible--inadmissible margin contributions over 16,379 records. Sign frequencies are percentages.','tab:cue-margins',['Cue','Positive','Negative','Neutral',r'Mean $\Delta_j$'],rows,'lrrrr')
    rows=[[m,effects[m]['corrections'],effects[m]['harms'],f'{effects[m]["delta_mrr5"]/n:+.6f}'] for m in MODULES]
    table('cue_effect_table','Effect of restoring one cue in a fixed-pool neutral-one replay. Corrections and harms compare Top-1 correctness; the final column is the change in mean MRR@5.','tab:cue-effects',['Cue','Corrections','Harms',r'$\Delta$MRR@5'],rows,'lrrr')
    rows=[]
    for r in curve:
        if r['threshold'] in [.75,.8,.85,.9]:
            rows.append([f'{r["threshold"]:.2f}',f'{r["direct"]:,}',f'{r["direct"]/n*100:.2f}',f'{r.get("manual_ambiguity",0):,}',f'{r.get("secondary_eligible",0):,}',f'{r.get("manual_low",0):,}',f'{r["direct_correct"]/r["direct"]*100:.2f}'])
    table('routing_table','Offline ambiguity-aware routing. Multiple means at least two candidates meet the acceptance threshold. Secondary counts review-eligible records, not completed reviews. Coverage and direct-set accuracy are percentages.','tab:acceptance-policy',[r'$\tau_{\mathrm a}$','Direct','Coverage','Multiple','Secondary','Low','Direct acc.'],rows,'rrrrrrr')
    finish(out,audit,s)

if __name__=='__main__':main()
