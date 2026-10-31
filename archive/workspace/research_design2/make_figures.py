"""Static publication-style figures from completed, hash-checked study results.

No model calls and no placeholder result rendering. PNG and SVG only.
Run --self-check to validate schema guards without reading experiment results.
Run --validate-only after analysis, or normally to render the two-panel figure.
--frontier additionally renders the discrete global-scale comparison separately.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent
RESULTS=ROOT/'results'
FIGURES=WORK/'output'/'figures'
SEEDS=(17,29)
ARMS=('main_only','generic','order','source')
ARM_LABELS={'main_only':'Main only','generic':'General auxiliary','order':'Order auxiliary','source':'Source auxiliary'}
COLORS={'main_only':'#2563A6','generic':'#C77913','order':'#168A70','source':'#8155A6'}
MARKERS={17:'o',29:'s'}
STAGE_KEYS=('00','11','10','01')
STAGE_NAMES=('Base\nC0 / R0','Full\nC1 / R1','Context only\nC1 / R0','Answer stage only\nC0 / R1')
SCALE_KEYS=('0.0','0.25','0.5','0.75','1.0')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def method(arm,seed,spec='full'):return f'{arm}_s{seed}_step300_{spec}'


def check_probability(value,label):
    if not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value) or not 0<=value<=1:
        raise ValueError(f'{label} must be a finite probability, got {value!r}')
    return float(value)


def check_interval(interval,label):
    if not isinstance(interval,list) or len(interval)!=2:raise ValueError(f'{label} must have two endpoints')
    low=check_probability(interval[0],label+'.low');high=check_probability(interval[1],label+'.high')
    if low>high:raise ValueError(f'{label} endpoints are reversed')
    return [low,high]


def validate_card(card,label):
    main=card['main_cross'];source=card['source']
    if not source.get('measured'):raise ValueError(label+' lacks source evaluation')
    check_probability(main['estimate'],label+'.main')
    check_interval(main['ci95'],label+'.main_ci95')
    check_probability(source['accuracy'],label+'.source')
    check_interval(source['accuracy_ci95'],label+'.source_ci95')
    for value,name in ((main['denominator'],'main denominator'),(main['n_bases'],'main bases'),
                       (main['n_families'],'main families'),(source['n_rows'],'source rows')):
        if not isinstance(value,(int,float)) or value<=0 or int(value)!=value:raise ValueError(label+' invalid '+name)
    return (int(main['denominator']),int(main['n_bases']),int(main['n_families']),int(source['n_rows']))


def coordinates(card):
    return {'main':card['main_cross']['estimate'],'main_ci95':card['main_cross']['ci95'],
            'source':card['source']['accuracy'],'source_ci95':card['source']['accuracy_ci95']}


def validate_summary(summary,include_frontier=False):
    if summary.get('schema_version')!='role-study-analysis-v2' or summary.get('analysis_status')!='complete':
        raise ValueError('A complete role-study-analysis-v2 summary is required; incomplete runs are not plotted')
    if summary.get('training_seeds_pooled') is not False or summary.get('test_selection_used') is not False:
        raise ValueError('Expected separate seeds and no test selection')
    methods=summary['splits']['test']['methods'];base=methods['base']
    denominator=validate_card(base,'base');points={'base':coordinates(base)}
    for seed in SEEDS:
        for arm in ARMS:
            name=method(arm,seed);card=methods[name]
            if card.get('method')!=name:raise ValueError('Method/card mismatch: '+name)
            if validate_card(card,name)!=denominator:raise ValueError('Methods have different evaluation denominators')
            points[name]=coordinates(card)
        cells=summary['mechanism']['test']['main_only'][str(seed)]['cells']
        expected={'00':'base','11':method('main_only',seed),
                  '10':method('main_only',seed,'context_only'),'01':method('main_only',seed,'answer_only')}
        for stage in STAGE_KEYS:
            card=cells[stage];name=expected[stage]
            if card.get('method')!=name:raise ValueError('Stage/card mismatch: '+stage)
            if validate_card(card,name)!=denominator:raise ValueError('Stage denominator mismatch')
            if coordinates(card)!=coordinates(methods[name]):raise ValueError('Stage and method result cards disagree')
            points[f'stage_s{seed}_{stage}']=coordinates(card)
        if include_frontier:
            scale=summary['global_scale'][str(seed)]
            for alpha in SCALE_KEYS:
                card=scale['scales'][alpha]
                expected_method=('base' if alpha=='0.0' else method('main_only',seed,'full' if alpha=='1.0' else 'scale_'+alpha))
                if card.get('method')!=expected_method or coordinates(card)!=coordinates(methods[expected_method]):
                    raise ValueError('Scale and method result cards disagree')
                if validate_card(card,f'scale {alpha}, seed {seed}')!=denominator:raise ValueError('Scale denominator mismatch')
                points[f'scale_s{seed}_{alpha}']=coordinates(card)
    return {'status':'PASS','main_choice_rows':denominator[0],'base_scenarios':denominator[1],
            'grammar_families':denominator[2],'source_choice_rows':denominator[3],
            'seeds':list(SEEDS),'points':points,'no_seed_pooling':True}


def load_completed_summary(path,include_frontier):
    path=Path(path).resolve();summary=read(path)
    manifest=read(path.parent/'analysis_manifest.json')
    if manifest['summary_sha256']!=digest(path):raise ValueError('Summary hash differs from analysis manifest')
    if manifest['analysis_source_sha256']!=digest(ROOT/'analyze_study.py'):
        raise ValueError('Analysis source differs from the source recorded for these results')
    if manifest['analysis_preregistration_sha256']!=digest(path.parent/'analysis_preregistration.json'):
        raise ValueError('Analysis preregistration hash mismatch')
    integrity=read(path.parent/'integrity.json')
    if not integrity.get('original_parameters_byte_identical') or not integrity.get('test_base_replay_exact'):
        raise ValueError('Required base-parameter / replay integrity checks did not pass')
    if integrity['summary_index_sha256']!=digest(path.parent/'summary_index.json'):
        raise ValueError('Summary index changed after integrity checks')
    for relative,expected in manifest['consumed_artifact_hashes'].items():
        if digest(ROOT/relative)!=expected:raise ValueError('Consumed experiment artifact changed: '+relative)
    audit=validate_summary(summary,include_frontier)
    return summary,audit,{'summary_path':str(path),'summary_sha256':digest(path),
                         'analysis_manifest_sha256':digest(path.parent/'analysis_manifest.json'),
                         'integrity_sha256':digest(path.parent/'integrity.json')}


def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,
      'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'figure.dpi':150,'savefig.dpi':240,
      'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#77818B',
      'axes.labelcolor':'#24313F','text.color':'#24313F','xtick.color':'#43505E','ytick.color':'#43505E',
      'svg.fonttype':'none','axes.unicode_minus':False})
    return plt,Line2D


def interval_point(ax,x,y,xci,yci,color,marker='o',open_marker=False,size=54,zorder=3):
    """Draw the actual interval endpoints, even if a percentile CI is asymmetric."""
    if xci is not None:ax.hlines(y,100*xci[0],100*xci[1],color=color,alpha=.30,lw=1.2,zorder=zorder-1)
    if yci is not None:ax.vlines(x,100*yci[0],100*yci[1],color=color,alpha=.50,lw=1.35,zorder=zorder-1)
    ax.scatter([x],[y],marker=marker,s=size,facecolor='white' if open_marker else color,
               edgecolor=color,lw=1.4,zorder=zorder)


def axes_style(ax,ylabel=True):
    ax.set_ylim(-1,101);ax.set_yticks(range(0,101,20));ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DCE2E8',lw=.6)
    if ylabel:ax.set_ylabel('Source retrieval accuracy (%)')


def footer(figure,audit,extra=''):
    line1=(f"Qwen3-4B; synthetic three-person/three-event accounts; {audit['base_scenarios']} base stories, "
           f"{audit['grammar_families']} grammar families. Training seeds are shown separately.")
    line2=(f"Main: {audit['main_choice_rows']:,} choices, equal-weight mean of two experience-question phrasings on role-conflict cases; "
           f"source: all {audit['source_choice_rows']:,} choices.")
    line3='Intervals: marginal 95% hierarchical bootstrap (families, then stories); repeated choices are not independent stories.'
    figure.text(.055,.105,line1,fontsize=8.1,va='top')
    figure.text(.055,.079,line2,fontsize=8.1,va='top')
    figure.text(.055,.053,line3,fontsize=8.1,va='top')
    if extra:figure.text(.055,.027,extra,fontsize=8.1,va='top')


def save_figure(figure,stem,metadata):
    FIGURES.mkdir(parents=True,exist_ok=True)
    paths=[]
    for extension in ('png','svg'):
        path=FIGURES/f'{stem}.{extension}'
        figure.savefig(path,facecolor='white',dpi=240)
        paths.append(path)
    sidecar=FIGURES/f'{stem}.json'
    sidecar.write_text(json.dumps(dict(metadata,outputs={str(p):digest(p) for p in paths}),
                                  ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return [str(p) for p in paths]+[str(sidecar)]


def make_main(summary,audit,provenance):
    plt,Line2D=plotting();methods=summary['splits']['test']['methods']
    fig,(left,right)=plt.subplots(1,2,figsize=(13.2,6.8))
    fig.subplots_adjust(left=.065,right=.985,bottom=.30,top=.86,wspace=.28)
    fig.suptitle('Experience and source retrieval after fine-tuning',fontsize=15,x=.055,ha='left',y=.96)
    left.set_title('(a) Training arms: fixed step 300',loc='left',pad=13)
    left.set_xlabel('Experience retrieval on role-conflict cases (%)')
    axes_style(left)
    base=methods['base'];bc=coordinates(base)
    lower=min(methods[method(a,s)]['main_cross']['ci95'][0] for a in ARMS for s in SEEDS)
    lower=min(lower,bc['main_ci95'][0]);xmin=max(0,5*math.floor(100*lower/5)-5)
    left.set_xlim(xmin,101)
    for seed in SEEDS:
        for arm in ARMS:
            c=coordinates(methods[method(arm,seed)])
            interval_point(left,100*c['main'],100*c['source'],c['main_ci95'],c['source_ci95'],
                           COLORS[arm],MARKERS[seed],open_marker=seed==29)
    interval_point(left,100*bc['main'],100*bc['source'],bc['main_ci95'],bc['source_ci95'],
                   '#202833','*',size=130,zorder=5)
    arms=[Line2D([],[],marker='o',linestyle='none',color=COLORS[a],label=ARM_LABELS[a],markersize=6) for a in ARMS]
    arms.append(Line2D([],[],marker='*',linestyle='none',color='#202833',label='Unmodified base',markersize=9))
    left.legend(handles=arms,loc='upper left',bbox_to_anchor=(-.015,-.19),frameon=False,ncol=3,
                handletextpad=.45,columnspacing=1.05)
    right.set_title('(b) Main-only: computation-stage interventions',loc='left',pad=13)
    axes_style(right);right.set_xlim(-.45,3.45);right.set_xticks(range(4),STAGE_NAMES)
    right.tick_params(axis='x',length=0,pad=8)
    for seed in SEEDS:
        cells=summary['mechanism']['test']['main_only'][str(seed)]['cells']
        for pos,stage in enumerate(STAGE_KEYS):
            c=coordinates(cells[stage]);x=pos+(-.10 if seed==17 else .10)
            interval_point(right,x,100*c['source'],None,c['source_ci95'],
                           '#2563A6' if stage!='00' else '#202833',MARKERS[seed],open_marker=seed==29)
            right.hlines([100*c['source_ci95'][0],100*c['source_ci95'][1]],x-.035,x+.035,
                         color='#2563A6' if stage!='00' else '#202833',lw=1.1,alpha=.7)
    seeds=[Line2D([],[],marker=MARKERS[s],linestyle='none',markerfacecolor='#2563A6' if s==17 else 'white',
                  markeredgecolor='#2563A6',label=f'Seed {s}',markersize=6) for s in SEEDS]
    right.legend(handles=seeds,loc='upper center',bbox_to_anchor=(.5,-.19),frameon=False,ncol=2,
                 title='Marker shapes apply to both panels',title_fontsize=8)
    footer(fig,audit,'C = context before the question; R = question, choices and answer prefix. 0 = adapter off; 1 = adapter on.')
    metadata=dict(provenance,figure_kind='two_panel_training_and_stage',scope='One model; synthetic literal role attribution',
                  schema_audit=audit,script_sha256=digest(Path(__file__)),x_axis_main_minimum_percent=xmin,
                  stage_order=list(STAGE_KEYS),seed_pooling=False,ci_source='Summary source.accuracy_ci95 and main_cross.ci95')
    outputs=save_figure(fig,'role-interference-results',metadata);plt.close(fig);return outputs


def make_frontier(summary,audit,provenance):
    plt,Line2D=plotting();fig,axes=plt.subplots(1,2,figsize=(13.2,6.8),sharey=True)
    fig.subplots_adjust(left=.065,right=.985,bottom=.30,top=.86,wspace=.22)
    fig.suptitle('Global adapter strength and stage-specific interventions',fontsize=15,x=.055,ha='left',y=.96)
    points=[]
    for seed in SEEDS:
        scales=summary['global_scale'][str(seed)]['scales'];points.extend(coordinates(c) for c in scales.values())
        cells=summary['mechanism']['test']['main_only'][str(seed)]['cells'];points.extend(coordinates(cells[k]) for k in ('10','01'))
    xmin=max(0,5*math.floor(100*min(c['main_ci95'][0] for c in points)/5)-5)
    for ax,seed in zip(axes,SEEDS):
        axes_style(ax);ax.set_title(f'Seed {seed}',loc='left',pad=13)
        ax.set_xlim(xmin,101);ax.set_xlabel('Experience retrieval on role-conflict cases (%)')
        scales=summary['global_scale'][str(seed)]['scales'];cs=[coordinates(scales[a]) for a in SCALE_KEYS]
        ax.plot([100*c['main'] for c in cs],[100*c['source'] for c in cs],color='#75808B',lw=1.,ls='--',zorder=1)
        for j,(alpha,c) in enumerate(zip(SCALE_KEYS,cs)):
            interval_point(ax,100*c['main'],100*c['source'],c['main_ci95'],c['source_ci95'],'#536574',MARKERS[seed],open_marker=seed==29,size=43)
            offset=(5,7) if j%2==0 else (5,-13)
            ax.annotate('a='+alpha,(100*c['main'],100*c['source']),xytext=offset,textcoords='offset points',fontsize=8)
        for stage,color,marker in (('10','#C05B31','D'),('01','#8155A6','^')):
            c=coordinates(summary['mechanism']['test']['main_only'][str(seed)]['cells'][stage])
            interval_point(ax,100*c['main'],100*c['source'],c['main_ci95'],c['source_ci95'],color,marker,size=72,zorder=5)
    legend=[Line2D([],[],color='#75808B',ls='--',marker='o',label='Global scales 0, .25, .5, .75, 1'),
            Line2D([],[],color='#C05B31',ls='none',marker='D',label='Context only'),
            Line2D([],[],color='#8155A6',ls='none',marker='^',label='Answer stage only')]
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.175),frameon=False,ncol=3)
    footer(fig,audit,'Lines connect evaluated scales only; no claim is made about untested strengths or a continuous optimal frontier.')
    metadata=dict(provenance,figure_kind='separate_discrete_scale_comparison',schema_audit=audit,
                  script_sha256=digest(Path(__file__)),seed_pooling=False,scale_keys=list(SCALE_KEYS))
    outputs=save_figure(fig,'role-interference-scale-frontier',metadata);plt.close(fig);return outputs


def self_check():
    # Guard tests only: no figures and no synthetic results are rendered/saved.
    for value in (None,float('nan'),-0.01,1.01,True):
        try:check_probability(value,'test')
        except ValueError:pass
        else:raise AssertionError('Invalid probability accepted')
    for value in ([.7,.2],[None,.4],[.2],[-.1,.4]):
        try:check_interval(value,'test')
        except ValueError:pass
        else:raise AssertionError('Invalid interval accepted')
    for summary in ({},{'schema_version':'role-study-analysis-v2','analysis_status':'running'}):
        try:validate_summary(summary)
        except ValueError:pass
        else:raise AssertionError('Incomplete study accepted')
    assert len(ARMS)*len(SEEDS)==8 and len(STAGE_KEYS)==4
    return {'status':'PASS','invalid_probability_cases':5,'invalid_interval_cases':4,'incomplete_summary_cases':2,
            'figures_created':False,'experiment_results_read':False,'formats':['png','svg']}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--summary',type=Path,default=RESULTS/'summary.json')
    parser.add_argument('--frontier',action='store_true');parser.add_argument('--validate-only',action='store_true')
    parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:print(json.dumps(self_check(),indent=2));return
    summary,audit,provenance=load_completed_summary(args.summary,args.frontier)
    if args.validate_only:
        print(json.dumps(dict(audit,provenance=provenance),indent=2));return
    outputs=make_main(summary,audit,provenance)
    if args.frontier:outputs+=make_frontier(summary,audit,provenance)
    print(json.dumps({'status':'FIGURES_CREATED','outputs':outputs,'summary_sha256':provenance['summary_sha256']},indent=2))


if __name__=='__main__':main()
