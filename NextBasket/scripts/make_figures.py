"""One-command build for the NextBasket team review, using only archived results."""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from matplotlib.ticker import PercentFormatter, FormatStrFormatter
from matplotlib.backends.backend_pdf import PdfPages
from review_tables import (build, LABEL, N, R, ROOT, OUTPUT, LINKS, SOURCES,
                           source, digest, md_table)

FIG = OUTPUT/'figures'
INK, MUTED, GRID = '#142E43','#40596B','#D8E3EB'
BLUE, ORANGE, TEAL = '#006DA8','#B34700','#007263'
BG = '#F0F5F8'
MODELS = [('sasrec','Basket SASRec',INK,'^','--'),('semantic','Semantic ID',BLUE,'o','-'),
          ('permuted','Permuted ID',ORANGE,'s',':')]
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.labelsize':12,
    'axes.titlesize':15,'axes.titleweight':'bold','axes.titlecolor':INK,'axes.labelcolor':MUTED,
    'text.color':INK,'xtick.labelsize':12,'ytick.labelsize':12,'xtick.color':MUTED,
    'ytick.color':INK,'xtick.major.size':0,'ytick.major.size':0,'axes.spines.top':False,
    'axes.spines.bottom':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.axisbelow':True,'pdf.fonttype':42,'figure.facecolor':'white','savefig.dpi':300})
NAMES = ['F1_method','F2_test','F3_learning','F4_repeat_discovery','F5_history','F6_prefixes']
TITLES = ['From purchase records to a ranked basket','Test scores with 95% confidence intervals',
          'Learning curves for three training seeds','Repeat purchases and first purchases',
          'Five prior baskets versus twenty','Semantic overlap on missed products']
STEPS = [
    ('01 · Source and cleaning','prepare_retail.py'),
    ('02 · Baskets, time split and fixed catalog','prepare_retail.py'),
    ('03 · MiniLM, residual K-means, collision suffix and permutation','prepare_stage3_codes.py'),
    ('04 · Shared model architecture and training','neural_recommendation.py train_stage3_recommendation.py'),
    ('05 · Trie-constrained beam search','neural_recommendation.py train_stage3_recommendation.py'),
    ('06 · Full joint scores and the recency term','final_retrieval.py select_retrieval.py'),
    ('07 · SASRec and count-based controls','neural_recommendation.py baseline_models.py final_retrieval.py'),
    ('08 · Top lists, discovery slot and evaluation','discovery_slots.py run_final_test.py evaluation.py verify_final_test.py')]

def frame(i, h, subtitle, width=14):
    fig=plt.figure(figsize=(width,h))
    fig.text(.035,1-.36/h,f'NEXT BASKET    /    F{i}     •     SI 650',color=TEAL,fontsize=12,weight='bold')
    fig.text(.035,1-.82/h,TITLES[i-1],fontsize=23,weight='bold')
    fig.text(.035,1-1.17/h,subtitle,color=MUTED,fontsize=13)
    return fig

def note(fig,text):
    fig.text(.035,.29/fig.get_figheight(),text,color=MUTED,fontsize=12)

def method(d):
    data,conf,plan=d['retail'],d['config'],d['plan']
    cfg=conf['semantic_codes']
    width=conf['decode']['beam_width']
    k=plan['k']
    p=plan['params']['semantic']
    fig=frame(1,9.6,'All paths use the training catalog and the same chronological split.',15.6)
    ax=fig.add_axes([.032,.087,.936,.758])
    ax.set(xlim=(0,100),ylim=(0,100))
    ax.set_axis_off()
    def box(x,y,w,h,title,lines,tone=BLUE,fill=BG):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.1',
                                    fc=fill,ec='none'))
        ax.text(x+1.35,y+h-3.1,title,va='top',size=14,weight='bold',color=tone)
        ax.text(x+1.35,y+h-8.5,lines,va='top',size=12.5,linespacing=1.38)
    def arrow(a,b):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',color=MUTED,lw=1.6,mutation_scale=14))
    box(0,76,28,23,'01   UCI Online Retail II',
        f"{data['raw_rows']:,} transaction rows\nFilter returns and invalid rows\n{data['clean_rows']:,} rows after cleaning")
    box(32,76,30,23,'02   Purchase histories',
        f"{data['baskets']:,} customer baskets\nTrain → validation → test\n{data['catalog_products']:,} products in training")
    box(66,76,34,23,'03   Two code assignments',
        f"Training descriptions → MiniLM\n{cfg['levels']}-level residual K-means + suffix\nSemantic codes or shuffled tuples")
    arrow((28,87.5),(32,87.5))
    arrow((62,87.5),(66,87.5))
    box(0,31,28,36,'07   Other rankings',
        'Uniform random\nTraining popularity\nRepurchase counts\nBasket SASRec\n\nSame product catalog',INK,'#F3F1EB')
    ax.plot([47,47,14],[76,71.6,71.6],c=MUTED,lw=1.6)
    arrow((14,71.6),(14,67))
    arrow((47,71.6),(47,67))
    arrow((83,76),(83,67))
    box(32,51,68,16,'04   Basket Transformer',
        f"Mean within baskets  →  encode up to {conf['history_baskets']} baskets  →  predict three code tokens",TEAL,'#E4F4EF')
    arrow((48,51),(48,46))
    arrow((83,51),(83,46))
    box(32,23,31,23,'05   Beam search',
        f"Follow the valid code trie\nRetain up to {width} prefixes per step\nRank by joint log probability",BLUE,'#E7F2FB')
    box(67,23,33,23,'06   Full catalog',
        f"Score every valid code\nUse alone or mix with history\nDecay {p['decay']:g}  ·  model weight {p['weight']:g}",ORANGE,'#FFF0E4')
    for x,y in [(14,31),(47.5,23),(83.5,23)]:
        arrow((x,y),(x,16.5))
    box(0,.5,100,16,f"08   Top {k} distinct products per basket    →    shared evaluator",
        'Exact product matches    /    nDCG@10    /    Recall@20    /    Hit rate@20    /    Catalog coverage@20',INK,'#E7EEF4')
    note(fig,'One additional hybrid reserves a discovery slot. Target products enter the evaluation only after ranking.')
    return fig

def comparison(d,discovery=False):
    test=d['test']
    checks=d['checks']
    opts=d['plan']['bootstrap']
    rep,new=checks['repeat']['baskets'],checks['new_to_user']['baskets']
    if discovery:
        fig=frame(4,9.5,'Test set   /   Recall@20 averaged over baskets containing at least one target of the stated type.')
        cols=[('repeat_recall_at_20',f'Repeat targets  ·  {rep:,} baskets',.55,TEAL),
              ('new_to_user_recall_at_20',f'First purchases  ·  {new:,} baskets',.05,BLUE)]
    else:
        fig=frame(2,9.5,f"Test set   /   {checks['eligible_baskets']:,} eligible baskets   /   {checks['eligible_customers']:,} customers   /   Seed {d['plan']['seed']}")
        cols=[(N,'nDCG@10',.32,BLUE),(R,'Recall@20',.32,TEAL)]
    n=len(test)
    pos=np.arange(n)[::-1]
    for j,(field,title,limit,tone) in enumerate(cols):
        ax=fig.add_axes([.227+.382*j,.154,.303,.618])
        ax.set(xlim=(0,limit),ylim=(-.55,n-.45))
        ax.set_title(title,pad=14,fontsize=14)
        ax.set_yticks(pos,labels=[LABEL[k] for k in test.index] if j==0 else ['']*n)
        ax.tick_params(axis='y',pad=12)
        ax.tick_params(axis='x',pad=8)
        ax.set_xticks(np.arange(6)*(.1 if j==0 else .01) if discovery else [0,.1,.2,.3])
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0) if discovery else FormatStrFormatter('%.1f'))
        ax.set_xlabel('Mean recall (%)' if discovery else 'Mean score (0–1)',labelpad=8)
        ax.grid(axis='x',color=GRID)
        for row,(name,r) in zip(pos,test.iterrows()):
            v=r[field]
            if name in ('semantic','history_semantic'):
                ax.axhspan(row-.47,row+.47,color='#EAF2F8',zorder=-3)
            if discovery:
                ax.barh(row,v,height=.46,color=tone)
            else:
                lo,hi=r[field+'_low'],r[field+'_high']
                ax.plot([lo,hi],[row,row],lw=2,color=tone,marker='|',ms=9,mew=1.5)
                ax.scatter([v],[row],s=48,facecolor=tone,edgecolor='white',linewidth=.65,zorder=4)
            ax.text(1.17,row,f'{v:.2%}' if discovery else f'{v:.4f}',transform=ax.get_yaxis_transform(),
                    va='center',ha='right',fontsize=12,weight='bold' if name in ('semantic','history_semantic') else 'normal')
        ax.axhline(n-len(d['plan']['main'])-.5,color='#879BAB',lw=1)
    if discovery:
        note(fig,'The two axes use different scales. A basket can count in both panels. Purchase status uses the full observed history.')
    else:
        note(fig,f"Bars show 95% intervals from {opts['replicates']:,} customer resamples. See T3b for paired differences. The line separates the six original methods.")
    return fig

def learning(d):
    curve=d['curve']
    full=curve[curve.history_limit==d['config']['history_baskets']]
    fig=frame(3,7.1,'Validation   /   Last 20 baskets   /   Outlined points mark each model’s best epoch. The first seed ends in a near tie.')
    axes=fig.subplots(1,3,sharey=True)
    fig.subplots_adjust(left=.09,right=.97,top=.705,bottom=.235,wspace=.13)
    for ax,seed in zip(axes,sorted(full.seed.unique()),strict=True):
        for name,label,color,marker,ls in MODELS:
            sub=full[(full.seed==seed)&(full.model==name)].sort_values('epoch')
            assert len(sub)==d['config']['epochs'] and sub.selected.sum()==1
            best=sub.loc[sub[N].idxmax()]
            assert best.selected
            ax.plot(sub.epoch,sub[N],color=color,marker=marker,lw=2.5,ls=ls,
                    ms=11 if name=='sasrec' else 7,label=label)
            ax.scatter([best.epoch],[best[N]],s=250 if name=='sasrec' else 140,
                       edgecolor=color,facecolor='none',lw=1.3)
        ax.set_xticks(sub.epoch)
        ax.set_xlim(.75,sub.epoch.max()+.3)
        ax.set_title(f'Seed {seed}',pad=10)
        ax.set_xlabel('Training epoch',labelpad=7)
        ax.grid(axis='y',color=GRID)
        ax.set_ylim(.06,.185)
        ax.set_yticks(np.arange(.06,.181,.03))
    axes[0].set_ylabel('Validation nDCG@10 (0–1)',labelpad=7)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(.5,.026))
    return fig

def history(d):
    df=d['a2']
    fig=frame(5,6.9,f"Validation   /   Seed {df.seed.iloc[0]}   /   Change in score when training and predicting with five baskets instead of twenty.")
    axes=fig.subplots(1,2)
    fig.subplots_adjust(left=.26,right=.967,bottom=.235,top=.71,wspace=.155)
    labels=[]
    for i,(ax,m) in enumerate(zip(axes,[N,R])):
        sub=df[df.metric==m].reset_index(drop=True)
        ax.axvline(0,color=INK,lw=1.3)
        ax.grid(axis='x',color=GRID)
        ax.set_title('nDCG@10' if i==0 else 'Recall@20',pad=12)
        ax.set_xlabel('Score difference (5 − 20)',labelpad=10)
        ax.set(xlim=(-.012,.019),ylim=(-.65,len(sub)-.28))
        ax.set_xticks([-.01,0,.01])
        for j,r in enumerate(sub.itertuples()):
            y=len(sub)-1-j
            c,model=(TEAL,'SASRec') if r.model=='sasrec' else (BLUE,'Semantic ID')
            if i==0:
                group={'all':'all','gt5':'>5 prior','le5':'≤5 prior'}[r.group]
                labels.append(f'{model}  ·  {group} ({r.baskets:,})')
            ax.plot([r.low,r.high],[y,y],color=c,lw=2.5,solid_capstyle='round')
            ax.plot(r.delta,y,'o',ms=9,color=c,mec='white')
            ax.text(r.delta,y+.235,f'{r.delta:+.4f}',ha='center',fontsize=12,color=c,weight='bold')
        ax.axhline(2.5,color=GRID)
        ax.set_yticks(range(len(sub)-1,-1,-1),labels=labels if i==0 else ['']*len(sub))
    note(fig,'Lines show paired 95% customer bootstrap intervals. Group sizes count baskets. Both models retain the same positional capacity.')
    return fig

def prefixes(d):
    data=d['misses']
    fig=frame(6,6.6,'Both lists use the original semantic codebook. Only in-catalog target occurrences missed by both models count.')
    axes=fig.subplots(1,2,sharey=True)
    fig.subplots_adjust(left=.105,right=.97,bottom=.276,top=.685,wspace=.14)
    for ax,split in zip(axes,['validation','test']):
        sub=data[data.split==split].set_index('method')
        assert sub.common_exact_misses.nunique()==1
        ax.set_title(f"{split.title()}  ·  {sub.common_exact_misses.iloc[0]:,} shared misses",pad=12,fontsize=14)
        for i,(name,lab,c,_,_) in enumerate(MODELS[1:]):
            row=sub.loc[name]
            v=[row.first_token_rate,row.two_token_rate]
            x=np.arange(2)+(i-.5)*.35
            ax.bar(x,v,width=.32,color=c,label=lab)
            for a,b in zip(x,v):
                ax.text(a,b+.021,f'{b:.2%}',ha='center',weight='bold',size=12)
        ax.set_ylim(0,.75)
        ax.set_yticks([0,.2,.4,.6])
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis='y',color=GRID)
        ax.set_xticks([0,1],labels=['First token','First two tokens'])
        ax.tick_params(axis='x',pad=10)
    axes[0].set_ylabel('Misses with a matching prefix (%)',labelpad=8)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,.092))
    note(fig,'A prefix match means at least one top-20 product shares that prefix. It earns no credit for an exact purchase hit.')
    return fig

def review(d):
    pairs=d['pairs']
    t=d['test']
    def gap(a,b):
        rec=pairs[(pairs.method==a)&(pairs.reference==b)&(pairs.metric==N)].iloc[0]
        return f'{rec.delta:+.5f} [{rec.ci_lower:+.5f}, {rec.ci_upper:+.5f}]'
    s=t.loc['semantic']
    h=t.loc['history_semantic']
    gains=d['seeds'].query("method=='semantic_minus_permuted' and metric=='ndcg_at_10'").iloc[0]
    hist=d['a2'].query("group=='all' and metric=='ndcg_at_10'").set_index('model')
    out=['# Next basket recommendation team review',
        'Start with **F2** for the test results and **F4** for the trade-off between repeats and discovery. [Download all six figures as one PDF](figures/NextBasket_figures.pdf).',
        '## Questions for reviewers',
        'Use [key findings](key_findings.md) for the claims the report may make.',
        f"**RQ1 · Does the code assignment help?** On test, semantic minus permuted nDCG@10 was **{gap('semantic','permuted')}** with beam search. With the same history formula it was **{gap('history_semantic','history_permuted')}**. The latter interval includes zero. Check the paired intervals in [T3b](tables/T3b_contrasts.md) before attributing the hybrid score to semantic coding.",
        f"**RQ2 · Which purchases are recovered?** The hybrid retrieved {h.repeat_recall_at_20:.2%} of repeat targets and {h.new_to_user_recall_at_20:.2%} of new targets on average per eligible basket of each type. The semantic beam model retrieved {s.repeat_recall_at_20:.2%} and {s.new_to_user_recall_at_20:.2%}. Check the two axis scales in F4 and the different denominators in [the diagnostics](analysis/methods.csv).",
        f"**Validation checks.** Across training seeds, the mean nDCG@10 gain of semantic over permuted IDs was {gains['mean']:+.5f} (sample SD {gains.sample_sd:.5f}). The codes and permutation were fixed. At seed {d['plan']['seed']}, shortening the input from 20 to five baskets changed SASRec by {hist.loc['sasrec','delta']:+.5f} and the semantic generator by {hist.loc['semantic','delta']:+.5f}. The latter interval spans zero. See [T4a](tables/T4a_windows.md) and [T4c](tables/T4c_seeds.md).",
        '### Review checklist',
        '- [ ] Match F1 to the code map below. Check the distinction between beam search, exact scores and history weighting.\n'
        '- [ ] Check [validation examples](analysis/cases.csv) V01, V05 and V08 using saved rankings in the [demo](../../README.md). Reviewed comments for each case are in [case_comments.csv](analysis/case_comments.csv).\n'
        '- [ ] Check the uncertainty labels in T3 and the history subgroups in T4. Only the original seed was tested on the held-out split.\n'
        '- [ ] Check F4 at presentation size. The panels use different scales. F6 measures prefix overlap among common misses. Only exact matches count toward recall.',
        '## Figures']
    sources=['[Code map](#method-code-map) and [T1](tables/T1a_splits.md)',
             '[T3a](tables/T3a_test.md) and [T3b](tables/T3b_contrasts.md)',
             '[Epoch records](../../supplement/tables/learning_curves.csv)',
             '[Method diagnostics](analysis/methods.csv)',
             '[T4a](tables/T4a_windows.md)','[Common misses](analysis/common_misses.csv)']
    for i in [1,3,0,2,4,5]:
        f=NAMES[i]
        out += [f'### F{i+1} · {TITLES[i]}',f'[PDF](figures/{f}.pdf) · [300 dpi PNG](figures/{f}.png) · {sources[i]}',
                f'![{TITLES[i]}](figures/{f}.png)']
    out += ['## Tables',md_table(['Table','Rows','Download'],
        [[f'[{title}](tables/{stem}.md)',length,f'[CSV](tables/{stem}.csv)'] for stem,title,length in LINKS]),
        '## Method code map',md_table(['Step','Implementation'],[[name,' · '.join(
            f'[{p}](../../scripts/{p})' for p in scripts.split())] for name,scripts in STEPS]),
        'The beam generator prunes invalid prefixes. The exact path evaluates all valid tuples. The history score uses the log of one plus decayed basket frequency and a weighted model log score. The popularity control replaces that log score with log training counts. The discovery variant protects the first ten positions.',
        '## Reproduction',
        'From NextBasket, use the demo environment with Matplotlib installed. The build only reads saved results and customer IDs for paired resampling. No neural inference or training is required.',
        '```text\npython -m pip install matplotlib==3.10.8\npython -B scripts/make_figures.py\npython -B -m unittest discover -s tests -p test_review.py\n```',
        'The build verifies the frozen protocol, the individual test files, every archived paired interval and the supplementary table digests. [Audit manifest](review_manifest.json) · [Validation experiments](../../supplement/README.md) · [Original test metrics](../final_evaluation/test_metrics.csv).']
    return '\n\n'.join(out)+'\n'

def main():
    if not __debug__:
        raise RuntimeError('Run without -O to retain archive checks')
    FIG.mkdir(exist_ok=True,parents=True)
    d=build()
    for _,paths in STEPS:
        for p in paths.split():
            name='scripts/'+p
            source(name,d['plan']['hashes'].get(name))
    for script in ['scripts/review_tables.py','scripts/make_figures.py']:
        source(script)
    figures=[]
    metadata={'CreationDate':None,'ModDate':None,'Title':'Next basket recommendation'}
    with PdfPages(FIG/'NextBasket_figures.pdf',metadata=metadata) as pdf:
        for tag,render in zip(NAMES,[method,comparison,learning,lambda x:comparison(x,True),history,prefixes],strict=True):
            fig=render(d)
            fig.canvas.draw()
            renderer=fig.canvas.get_renderer()
            for obj in fig.findobj(mpl.text.Text):
                if not obj.get_visible() or not obj.get_text().strip():continue
                assert obj.get_fontsize()>=12
                ext=obj.get_window_extent(renderer)
                if ext.width and ext.height and (ext.xmin< -1 or ext.ymin< -1 or ext.xmax>fig.bbox.width+1 or ext.ymax>fig.bbox.height+1):
                    raise ValueError(f'Outside {tag}: {obj.get_text()}')
            fig.savefig(FIG/(tag+'.png'),dpi=300)
            fig.savefig(FIG/(tag+'.pdf'),metadata=metadata)
            pdf.savefig(fig)
            figures.append(tag)
            plt.close(fig)
            print('Saved',tag)
    (OUTPUT/'README.md').write_text(review(d),encoding='utf8',newline='\n')
    files=[OUTPUT/'README.md',FIG/'NextBasket_figures.pdf']
    files.extend(FIG/(name+ext) for name in figures for ext in ('.png','.pdf'))
    files.extend(OUTPUT/'tables'/(name+ext) for name,_,_ in LINKS for ext in ('.md','.csv'))
    manifest=dict(test_methods=len(d['test']),paired_intervals_checked=len(d['pairs']),bootstrap=d['plan']['bootstrap'],
                  figures=figures,table_rows={k:n for k,_,n in LINKS},source_sha256=SOURCES,
                  output_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files})
    (OUTPUT/'review_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n',encoding='utf8',newline='\n')

if __name__=='__main__':
    main()
