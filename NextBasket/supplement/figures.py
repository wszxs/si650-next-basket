"""Create compact report figures in PNG and editable SVG, using validation data only."""
from measures import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,FormatStrFormatter
from matplotlib.lines import Line2D

DEST=HERE/'figures'
NAVY='#142E43'
TEAL='#00786F'
RUST='#B1441C'
GRAY='#4F6678'
BLUE='#3867AB'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'axes.labelcolor':NAVY,'text.color':NAVY,'xtick.color':GRAY,'ytick.color':NAVY,
    'axes.titlecolor':NAVY,'axes.titleweight':'bold','xtick.major.size':0,'ytick.major.size':0,
    'svg.fonttype':'none','axes.axisbelow':True,'axes.grid':False,'figure.facecolor':'white'})

def finish(fig,name):
    DEST.mkdir(parents=True,exist_ok=True)
    for fmt in ('png','svg'):
        fig.savefig(DEST/(name+'.'+fmt),dpi=175)
    plt.close(fig)

def a2():
    df=pd.read_csv(OUT/'a2_5_minus_20.csv')
    fig,axes=plt.subplots(1,2,figsize=(10.3,4.45))
    fig.subplots_adjust(left=.236,right=.965,top=.73,bottom=.22,wspace=.20)
    fig.text(.032,.90,'What changes when the model sees five baskets instead of twenty?',weight='bold',fontsize=15)
    fig.text(.032,.825,'Validation  /  Seed 650  /  Difference in score, five minus twenty baskets',color=GRAY)
    keys=[(m,g) for m in ['sasrec','semantic'] for g in ['all','gt5']]
    for j,(ax,metric,title) in enumerate(zip(axes,ACCURACY[:2],['nDCG@10','Recall@20'])):
        ax.set_title(title,pad=9,fontsize=11)
        ax.axvline(0,color=NAVY,lw=.9)
        ax.grid(axis='x',color='#DFE7EC')
        ax.axhline(1.5,color='#D6DFE5',lw=.75)
        for i,(model,g) in enumerate(keys):
            r=df.query('metric==@metric and group==@g and model==@model').iloc[0]
            y=3-i
            c=TEAL if i<2 else RUST
            ax.plot([r.low,r.high],[y,y],lw=2.5,c=c,solid_capstyle='round')
            ax.plot(r.delta,y,marker='o',ms=8,mfc=c,mec='white',mew=.8)
            ax.text(r.delta,y+.23,f'{r.delta:+.4f}',color=c,ha='center',size=9,weight='bold')
        ax.set_xlim(-.0115,.018)
        ax.set_xticks([-.01,-.005,0,.005,.01,.015])
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        ax.tick_params(axis='x',labelsize=9)
        ax.set_ylim(-.52,3.62)
        ax.set_yticks([3,2,1,0],['SASRec   /   All','SASRec   /   >5 prior baskets','Semantic ID   /   All',
            'Semantic ID   /   >5 prior baskets'] if j==0 else ['']*4,fontsize=9)
    fig.text(.032,.079,'Lines show paired 95% bootstrap intervals over customers. All eligible baskets (3,566) include the longer-history subset (2,423).',size=9,color=GRAY)
    finish(fig,'a2_history')

def tradeoff():
    table=pd.concat([pd.read_csv(HERE/'stage1/summary.csv'),pd.read_csv(HERE/'stage1/fusion/summary.csv')]).set_index('method')
    labels={'repurchase':'Repurchase','repurchase_sasrec':'Repurchase + SASRec fill',
            'repurchase_semantic_beam50':'Repurchase + semantic fill','recent20_decay_popularity_tie':'Recency + popularity ties',
            'history_popularity':'History + popularity','history_permuted':'History + permuted ID',
            'history_semantic':'History + semantic ID','sasrec':'SASRec','permuted':'Permuted ID','semantic':'Semantic ID'}
    fig,axes=plt.subplots(1,2,figsize=(10.3,5.65))
    fig.subplots_adjust(left=.267,right=.972,top=.765,bottom=.15,wspace=.115)
    fig.text(.032,.911,'Repeat purchases and first purchases reward different rankings',fontsize=15,weight='bold')
    fig.text(.032,.849,'Validation  /  Seed 650  /  Each panel includes baskets with at least one target of the indicated type',color=GRAY)
    for j,(ax,metric,c,title,limit) in enumerate(zip(axes,['repeat_recall20','explore_recall20'],[TEAL,BLUE],
        ['Repeat Recall@20   ·   3,257 baskets','New-item Recall@20   ·   2,826 baskets'],[.65,.053])):
        ax.set_title(title,pad=10,fontsize=10.5)
        ax.set_xlim(0,limit)
        ax.set_ylim(-.6,len(labels)-.4)
        ax.grid(axis='x',color='#E5EBEF',lw=.8)
        ax.set_xticks(np.arange(0,6)*(.1 if not j else .01))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
        y=np.arange(len(labels))[::-1]
        ax.set_yticks(y,list(labels.values()) if j==0 else ['']*len(y),size=9.5)
        values=table.loc[list(labels),metric].to_numpy()
        ax.barh(y,values,height=.51,color=c)
        for yi,v in zip(y,values):
            ax.text(v+limit*.015,yi,f'{v:.2%}',va='center',size=8.8)
        for yi in [6.5,2.5]:
            ax.axhline(yi,color='#D6DFE5',lw=.7)
    fig.text(.032,.044,'Each panel uses its own scale. A basket can contribute to both panels. Purchase status uses all prior baskets.',color=GRAY,size=9)
    finish(fig,'rq2_recall')

def seeds():
    table=pd.read_csv(OUT/'a4_seeds.csv')
    fig,axes=plt.subplots(1,2,figsize=(10.3,4.65))
    fig.subplots_adjust(left=.115,right=.975,top=.70,bottom=.19,wspace=.235)
    fig.text(.032,.895,'Semantic and permuted IDs across three training seeds',weight='bold',fontsize=15)
    fig.text(.032,.825,'Validation  /  Last 20 baskets  /  Same codebook and permutation across runs',color=GRAY)
    lines=[('semantic','Semantic ID',TEAL,'o'),('permuted','Permuted ID',RUST,'s'),('sasrec','SASRec',BLUE,'^')]
    for j,(ax,metric,title) in enumerate(zip(axes,ACCURACY[:2],['nDCG@10','Recall@20'])):
        ax.set_title(title,pad=8,fontsize=11)
        ax.set_xticks([650,651,652])
        ax.set_xlim(649.78,652.3)
        ax.set_ylim(.08,.19)
        ax.set_yticks([.08,.10,.12,.14,.16,.18])
        ax.grid(axis='y',color='#DFE7EC')
        for i,(model,label,c,marker) in enumerate(lines):
            row=table.query('method==@model and metric==@metric').iloc[0]
            v=row[['seed650','seed651','seed652']].to_numpy(dtype=float)
            ax.plot(np.arange(650,653)+(i-1)*.055,v,marker=marker,ms=7,color=c,lw=1.6,label=label,mec='white',mew=.7)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.012),ncol=3,frameon=False)
    finish(fig,'a4_training_seeds')

def paths():
    from matplotlib.patches import FancyBboxPatch
    fig=plt.figure(figsize=(10.3,4.65))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis('off')
    ax.text(.032,.895,'Two ways to rank products with the same generator',weight='bold',fontsize=15)
    ax.text(.032,.806,'Validation  /  Seed 650  /  Semantic and permuted IDs use the same set of valid three-token codes',color=GRAY)
    def box(left,bottom,width,h,label,details,c,fill):
        ax.add_patch(FancyBboxPatch((left,bottom),width,h,boxstyle='round,pad=.004,rounding_size=.016',
                                    facecolor=fill,edgecolor='none'))
        ax.text(left+.016,bottom+h-.071,label,fontsize=11,weight='bold',color=c)
        ax.text(left+.016,bottom+h-.126,details,va='top',fontsize=9.5,linespacing=1.5)
    def arrow(a,b):
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color=GRAY,lw=1.5))
    box(.033,.275,.235,.305,'Basket encoder','Last 20 baskets\nMean pooling within baskets\nOrdered basket sequence',NAVY,'#EBF0F5')
    box(.337,.476,.314,.242,'A   /   Beam search','Keep up to 20 valid prefixes\nat each decoding step.',TEAL,'#E3F4F0')
    box(.337,.133,.314,.242,'B   /   Full catalog','Compute the joint log probability\nfor each of 4,226 products.',BLUE,'#E9F1FE')
    box(.715,.476,.252,.242,'Generator top 20','Rank by cumulative\nlog probability.',TEAL,'#E3F4F0')
    box(.715,.133,.252,.242,'History-aware top 20','Add the repeat score to\n0.1 × joint log probability.',BLUE,'#E9F1FE')
    arrow((.268,.477),(.336,.593))
    arrow((.268,.376),(.336,.251))
    for y in [.593,.251]:
        arrow((.652,y),(.714,y))
    ax.text(.032,.045,'The repeat score uses the last 20 baskets and equals log(1 + decayed frequency), with a decay factor of 0.9 per basket.',color=GRAY,fontsize=9)
    finish(fig,'ranking_paths')

if __name__=='__main__':
    paths()
    a2()
    tradeoff()
    if (OUT/'a4_seeds.csv').exists():
        seeds()
