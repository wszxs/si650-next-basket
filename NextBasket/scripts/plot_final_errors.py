"""English-language figures for Online Retail II error analysis."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

DEST=Path(__file__).resolve().parents[1]/'reports/error_analysis'
INK,TEAL,GRAY,ORANGE,BLUE='#172f4a','#00786e','#758ba3','#b84d20','#3267a1'
NAMES={'repurchase':'Repurchase','sasrec':'Basket SASRec','permuted':'Permuted ID',
       'semantic':'Semantic ID','history_semantic':'Hybrid','discovery':'Hybrid + 1 slot'}
COLORS=[GRAY,GRAY,GRAY,TEAL,INK,ORANGE]


def export(fig,name):
    fig.savefig(DEST/(name+'.svg'),metadata={'Date':None})
    fig.savefig(DEST/(name+'.png'),dpi=170)
    plt.close(fig)


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#d9e3ea',lw=.8)


def plot_groups():
    df=pd.read_csv(DEST/'repeat_discovery.csv').set_index('method').loc[list(NAMES)]
    fig,panels=plt.subplots(1,2,figsize=(12,5.4))
    fig.subplots_adjust(left=.16,right=.976,top=.71,bottom=.19,wspace=.16)
    fig.text(.025,.91,'Which products does each model find?',fontsize=18,weight='bold')
    fig.text(.025,.833,'Online Retail II   /   Held-out test period   /   Mean Recall@20 by purchase history')
    for j,(ax,key,title,n,limits) in enumerate(zip(panels,['repeat','new_to_user'],
            ['A    Previously purchased','B    New to the customer'],['with_repeat','with_new'],[.63,.048])):
        style(ax)
        vals=df[key+'_recall_at_20']
        count=int(df.iloc[0][n])
        ax.set_title(f'{title}   ·   {count:,} baskets',fontsize=12.5,weight='bold',loc='left',pad=13)
        bars=ax.barh(range(len(vals)),vals,color=COLORS,height=.56)
        ax.set_yticks(range(len(vals)),list(NAMES.values()) if not j else ['']*len(vals))
        ax.set_xticks([0,.1,.2,.3,.4,.5,.6] if not j else [0,.01,.02,.03,.04])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
        ax.set_xlim(0,limits)
        ax.invert_yaxis()
        ax.bar_label(bars,labels=[f'{x:.2%}' for x in vals],fontsize=10,padding=4)
    fig.text(.025,.035,'Scales differ. Each panel averages only baskets with a target in that group. Mixed baskets contribute to both panels.',fontsize=10)
    export(fig,'repeat_discovery')


def plot_errors():
    part=pd.read_csv(DEST/'subgroups.csv')
    comp=part[part.dimension=='composition'].set_index(['method','level'])
    levels=['repeat_only','mixed','new_only']
    desc=['Only repeats','Mixed','Only new items']
    hybrid=comp.loc['history_semantic'].loc[levels]
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.3),gridspec_kw={'width_ratios':[1.3,1]})
    fig.subplots_adjust(left=.05,right=.974,top=.73,bottom=.257,wspace=.32)
    fig.text(.025,.91,'Where does the hybrid miss the entire basket?',fontsize=18,weight='bold')
    fig.text(.025,.835,'Online Retail II   /   All 6,198 eligible test baskets   /   A miss means zero matching products in the top 20')
    for ax in (a,b):
        style(ax)
        ax.grid(False,axis='x')
        ax.grid(axis='y',color='#d9e3ea',lw=.8)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
        ax.set_ylim(0,1.10)
        ax.set_yticks([0,.25,.5,.75,1])
    a.set_title('A   Miss rate within each basket type',fontsize=12.5,weight='bold',loc='left',pad=10)
    for j,(m,color) in enumerate([('semantic',TEAL),('history_semantic',INK)]):
        d=comp.loc[m].loc[levels]
        v=d.zero_hits/d.baskets
        bars=a.bar([i+(j-.5)*.36 for i in range(3)],v,width=.33,color=color,label=NAMES[m])
        a.bar_label(bars,labels=[f'{x:.1%}' for x in v],fontsize=10,padding=4)
    a.set_xticks(range(3),[f'{x}\n(n = {int(y):,})' for x,y in zip(desc,hybrid.baskets)])
    a.legend(loc='lower center',bbox_to_anchor=(.5,-.42),ncol=2,frameon=False,fontsize=10)
    b.set_title('B   Share of new-only baskets',fontsize=12.5,weight='bold',loc='left',pad=10)
    totals=[int(hybrid.baskets.sum()),int(hybrid.zero_hits.sum())]
    counts=[int(hybrid.baskets.iloc[2]),int(hybrid.zero_hits.iloc[2])]
    bars=b.bar([0,1],[x/y for x,y in zip(counts,totals)],width=.53,color=[GRAY,ORANGE])
    b.set_xticks([0,1],['All baskets','Hybrid misses'])
    b.bar_label(bars,labels=[f'{x/y:.1%}\n{x:,} / {y:,}' for x,y in zip(counts,totals)],padding=5,fontsize=11)
    fig.text(.025,.035,'Basket types use the actual in-catalog targets and all prior observations. They are available only for retrospective analysis.',fontsize=10)
    export(fig,'failure_modes')


if __name__=='__main__':
    plt.rcParams.update({'font.size':11,'text.color':INK,'xtick.color':INK,'ytick.color':INK,
                         'svg.fonttype':'none','svg.hashsalt':'650'})
    plot_groups()
    plot_errors()
