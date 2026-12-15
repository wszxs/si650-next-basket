"""Create the two-panel test figure directly from verified CSV exports."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter

DEST = Path(__file__).resolve().parents[1]/'reports/final_evaluation'
INK, TEAL, GRAY, ORANGE = '#152c43','#00786e','#8296aa','#b94e22'


def records(name):
    with (DEST/name).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def main():
    data = {r['method']:r for r in records('test_metrics.csv')}
    gap = {(r['method'],r['reference']):r for r in records('paired_differences.csv')
           if r['metric']=='ndcg_at_10'}
    plt.rcParams.update({'font.size':11,'text.color':INK,'xtick.color':INK,'ytick.color':INK,
                         'svg.fonttype':'none','svg.hashsalt':'650'})
    fig,(left,right) = plt.subplots(1,2,figsize=(13.5,5.9),gridspec_kw={'width_ratios':[1.18,1]})
    fig.subplots_adjust(left=.154,right=.971,top=.74,bottom=.215,wspace=.58)
    fig.text(.024,.915,'Next-basket ranking on the held-out test period',fontsize=18,weight='bold')
    n = int(data['semantic']['eligible_baskets'])
    fig.text(.024,.846,f'Online Retail II   /   September–December 2011   /   {n:,} eligible baskets   /   nDCG@10')
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#dce4eb',lw=.8)
    left.set_title('A   Six original methods',loc='left',fontsize=13,weight='bold',pad=15)
    methods = [('repurchase','Repurchase',INK),('semantic','Semantic ID',TEAL),('sasrec','Basket SASRec',GRAY),
               ('permuted','Permuted ID',ORANGE),('popularity','Popularity',GRAY),('uniform','Uniform random',GRAY)]
    vals = [float(data[k]['ndcg_at_10']) for k,_,_ in methods]
    bars = left.barh(range(len(vals)),vals,height=.58,color=[v[2] for v in methods])
    left.set_yticks(range(len(vals)),[v[1] for v in methods])
    left.set_xlim(0,.302)
    left.set_xticks([0,.05,.1,.15,.2,.25,.30])
    left.invert_yaxis()
    left.bar_label(bars,fmt='%.4f',padding=4,fontsize=10)
    right.set_title('B   Added value of semantic IDs',loc='left',fontsize=13,weight='bold',pad=15)
    right.axvline(0,color=INK,lw=1.2)
    pairs = [('semantic','permuted'),('exact_semantic','exact_permuted'),('history_semantic','history_permuted')]
    for j,pair in enumerate(pairs):
        lo,mid,hi = [float(gap[pair][k]) for k in ('ci_lower','delta','ci_upper')]
        color = TEAL if lo>0 else INK
        right.errorbar(mid,j,xerr=[[mid-lo],[hi-mid]],fmt='o',ms=7,capsize=5,color=color,lw=2.2)
        right.text(mid,j+.205,f'{mid:+.4f}',ha='center',va='center',color=color,weight='bold',
                   bbox=dict(facecolor='white',edgecolor='none',pad=1))
    right.set_yticks(range(3),['Beam search','Full catalog','Full catalog\n+ repeat scores'])
    right.set_xlim(-.009,.061)
    right.set_ylim(2.55,-.42)
    right.set_xticks([0,.015,.030,.045,.060])
    right.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    left.set_xlabel('Mean nDCG@10',labelpad=10,color=INK)
    right.set_xlabel('Semantic ID minus permuted ID',labelpad=10,color=INK)
    fig.text(.024,.035,'Panel B compares matched generators. Bars show 95% paired bootstrap intervals from 5,000 customer resamples with fixed checkpoints.',fontsize=10)
    fig.savefig(DEST/'test_results.png',dpi=160)
    fig.savefig(DEST/'test_results.svg',metadata={'Date':None})
    plt.close(fig)


if __name__=='__main__':
    main()
