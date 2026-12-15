"""Render the verified validation metrics. Requires matplotlib and the two exported CSVs."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

DEST = Path(__file__).resolve().parents[1] / 'reports/stage3/validation_training'
INK = '#172f4a'
STYLES = {
    'Basket SASRec': (INK, 'o', 'SASRec'),
    'RQ-KMeans ID generator': ('#00786e', 's', 'RQ-KMeans ID'),
    'Permuted ID generator': ('#bc5522', '^', 'Permuted ID'),
}


def rows(name):
    with (DEST / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def main():
    curve = rows('learning_curves.csv')
    metrics = rows('validation_metrics.csv')
    plt.rcParams.update({'font.size': 11, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK,
                         'svg.fonttype': 'none', 'svg.hashsalt': '650'})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={'width_ratios':[1.25, 1]})
    fig.subplots_adjust(left=.068, right=.976, bottom=.22, top=.72, wspace=.56)
    fig.text(.03,.915,'Next-basket recommendation on Online Retail II', fontsize=18, weight='bold')
    n = int(metrics[0]['eligible_baskets'])
    fig.text(.03,.847,f'Validation   /   {n:,} eligible baskets   /   nDCG@10   /   Single seed 650')
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
    left.set_title('A   Validation score by epoch', loc='left', fontsize=13, weight='bold', pad=14)
    left.grid(axis='y', color='#dce4eb', lw=.8)
    for name, (color, marker, label) in STYLES.items():
        points = [p for p in curve if p['method']==name]
        xs = [int(p['epoch']) for p in points]
        ys = [float(p['ndcg_at_10']) for p in points]
        left.plot(xs, ys, marker=marker, lw=2, color=color, ms=7 if marker=='o' else 6,
                  markerfacecolor='white' if marker=='o' else color, markeredgewidth=1.5,
                  label=label, linestyle='--' if marker=='^' else '-')
    left.set_xticks(xs)
    left.set_xlabel('Training epoch', color=INK, labelpad=7)
    left.yaxis.set_major_locator(MaxNLocator(nbins=5))
    left.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    left.margins(y=.13)
    left.legend(loc='lower center', bbox_to_anchor=(.5,-.41), frameon=False, ncol=3,
                handlelength=1.6, handletextpad=.5, columnspacing=1.3, fontsize=10)
    right.set_title('B   Validation scores', loc='left', fontsize=13, weight='bold', pad=14)
    right.grid(axis='x', color='#dce4eb', lw=.8)
    metrics.sort(key=lambda x: float(x['ndcg_at_10']))
    names = [m['method'] for m in metrics]
    vals = [float(m['ndcg_at_10']) for m in metrics]
    colors = [STYLES[k][0] if k in STYLES else '#879bb0' for k in names]
    labels = [STYLES[k][2] if k in STYLES else k.split(' (')[0] for k in names]
    bars = right.barh(range(len(names)), vals, height=.6, color=colors)
    right.set_yticks(range(len(names)), labels)
    right.set_xlim(0, max(vals)*1.24)
    right.bar_label(bars, fmt='%.4f', padding=4, fontsize=10)
    fig.text(.557,.071,'Neural models use their best validation epoch.\nRepurchase uses all prior baskets.', fontsize=10)
    fig.savefig(DEST/'validation.png', dpi=200)
    fig.savefig(DEST/'validation.svg', metadata={'Date':None})
    plt.close(fig)


if __name__ == '__main__':
    main()
