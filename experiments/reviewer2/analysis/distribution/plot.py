"""Export separate vector PDF and 400-dpi PNG panels for Figures S8 and S10."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np

from analyze import HERE, SPECIES, COHORTS, read

INK = '#243443'
COLORS = ['#24577A', '#248578', '#C06A28']
COHORTS_SHORT = ['Original test', 'Chromosome test', 'External']
SYMBOLS = ['o', 's', '^']
ZERO = '#788895'
GRID = '#E2E9ED'

plt.rcParams.update({
    'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
    'font.family': 'sans-serif', 'font.size': 10, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'text.color': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK,
    'axes.edgecolor': INK, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'axes.labelpad': 5, 'xtick.major.width': .8,
    'ytick.major.width': .8, 'legend.frameon': False, 'legend.fontsize': 9,
    'legend.handlelength': 1.6, 'legend.columnspacing': 1.2, 'legend.handletextpad': .45,
    'axes.axisbelow': True, 'grid.color': GRID, 'grid.linewidth': .65,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
})


def output(fig, folder, panel):
    target = folder / panel.split('_')[0][:-1] / panel
    target.mkdir(exist_ok=True, parents=True)
    for ext in ['pdf', 'png']:
        kw = dict(metadata={'CreationDate': None, 'ModDate': None}) if ext == 'pdf' else {}
        fig.savefig(target/(panel+'.'+ext), dpi=400, **kw)
    plt.close(fig)


def legend(fig, items, ncol, loc=(.53, .994), **kwargs):
    fig.legend(handles=items, ncol=ncol, loc='upper center', bbox_to_anchor=loc,
               borderaxespad=.05, **kwargs)


def forest(w=5.9, h=3.6, right=.972):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.subplots_adjust(left=1.17/w, right=right, bottom=.164, top=.865)
    ax.set_yticks(range(5), SPECIES, fontstyle='italic')
    ax.set_ylim(4.53, -.53)
    ax.tick_params(axis='y', length=0, pad=7)
    ax.spines.left.set_visible(False)
    ax.grid(axis='x')
    for j in range(4):
        ax.axhline(j+.5, lw=.55, color=GRID, zorder=-1)
    return fig, ax


def gc_means(contrasts, out):
    fig, ax = forest()
    # Position within each pair encodes cohort. Open vs filled encodes class.
    for i, name in enumerate(SPECIES):
        for j, row in enumerate([0, 2]):
            x = contrasts[name, COHORTS[row]]
            y = i + (j-.5)*.34
            color = COLORS[row]
            ori, ctrl = float(x['positive_gc_pct']), float(x['control_gc_pct'])
            ax.plot([ori, ctrl], [y, y], lw=1.6, color=color, zorder=2)
            ax.scatter(ctrl, y, edgecolors=color, facecolors='white', linewidths=1.25,
                       marker='o', s=36, zorder=3)
            ax.scatter(ori, y, edgecolors='white', facecolors=color, linewidths=.55,
                       marker='o', s=31, zorder=4)
    ax.set_xlim(26.9, 42.8)
    ax.set_xticks(np.arange(28, 43, 2))
    ax.set_xlabel('Mean whole-window GC (%)')
    items = [Line2D([], [], color=COLORS[k], lw=2.3, label=COHORTS_SHORT[k]) for k in [0, 2]]
    items += [Line2D([], [], lw=0, color=INK, marker='o', ms=5.5, markerfacecolor=mfc,
                     label=lbl) for mfc, lbl in [(INK, 'ORI'), ('white', 'Control')]]
    legend(fig, items, 4, loc=(.53, .973))
    output(fig, out, 'S8a')


def gc_difference(contrasts, out):
    fig, ax = forest()
    for i, name in enumerate(SPECIES):
        for j, cohort in enumerate(COHORTS):
            x = contrasts[name, cohort]
            y = i + (j-1)*.25
            a, l, h = [float(x[k]) for k in ('difference_pp', 'lo_pp', 'hi_pp')]
            ax.plot([l, h], [y, y], color=COLORS[j], lw=1.25, zorder=2)
            ax.scatter(a, y, marker=SYMBOLS[j], facecolors=COLORS[j], edgecolors='white',
                       s=27, linewidths=.45, zorder=3)
    ax.axvline(0, color=ZERO, lw=1.05, ls='--', zorder=1)
    ax.set_xlabel('Mean GC difference, ORI − control (percentage points)')
    ax.xaxis.set_major_locator(MultipleLocator(2))
    items = [Line2D([], [], lw=1.25, color=COLORS[j], marker=SYMBOLS[j],
                    ms=5, label=lbl) for j, lbl in enumerate(COHORTS_SHORT)]
    legend(fig, items, 3, loc=(.53, .973))
    output(fig, out, 'S8b')


def ecdf(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(5.9,3.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.11, bottom=.175, right=.977, top=.793, wspace=.1)
    for i, ax in enumerate(axes):
        ax.set_xlim(15, 55)
        ax.set_ylim(-.03, 1.04)
        ax.grid(axis='y')
        ax.set_xticks([20,30,40,50])
        ax.set_yticks(np.linspace(0,1,6))
        if i == 0:
            ax.set_ylabel('Cumulative fraction')
        ax.set_title('Annotated ORIs' if i == 0 else 'Controls', fontsize=10, fontweight='bold', pad=6)
        for j, cohort in enumerate(COHORTS):
            x = sorted(float(t['gc'])*100 for t in rows if t['species']=='S. pombe' and
                       t['cohort']==cohort and int(t['label'])==1-i)
            assert x and min(x)>15 and max(x)<55
            ax.step([15]+x+[55], np.r_[np.linspace(0,1,len(x)+1),1], where='post',
                    lw=[1.5,1.4,1.6][j], alpha=.94, color=COLORS[j],
                    linestyle=['-', (0, (3, 1.4)), '-'][j])
    items = [Line2D([], [], lw=1.5, color=COLORS[j], label=lbl,
                    linestyle=['-', (0, (3, 1.4)), '-'][j]) for j,lbl in enumerate(COHORTS_SHORT)]
    legend(fig, items, 3, loc=(.53,.984))
    fig.text(.54,.035, r'Whole-window GC in $\it{S.\ pombe}$ (%)', ha='center')
    output(fig, out, 'S8c')


def precision_recall(metrics, curves, out):
    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(8.4,5.3))
    fig.subplots_adjust(left=.09, right=.978, bottom=.117, top=.922, wspace=.115, hspace=.35)
    for i, name in enumerate(SPECIES):
        ax = axes.flat[i]
        ax.set_xlim(-.015,1.02)
        ax.set_ylim(-.03,1.03)
        ax.set_xticks([0,.25,.5,.75,1], ['0','.25','.50','.75','1'])
        ax.set_yticks([0,.25,.5,.75,1], ['0','.25','.50','.75','1'])
        ax.tick_params(labelsize=9)
        ax.grid(axis='x')
        ax.set_title(name, fontsize=11.5, fontstyle='italic', pad=7)
        for j, cohort in enumerate(COHORTS):
            row = metrics[name,cohort]
            prevalence = float(row['positive_pct']) / 100
            data = [t for t in curves if t['species']==name and t['cohort']==cohort]
            rec = [0.] + [float(t['recall']) for t in data]
            pre = [1.] + [float(t['precision']) for t in data]
            ax.axhline(prevalence, color=COLORS[j], lw=1, linestyle=(j*3,(3,3)), alpha=.84)
            ax.step(rec, pre, where='pre', color=COLORS[j], lw=1.35, alpha=.93)
        if i==2:
            ax.tick_params(labelbottom=True)
    ax = axes.flat[5]
    ax.axis('off')
    items = [Line2D([], [], lw=1.8, color=COLORS[j], label=label)
             for j,label in enumerate(COHORTS_SHORT)]
    items += [Line2D([], [], color=ZERO, ls='--', lw=1.2, label='Positive fraction')]
    ax.legend(handles=items, loc='upper left', fontsize=10.0, borderaxespad=.0,
              bbox_to_anchor=(.05,.99), labelspacing=.65)
    ax.text(.10, .26, 'Dashed lines show each\ncohort’s positive fraction\nin the same colour.',
            va='top', fontsize=9, color='#516676', transform=ax.transAxes)
    fig.text(.024, .52, 'Precision', rotation=90, va='center', fontsize=11)
    fig.text(.53, .034, 'Recall', ha='center', fontsize=11)
    output(fig, out, 'S10a')


def enrichment(top, out):
    fig, ax = forest(6.4,3.8,right=.802)
    colors = ['#24577A', '#C06A28']
    ax.axvline(1, ls='--', lw=1, color=ZERO)
    for i, name in enumerate(SPECIES):
        for j, pct in enumerate([5,10]):
            x = next(d for d in top if d['species']==name and d['cohort']=='External' and
                     int(d['target_pct'])==pct)
            value=float(x['enrichment'])
            y = i + (j-.5)*.38
            if x['ef_lo'] and x['ef_hi']:
                lo, hi = float(x['ef_lo']), float(x['ef_hi'])
                ax.plot([lo,hi],[y,y],color=colors[j],lw=1.6,zorder=2)
            ax.scatter(value, y, color=colors[j], marker=SYMBOLS[j],
                       edgecolors='white', s=33, linewidths=.5,zorder=3)
            ax.text(1.135,y, f"{x['hits']} / {x['selected']}", ha='center', va='center',
                    color=colors[j], transform=ax.get_yaxis_transform(), fontsize=9)
    ax.text(1.135, 1.04, 'ORIs / selected', ha='center', va='bottom',
            fontsize=9, fontweight='bold', transform=ax.transAxes)
    ax.set_xlim(-.55,20.5)
    ax.set_xticks([0,5,10,15,20])
    ax.set_xlabel('Enrichment over the external positive fraction (fold)')
    items = [Line2D([],[],lw=1.5,color=colors[j], marker=SYMBOLS[j], ms=5,
                    label=f'Top {pct}%') for j,pct in enumerate([5,10])]
    items += [Line2D([], [], lw=1, color=ZERO, ls='--', label='No enrichment')]
    legend(fig, items, 3,loc=(.46,.985))
    output(fig, out, 'S10b')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE/'data')
    parser.add_argument('--results', type=Path, default=HERE/'results')
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    def by_group(filename):
        return {(d['species'],d['cohort']):d for d in read(a.results/filename)}

    stats = by_group('class_contrasts.csv')
    gc_means(stats, a.output)
    gc_difference(stats, a.output)
    ecdf(read(a.data/'window_summary.csv'), a.output)
    precision_recall(by_group('ranking_summary.csv'), read(a.results/'pr_curves.csv'), a.output)
    enrichment(read(a.results/'top_ranked.csv'), a.output)


if __name__ == '__main__':
    main()
