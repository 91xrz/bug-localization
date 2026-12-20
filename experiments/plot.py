"""Generate paper figures from the public sensitivity, query and timing tables."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = '#162b42', '#4b6177', '#dfe7ec'
BLUE, TEAL, GOLD = '#3168a3', '#037c74', '#ce7825'
plt.rcParams.update({'font.size':10, 'text.color':INK, 'axes.labelcolor':MUTED,
                     'xtick.color':MUTED, 'ytick.color':MUTED, 'svg.hashsalt':'HyRER-E5',
                     'svg.fonttype':'none', 'pdf.fonttype':42, 'font.family':'DejaVu Sans'})


def table(name):
    folder = 'rq3' if name.startswith('sensitivity') else 'rq2' if name.startswith('query') else 'rq5'
    with (ROOT / 'results' / folder / (name+'.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def frame(ax, grid='y'):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, linewidth=.8)


def save(fig, name, output):
    svg = output / (name + '.svg')
    fig.savefig(svg, metadata={'Date': None})
    # Matplotlib leaves trailing spaces inside multiline path coordinates.
    lines = svg.read_text(encoding='utf-8').splitlines()
    svg.write_text(''.join(line.rstrip() + '\n' for line in lines), encoding='utf-8')
    fig.savefig(output / (name+'.pdf'), metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(output / (name+'.png'), dpi=130)
    plt.close(fig)


def sensitivity(output):
    cfg = json.loads((ROOT / 'experiments/sensitivity/distillation.json').read_bytes())
    points = {r['setting']:r for r in table('sensitivity')}
    intervals = {r['contrast'].removesuffix('-reference'):r for r in table('sensitivity-paired')}
    fig, axes = plt.subplots(1,4,figsize=(12.5,3.65), sharey=True, width_ratios=[4,4,4,5])
    fig.subplots_adjust(left=.078, right=.98, bottom=.23, top=.76, wspace=.08)
    titles = ['Learning rate', 'LoRA rank', 'Distillation weight η', 'Epoch']
    for ax,(axis, ticks),title in zip(axes, cfg['axes'].items(), titles, strict=True):
        names = ['reference' if t==cfg['reference'][axis] else f'{axis}_{t}' for t in ticks]
        x = np.arange(len(ticks))
        frame(ax)
        ax.axhline(0, color=INK, lw=.9, ls=(0,(3,3)))
        ax.set_xlim(-.55, len(ticks)-.45)
        ax.set_title(title, loc='center', weight='bold', fontsize=11, pad=12)
        labels = ['1e−5','2e−5','5e−5','1e−4'] if axis=='lr' else list(map(str,ticks))
        ax.set_xticks(x, labels, fontsize=9)
        ax.get_xticklabels()[names.index('reference')].set_color(TEAL)
        ax.get_xticklabels()[names.index('reference')].set_weight('bold')
        for seed,offset,marker,color in zip(cfg['seeds'],[-.13,.13],['^','s'],[BLUE,GOLD], strict=True):
            k = f'MAP_{seed}'
            y = [(float(points[n][k])-float(points['reference'][k]))*100 for n in names]
            ax.scatter(x+offset,y,s=18,marker=marker,color=color,zorder=3)
        y = [float(points[n]['delta'])*100 for n in names]
        ax.plot(x,y,color=TEAL,marker='o',lw=1.5,ms=5,zorder=4)
        for i,n in enumerate(names):
            if n=='reference':
                continue
            lo,hi = [100*float(intervals[n][k]) for k in ('low','high')]
            ax.vlines(i,lo,hi,lw=1.15,color=TEAL)
            ax.hlines([lo,hi],i-.07,i+.07,lw=1.15,color=TEAL)
    axes[0].set_ylabel('ΔMAP@10 × 100',labelpad=8)
    axes[0].margins(y=.12)
    fig.text(.025,.927,'E5   /   Validation sensitivity',size=14,weight='bold')
    fig.legend(handles=[Line2D([],[],color=TEAL,marker='o',label='Two-seed mean',lw=1.5),
                Line2D([],[],color=BLUE,marker='^',label='20261203',ls=''),
                Line2D([],[],color=GOLD,marker='s',label='20261204',ls='')],
               loc='upper right',bbox_to_anchor=(.98,.995),frameon=False,ncol=3)
    fig.text(.025,.055,'Differences to the highlighted setting within each seed.  Whiskers show paired 95% bootstrap intervals over 400 reports.',color=MUTED,fontsize=9.5)
    save(fig,'sensitivity',output)


def inference(output):
    online = {(r['method'],r['phase']):r for r in table('online-timing')}
    matched = {(r['method'],r['phase']):r for r in table('matched-timing')}
    effects = [r for r in table('query-paired') if r['scope']=='all']
    fig,axes=plt.subplots(1,3,figsize=(13.4,3.9),width_ratios=[1.05,1.2,1.26])
    fig.subplots_adjust(left=.056,right=.974,bottom=.26,top=.68,wspace=.47)
    for ax,title in zip(axes,['Hypothesis − rewrite','End-to-end latency','Same reranking inputs'],strict=True):
        frame(ax,'x')
        ax.set_title(title,pad=39,loc='left',size=12,weight='bold')
    ax=axes[0]
    ax.axvline(0,color=MUTED,ls='--',lw=.9)
    for i,r in enumerate(effects):
        x,lo,hi = [100*float(r[k]) for k in ('delta','low','high')]
        ax.hlines(i,lo,hi,lw=1.7,color=TEAL)
        ax.vlines([lo,hi],i-.070,i+.070,color=TEAL)
        ax.plot(x,i,'o',color=TEAL,ms=6)
        ax.annotate(f'{x:+.2f}', (x,i), xytext=(0,8),textcoords='offset points',ha='center',size=9)
    ax.set_yticks(range(len(effects)),[r['contrast'] for r in effects])
    ax.set_ylim(len(effects)-.45,-.65)
    ax.margins(x=.12)
    ax.set_xlabel('ΔMAP@10 × 100',labelpad=9)
    ax.text(0,1.10,'Paired 95% intervals  ·  1,294 reports',transform=ax.transAxes,size=9,color=MUTED)
    for ax,data,methods,labels,phases,legend,colors in [
        (axes[1],online,['hypothesis','rewrite'],['Hypothesis','Rewrite'],
         ['generation','retrieval','reranking'],['Generate','Retrieve','Rerank'],[BLUE,GOLD,TEAL]),
        (axes[2],matched,['0.6B','E5','4B','8B'],['0.6B','0.6B E5','4B','8B'],
         ['max','joint'],['Max','Joint'],[BLUE,TEAL])]:
        y=np.arange(len(methods))
        left=np.zeros(len(y))
        for stage,label,color in zip(phases,legend,colors,strict=True):
            width=np.array([float(data[k,stage]['mean_seconds']) for k in methods])
            ax.barh(y,width,left=left,color=color,label=label,height=.47)
            left+=width
        for v,i in zip(left,y,strict=True):
            ax.annotate(f'{v:.2f}',(v,i),xytext=(5,0),textcoords='offset points',va='center',size=9,weight='bold')
        ax.set_xlim(0,1.24*max(left))
        ax.set_ylim(len(y)-.45,-.55)
        ax.set_yticks(y,labels)
        ax.legend(ncol=len(phases),bbox_to_anchor=(0,1.04),loc='lower left',fontsize=8.5,
                  frameon=False,handlelength=1.2,borderaxespad=0,columnspacing=1.1,handletextpad=.4)
        ax.set_xlabel('Mean seconds per report',labelpad=9)
    fig.text(.024,.923,'HyRER   /   Query quality and inference cost',size=14,weight='bold')
    fig.text(.024,.05,'Latency uses successful requests with a ready index.  Matched reranking uses 192 reports, two passes, identical Max and Joint texts and batches of 8 and 4.',color=MUTED,size=9)
    save(fig,'inference',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/figures')
    args=parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sensitivity(args.output)
    inference(args.output)
