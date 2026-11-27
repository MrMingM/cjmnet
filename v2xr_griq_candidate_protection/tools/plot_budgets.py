"""Render the committed official AP and detection-count budget curves."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

WEATHERS = ('clean','fog','snow')
LEVELS = ('0.3','0.5','0.7')
BUDGETS = (0,1,2,4,8)
COLORS = ('#136f79','#ba5b2b','#6c4d97')


def figures(root):
    result = json.loads((root/'FINAL_RESULTS.json').read_text(encoding='utf-8'))
    if not (root/'COMPLETE.json').is_file():
        raise ValueError('Wait for the run completion record')
    for mode in ('compete','protected'):
        for weather in WEATHERS:
            table = result['curves'][weather]
            fig, ax = plt.subplots(3, 3, figsize=(12,9), constrained_layout=True)
            for row,t in enumerate(LEVELS):
                for col,metric in enumerate(('ap','tp','fp')):
                    a = ax[row,col]
                    scale = 100 if metric=='ap' else 1
                    a.axhline(scale*table['P0'][t][metric],color='0.6',ls='--',label='F0')
                    a.axhline(scale*table['P1'][t][metric],color='0.45',ls=':',label='E1-2')
                    for arm,color in zip(('P3','P4','P5'),COLORS):
                        y = [scale*table[f'{arm}_{mode}_k{k}'][t][metric] for k in BUDGETS]
                        a.plot(BUDGETS,y,marker='o',ms=3,color=color,label=arm)
                    a.set_title(f'IoU {t} · {metric.upper()}')
                    a.set_xticks(BUDGETS)
                    a.set_xlabel('Maximum extra candidates per frame')
                    a.grid(alpha=.25)
            handles, labels=ax[0,0].get_legend_handles_labels()
            fig.suptitle(f'{weather.title()} · {mode} · fixed Clean GT',y=1.025)
            ax[0,0].legend(handles,labels,fontsize=8)
            fig.savefig(root/f'BUDGET_{weather}_{mode}.svg',bbox_inches='tight')
            plt.close(fig)
    print('COMPLETE BUDGET FIGURES',root,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    figures(p.parse_args().root)
