"""Focused research figures: categorical stresses and numeric noise severity."""

import json
from pathlib import Path

import numpy as np
from scripts.plot_v1 import plt


def main():
    root=Path('artifacts/phase4_evaluation');output=root/'robustness_panels.png'
    if output.exists():raise FileExistsError('Preserve completed figure')
    models=json.loads((root/'metrics.json').read_text())['models']
    names={'baseline':'Original baseline','previous_best':'Previous selected V1',
           'plateau_cma':'AdamW + plateau + CMA','noise005_cma':'Noise 0.05 + CMA',
           'avgpool_cma':'Early average pool + CMA'}
    conditions=['clean','brightness:0.75','brightness:1.25','rotation:-15','rotation:15',
                'blur_sigma1','border15pct_gray']
    labels=['Clean','Brightness\n×0.75','Brightness\n×1.25','Rotation\n−15°','Rotation\n+15°',
            'Blur\nσ = 1','Edge grey\n15% per side']
    fig,axes=plt.subplots(1,2,figsize=(17,6),gridspec_kw={'width_ratios':[1.6,1]})
    x=np.arange(len(conditions));width=.15;colors=plt.get_cmap('tab10').colors
    for index,(name,label) in enumerate(names.items()):
        metrics=models[name]['conditions']
        axes[0].bar(x+(index-2)*width,[metrics[c]['macro_f1'] for c in conditions],
                    width,color=colors[index],label=label)
        noise_conditions=['clean','noise_std0.01','noise_std0.03','noise_std0.05','noise_std0.08']
        axes[1].plot([0,.01,.03,.05,.08],[metrics[c]['macro_f1'] for c in noise_conditions],
                     'o-',color=colors[index],label=label)
    axes[0].set(xticks=x,xticklabels=labels,ylabel='Validation macro-F1',ylim=(0,1.025),
                title='Fixed lighting, rotation, blur and edge-mask conditions')
    axes[1].set(xlabel='Gaussian noise standard deviation (RGB scaled to [0,1])',
                ylabel='Validation macro-F1',ylim=(0,1.025),xticks=[0,.01,.03,.05,.08],
                title='Noise severity; 0 is the unmodified validation set')
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=5,fontsize=9,bbox_to_anchor=(.5,.015))
    fig.suptitle('Clean gains and robustness trade-offs on the same 8,317 validation records',fontsize=14)
    fig.tight_layout(rect=(0,.1,1,.94));fig.savefig(output,dpi=200);plt.close(fig)
    print(output.resolve())


if __name__=='__main__':main()
