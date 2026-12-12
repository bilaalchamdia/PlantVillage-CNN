"""Publication-exportable diagnostic figures generated from recorded metrics."""

import json
import os
from pathlib import Path
import tempfile

_plot_cache = Path(tempfile.gettempdir()) / 'plantvillage_matplotlib'
_plot_cache.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(_plot_cache))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_all(root: Path):
    data=json.loads((root/'metrics.json').read_text())
    for name,model in data['models'].items():
        report=model['conditions']['clean'];bins=[b for b in report['reliability'] if b['count']]
        fig,ax=plt.subplots(figsize=(6,5))
        ax.plot([0,1],[0,1],'--',color='gray',label='Perfect reliability')
        ax.plot([b['mean_probability'] for b in bins],[b['accuracy'] for b in bins],'o-',label=f"ECE = {report['ece']:.3f}")
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean maximum softmax probability',ylabel='Empirical accuracy',title=f'{name}: reliability (15 fixed bins)')
        ax.legend();fig.tight_layout();fig.savefig(root/f'{name}_reliability.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,4));hist=report['confidence_histogram'];x=np.arange(20)/20+.025
        for category in ('correct','incorrect'):
            counts=np.array(hist[category]);ax.plot(x,counts/max(1,counts.sum()),label=category)
        ax.set(xlabel='Maximum softmax probability',ylabel='Fraction within outcome group',title=f'{name}: prediction probabilities');ax.legend()
        fig.tight_layout();fig.savefig(root/f'{name}_confidence.png',dpi=180);plt.close(fig)
        matrix=np.array(report['confusion']);norm=matrix/np.maximum(1,matrix.sum(1,keepdims=True))
        fig,ax=plt.subplots(figsize=(10,9));im=ax.imshow(norm,vmin=0,vmax=1,cmap='Blues')
        ax.set(xticks=range(39),yticks=range(39),xlabel='Predicted class index',ylabel='True class index',title=f'{name}: row-normalised confusion matrix')
        ax.tick_params(labelsize=7);fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(root/f'{name}_confusion.png',dpi=180);plt.close(fig)
    defaults={'baseline':'artifacts/official_baseline_run1','v1':'artifacts/cnn_v1_run1'}
    paths={name:Path(model.get('run_directory',defaults.get(name,'')))/'report.json'
           for name,model in data['models'].items()}
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for name,path in paths.items():
        if data['models'][name].get('calibration'):continue  # Buffer refresh has no new gradient trajectory.
        raw=json.loads(path.read_text())
        if 'history' not in raw:continue  # Buffer-only diagnostic has no new training trajectory.
        history=raw['history'];epochs=[r['epoch'] for r in history]
        for key,style in (('training_eval','--'),('validation','-')):
            for ax,metric in zip(axes,('loss','accuracy','macro_f1')):
                ax.plot(epochs,[r[key][metric] for r in history],style,marker='o',label=f'{name} {key}')
                ax.set(xlabel='Epoch',ylabel=metric.replace('_',' '))
    axes[-1].legend(fontsize=7);fig.tight_layout();fig.savefig(root/'learning_curves.png',dpi=180);plt.close(fig)
    names=list(data['models']);conditions=list(data['models'][names[0]]['conditions'])
    fig,ax=plt.subplots(figsize=(12,5));x=np.arange(len(conditions))
    for i,name in enumerate(names):
        width=.8/len(names)
        ax.bar(x+(i-(len(names)-1)/2)*width,[data['models'][name]['conditions'][c]['macro_f1'] for c in conditions],width=width,label=name)
    ax.set(xticks=x,xticklabels=conditions,ylabel='Macro-F1',ylim=(0,1),title='Validation perturbations (fixed severity)')
    plt.setp(ax.get_xticklabels(),rotation=25,ha='right');ax.legend();fig.tight_layout();fig.savefig(root/'robustness.png',dpi=180);plt.close(fig)


if __name__=='__main__':plot_all(Path('artifacts/cnn_v1_evaluation'))
