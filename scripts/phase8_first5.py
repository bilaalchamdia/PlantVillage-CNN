"""CPU-only snapshot of the first five completed epochs; never touches training."""
import csv
import json
from pathlib import Path
import time
from scripts.plot_v1 import plt


def main():
    root=Path('artifacts/phase8');source=root/'native256_seed42/report.json'
    while True:
        status=json.loads((root/'pipeline_status.json').read_text())
        if status.get('failed'):raise RuntimeError('Pipeline failed; inspect logs')
        data=json.loads(source.read_text()) if source.exists() else {}
        if len(data.get('history',[]))>=5:break
        time.sleep(5)
    output=root/'first5';output.mkdir(exist_ok=False)
    history=data['history'][:5]
    snapshot={'scope':'First five completed epochs only; descriptive snapshot, not checkpoint selection',
        'training_continues':not data.get('completed',False),'history':history}
    (output/'metrics.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    rows=[]
    for r in history:
        rows.append({'epoch':r['epoch'],'learning_rate':r['lr'],
            **{split+'_'+metric:r[key][metric] for split,key in [('train','training_eval'),('validation','validation')] for metric in ('loss','accuracy','macro_f1')}})
    with (output/'epochs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,metric,title in zip(axes,('loss','accuracy','macro_f1'),('Cross-entropy loss','Accuracy','Macro-F1')):
        for key,label,style in [('training_eval','Training (clean evaluation)','o--'),('validation','Validation','o-')]:
            ax.plot([r['epoch'] for r in history],[r[key][metric] for r in history],style,label=label)
        ax.set(xlabel='Completed epoch',ylabel=title,title=title,xticks=range(1,6));ax.grid(alpha=.2)
    axes[1].legend(fontsize=8)
    fig.suptitle('Phase 8 · native 256×256 · first five epochs\nSeed42; full training continues under the frozen protocol',fontsize=12)
    fig.tight_layout();fig.savefig(output/'learning_curves.png',dpi=180);plt.close(fig)
    print(json.dumps(rows,indent=2),flush=True)
    print('FIRST5 CURVE READY: '+str(output/'learning_curves.png'),flush=True)


if __name__=='__main__':main()
