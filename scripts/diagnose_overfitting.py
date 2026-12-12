"""Read-only diagnosis of clean gaps, inference instability and selection risk."""

import json
from pathlib import Path

from scripts.phase4_report import write_csv
from scripts.plot_v1 import plt


def main():
    root=Path('artifacts/phase4_overfitting_diagnosis');root.mkdir(exist_ok=False)
    data=json.loads(Path('artifacts/phase4_evaluation/metrics.json').read_text())
    names=['baseline','previous_best','plateau_raw','plateau_cma','noise005_cma','avgpool_cma']
    rows=[]
    for name in names:
        record=data['models'][name];t=record['training_clean'];v=record['conditions']['clean']
        rows.append({'model':name,'train_samples':t['total'],'validation_samples':v['total'],
                     'train_accuracy':t['accuracy'],'validation_accuracy':v['accuracy'],
                     'accuracy_gap_percentage_points':100*(t['accuracy']-v['accuracy']),
                     'train_cross_entropy':t['loss'],'validation_cross_entropy':v['loss'],
                     'cross_entropy_gap':v['loss']-t['loss'],
                     'train_macro_f1':t['macro_f1'],'validation_macro_f1':v['macro_f1'],
                     'macro_f1_gap':t['macro_f1']-v['macro_f1']})
    write_csv(root/'summary.csv',rows)
    selected=data['models']['plateau_cma'];classes=[]
    for t,v in zip(selected['training_clean']['per_class'],selected['conditions']['clean']['per_class']):
        assert t['name']==v['name']
        classes.append({'name':t['name'],'train_support':t['support'],'validation_support':v['support'],
                        'train_recall':t['recall'],'validation_recall':v['recall'],
                        'recall_gap_percentage_points':100*(t['recall']-v['recall']),
                        'train_f1':t['f1'],'validation_f1':v['f1']})
    write_csv(root/'per_class_gaps.csv',classes)
    history=json.loads(Path('artifacts/phase4_adamw_plateau_run1/report.json').read_text())['history']
    best=next(h for h in history if h['epoch']==22);last=history[-1]
    diagnostic={'candidate_frozen':'artifacts/phase4_plateau_cma/best.pt',
        'candidate_sha256':selected['checkpoint_sha256'],'manifest_sha256':data['manifest_sha256'],
        'clean_gaps':rows,'raw_selected_epoch':22,'last_epoch':last['epoch'],
        'last_minus_selected_validation_ce':last['validation']['loss']-best['validation']['loss'],
        'last_minus_selected_validation_macro_f1':last['validation']['macro_f1']-best['validation']['macro_f1'],
        'raw_last_training_ce':last['training_eval']['loss'],'raw_selected_training_ce':best['training_eval']['loss'],
        'clean_macro_f1':selected['conditions']['clean']['macro_f1'],
        'noise005_macro_f1':selected['conditions']['noise_std0.05']['macro_f1'],
        'noise005_ece':selected['conditions']['noise_std0.05']['ece'],
        'validation_independence_verified':False,'test_evaluated':False,
        'selection_bias_quantified':False,'new_training_or_hyperparameter_changes':False,
        'interpretation':'A small observed clean-split gap cannot rule out memorisation, adaptive validation selection or related-leaf leakage. Corruption sensitivity is measured separately from classical training overfit.'}
    (root/'diagnosis.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(14,5.5))
    axes[0].barh([r['model'] for r in rows],[r['accuracy_gap_percentage_points'] for r in rows])
    axes[0].axvline(0,color='black',linewidth=.8)
    axes[0].set(xlabel='Training minus validation accuracy (percentage points)',
                title='Eval mode, full partitions, same selected checkpoint')
    worst=sorted(classes,key=lambda r:r['recall_gap_percentage_points'],reverse=True)[:8]
    axes[1].barh([r['name'].replace('___',' / ')+f" (val n={r['validation_support']})" for r in worst],
                 [r['recall_gap_percentage_points'] for r in worst])
    axes[1].invert_yaxis();axes[1].set(xlabel='Training minus validation recall (percentage points)',
                                    title='Largest class recall gaps: scheduled/CMA')
    fig.tight_layout();fig.savefig(root/'clean_generalisation_gaps.png',dpi=180);plt.close(fig)
    print(json.dumps({'clean_leader_accuracy_gap_pp':rows[3]['accuracy_gap_percentage_points'],
                      'raw_last_minus_best_ce':diagnostic['last_minus_selected_validation_ce'],
                      'test_evaluated':False},indent=2))


if __name__=='__main__':main()
