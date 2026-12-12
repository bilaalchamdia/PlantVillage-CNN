"""Two-seed, predeclared-procedure comparison from completed validation artifacts."""

import json
from pathlib import Path
import statistics

from scripts.phase4_report import write_csv
from scripts.plot_v1 import plt


def main():
    a = json.loads(Path('artifacts/phase4_evaluation/metrics.json').read_text())
    b = json.loads(Path('artifacts/phase4_seed7_evaluation/metrics.json').read_text())
    assert a['manifest_sha256'] == b['manifest_sha256']
    assert a['robustness_seed'] == b['robustness_seed']
    assert a['duplicate_audit']['sha256'] == b['duplicate_audit']['sha256']
    assert a['validation_size'] == b['validation_size'] == 8317
    assert a['test_evaluated'] is b['test_evaluated'] is False
    root = Path('artifacts/phase4_repeat_comparison');root.mkdir(exist_ok=False)
    cases = [('seed42_raw', a['models']['plateau_raw'], 42, 'phase4_adamw_plateau_run1'),
             ('seed42_cma', a['models']['plateau_cma'], 42, 'phase4_adamw_plateau_run1'),
             ('seed7_raw', b['models']['seed7_raw'], 7, 'phase4_plateau_seed7'),
             ('seed7_cma', b['models']['seed7_cma'], 7, 'phase4_plateau_seed7')]
    rows=[]
    for name, model, seed, directory in cases:
        clean=model['conditions']['clean']
        report=json.loads((Path('artifacts')/directory/'report.json').read_text())
        assert report['completed'] and report['checkpoint_restoration_verified']
        rows.append({'model':name,'seed':seed,'selected_epoch':model['selected_epoch'],
                     'parameters':model['parameters'],'manifest_sha256':a['manifest_sha256'],
                     **{metric:clean[metric] for metric in ['accuracy','macro_f1','macro_precision',
                        'macro_recall','loss','ece','correct','total','top3_accuracy','top5_accuracy']},
                     'false_healthy':clean['disease_status']['false_healthy_count'],
                     'training_cross_entropy':model['training_clean']['loss'],
                     'inference_batch1_median_ms':model['benchmark']['1']['median_ms'],
                     'inference_batch64_images_per_second':model['benchmark']['64']['images_per_second'],
                     'inference_export_bytes':model['comparable_inference_export_bytes'],
                     'source_training_seconds':sum(h['duration_seconds'] for h in report['history']),
                     'checkpoint_path':model['checkpoint_path'],'checkpoint_sha256':model['checkpoint_sha256']})
    write_csv(root/'summary.csv',rows)
    highest=max(rows,key=lambda r:(r['macro_f1'],-r['loss'],r['accuracy']))
    selected=rows[1]  # Retain the candidate chosen before seed-7 training; the repeat is verification.
    (root/'selection.json').write_text(json.dumps({'model':selected['model'],
        'checkpoint_path':selected['checkpoint_path'],'checkpoint_sha256':selected['checkpoint_sha256'],
        'selection_policy':'retain seed-42 CMA chosen by first-study macro-F1 before seed-7 training; no best-seed switching',
        'highest_observed_diagnostic':{'model':highest['model'],'macro_f1':highest['macro_f1'],'accuracy':highest['accuracy']},
        'repeat_aggregate_policy':'CMA is fixed for both seeds regardless of raw diagnostic score',
        'test_evaluated':False},indent=2)+'\n')
    history=json.loads(Path('artifacts/phase4_plateau_seed7/report.json').read_text())['history']
    epoch_rows=[]
    for h in history:
        epoch_rows.append({'epoch':h['epoch'],'lr':h['lr'],'duration_seconds':h['duration_seconds'],
            **{f'{split}_{metric}':h[split][metric] for split in ('training_update','training_eval','validation')
               for metric in ('accuracy','macro_f1','loss')}})
    write_csv(root/'seed7_epochs.csv',epoch_rows)
    class_rows=[]
    for x,y in zip(cases[1][1]['conditions']['clean']['per_class'],cases[3][1]['conditions']['clean']['per_class']):
        assert x['name']==y['name'] and x['support']==y['support']
        class_rows.append({'class':x['name'],'validation_support':x['support'],
            **{f'seed{seed}_{metric}':record[metric] for seed,record in [(42,x),(7,y)]
               for metric in ('precision','recall','f1')},
            'seed7_minus_seed42_recall':y['recall']-x['recall']})
    write_csv(root/'per_class_repeat.csv',class_rows)
    aggregate={metric:{'mean':statistics.mean([rows[1][metric],rows[3][metric]]),
                       'sample_sd_n2':statistics.stdev([rows[1][metric],rows[3][metric]]),
                       'minimum':min(rows[1][metric],rows[3][metric]),
                       'maximum':max(rows[1][metric],rows[3][metric])}
               for metric in ('accuracy','macro_f1','loss','ece')}
    (root/'aggregate.json').write_text(json.dumps({'seeds':[42,7],'procedure':'macro-F1-selected plateau AdamW + fixed train-only CMA',
        'aggregate':aggregate,'test_evaluated':False,'manifest_sha256':a['manifest_sha256'],
        'limitation':'Two seeds on the same development split; not an independent-data generalisation estimate'},indent=2)+'\n')
    lines=['# Phase 4 second-seed check','',
           'The estimator was fixed to cumulative training-only BN before observing seed 7. '
           'Both runs use AdamW .001/decay .01, plateau factor .5/patience 2, batch 64, '
           'maximum 25 epochs, loss-based stopping patience 5, no augmentation, V1/128 (1,183,239 parameters), '
           'and the identical official partition. Within-run checkpoint choice remains macro-F1 first.', '',
           f"Manifest SHA-256: `{a['manifest_sha256']}`. Inference hardware: {b['hardware']}, {b['device']}, PyTorch {b['torch_version']}.", '',
           '| Model | Epoch | Accuracy | Macro-F1 | CE | ECE | False healthy |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['model']} | {r['selected_epoch']} | {100*r['accuracy']:.3f}% | {r['macro_f1']:.5f} | {r['loss']:.5f} | {r['ece']:.5f} | {r['false_healthy']} |")
    lines += ['', f"CMA procedure, two seeds: accuracy mean {100*aggregate['accuracy']['mean']:.3f}% "
              f"(sample SD {100*aggregate['accuracy']['sample_sd_n2']:.3f} percentage points); "
              f"macro-F1 mean {aggregate['macro_f1']['mean']:.5f} "
              f"(sample SD {aggregate['macro_f1']['sample_sd_n2']:.5f}). "
              'This is a small variability check, not a precise uncertainty estimate.','',
              f"Frozen candidate: **{selected['model']}**, checkpoint `{selected['checkpoint_path']}`. "
              'This retains the first-study choice from before seed-7 training; the replication does not trigger best-seed switching. '
              f"Highest observed clean macro-F1 among these diagnostic states: **{highest['model']}**. "
              'Both seeds remain in the CMA aggregate even if a raw diagnostic ranks higher.','',
              '## Robustness (macro-F1)', '', '| Condition | Seed 42 raw | Seed 42 CMA | Seed 7 raw | Seed 7 CMA |',
              '|---|---:|---:|---:|---:|']
    conditions=list(cases[0][1]['conditions'])
    for condition in conditions:
        scores=[model['conditions'][condition]['macro_f1'] for _,model,_,_ in cases]
        lines.append('| '+condition+' | '+' | '.join(f'{v:.4f}' for v in scores)+' |')
    lines += ['', '## Classes with the lowest recall in either CMA repeat', '',
              '| Class | Same validation support per seed | Seed 42 recall | Seed 7 recall |',
              '|---|---:|---:|---:|']
    for r in sorted(class_rows,key=lambda r:min(r['seed42_recall'],r['seed7_recall']))[:10]:
        lines.append(f"| {r['class']} | {r['validation_support']} | {r['seed42_recall']:.4f} | {r['seed7_recall']:.4f} |")
    lines += ['', 'The supports are shared observations, not doubled independent evidence. Full class precision/recall/F1 '
              'and recall differences are saved in `artifacts/phase4_repeat_comparison/per_class_repeat.csv`.']
    fig,ax=plt.subplots(figsize=(12,5.5))
    for name,model,_,_ in cases:
        ax.plot(range(len(conditions)),[model['conditions'][c]['macro_f1'] for c in conditions],'o-',label=name)
    ax.set(xticks=range(len(conditions)),xticklabels=conditions,ylim=(0,1.02),ylabel='Macro-F1')
    plt.setp(ax.get_xticklabels(),rotation=30,ha='right');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(root/'robustness.png',dpi=180);plt.close(fig)
    lines += ['', 'Raw and refreshed states remain separate. Neither global ECE nor zero false-healthy '
              'counts would guarantee calibrated disease probabilities. Exact duplicate grouping and the '
              '58-row hash sensitivity analysis do not establish independence between leaves. The test '
              'set is untouched; synthetic stress scores do not establish field performance. '
              'Full seed-7 train/validation losses, per-class metrics, confusion, reliability, confidence '
              'distributions, timings and checkpoint hashes are in `artifacts/phase4_seed7_evaluation/`.','']
    Path('docs/phase4_seed_check.md').write_text('\n'.join(lines))
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
