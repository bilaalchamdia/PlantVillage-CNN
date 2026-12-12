"""Consolidate completed diagnostics without changing the frozen model choice."""

import csv
import hashlib
import json
from pathlib import Path

import torch
from scripts.phase4_report import write_csv


def main():
    root=Path('artifacts/phase4_final_comparison');root.mkdir(exist_ok=False)
    first=Path('artifacts/phase4_evaluation');second=Path('artifacts/phase4_seed7_evaluation')
    a=json.loads((first/'metrics.json').read_text());b=json.loads((second/'metrics.json').read_text())
    freeze=json.loads(Path('artifacts/phase4_integrity/optimisation_freeze.json').read_text())
    assert a['manifest_sha256']==b['manifest_sha256']
    assert a['duplicate_audit']['sha256']==b['duplicate_audit']['sha256']
    assert a['validation_size']==b['validation_size']==8317
    assert not a['test_evaluated'] and not b['test_evaluated']
    config=Path('artifacts/phase4_plateau_seed7/configuration.json')
    assert hashlib.sha256(config.read_bytes()).hexdigest()==freeze['seed7_configuration_sha256']
    frozen=freeze['frozen_candidate']
    assert hashlib.sha256(Path(frozen['checkpoint_path']).read_bytes()).hexdigest()==frozen['checkpoint_sha256']
    with (first/'summary.csv').open() as f:rows=list(csv.DictReader(f))
    previous=torch.load(first/'previous_best_predictions.pt',map_location='cpu',weights_only=True)
    old_wrong=previous['probabilities'].argmax(1)!=previous['targets']
    source_history=json.loads(Path('artifacts/phase4_plateau_seed7/report.json').read_text())['history']
    models=dict(a['models'])
    for name,template in [('seed7_raw','plateau_raw'),('seed7_cma','plateau_cma')]:
        model=b['models'][name];models[name]=model;clean=model['conditions']['clean']
        row=dict(next(r for r in rows if r['model']==template))
        predictions=torch.load(second/f'{name}_predictions.pt',map_location='cpu',weights_only=True)
        assert predictions['row_ids']==previous['row_ids'] and torch.equal(predictions['targets'],previous['targets'])
        probabilities=predictions['probabilities'];wrong=probabilities.argmax(1)!=predictions['targets']
        row.update(model=name,seed=7,parameters=model['parameters'],selected_epoch=model['selected_epoch'],
                   accuracy=clean['accuracy'],macro_f1=clean['macro_f1'],macro_precision=clean['macro_precision'],
                   macro_recall=clean['macro_recall'],cross_entropy=clean['loss'],ece_15bins=clean['ece'],
                   training_clean_cross_entropy=model['training_clean']['loss'],
                   training_clean_accuracy=model['training_clean']['accuracy'],
                   training_clean_macro_f1=model['training_clean']['macro_f1'],
                   top3_accuracy=clean['top3_accuracy'],top5_accuracy=clean['top5_accuracy'],
                   errors=int(wrong.sum()),wrong_probability_ge_09=int((wrong & (probabilities.max(1).values>=.9)).sum()),
                   corrected_previous_errors=int((old_wrong & ~wrong).sum()),
                   introduced_errors_vs_previous=int((~old_wrong & wrong).sum()),persistent_errors=int((old_wrong & wrong).sum()),
                   false_healthy=clean['disease_status']['false_healthy_count'],
                   train_duration_seconds=sum(h['duration_seconds'] for h in source_history),
                   inference_batch1_median_ms=model['benchmark']['1']['median_ms'],
                   inference_batch64_images_per_second=model['benchmark']['64']['images_per_second'],
                   inference_export_bytes=model['comparable_inference_export_bytes'],
                   checkpoint_path=model['checkpoint_path'],checkpoint_sha256=model['checkpoint_sha256'],
                   configuration_path=str(config.resolve()))
        mapping={'noise001_macro_f1':'noise_std0.01','noise003_macro_f1':'noise_std0.03',
                 'noise005_macro_f1':'noise_std0.05','noise008_macro_f1':'noise_std0.08',
                 'blur_macro_f1':'blur_sigma1','brightness075_macro_f1':'brightness:0.75',
                 'brightness125_macro_f1':'brightness:1.25','rotation_minus15_macro_f1':'rotation:-15',
                 'rotation_plus15_macro_f1':'rotation:15','border_macro_f1':'border15pct_gray'}
        row.update({field:model['conditions'][condition]['macro_f1'] for field,condition in mapping.items()})
        rows.append(row)
    order=['baseline','v1_unaug','v1_aug_raw','previous_best','adamw_raw','adamw_cma','adamw_ema',
           'adamw_last_cma','plateau_raw','plateau_cma','plateau_ema','noise005_raw','noise005_cma',
           'avgpool_raw','avgpool_cma','seed7_raw','seed7_cma']
    rows.sort(key=lambda r:order.index(r['model']))
    timings=json.loads(Path('artifacts/phase4_interleaved_benchmark/timings.json').read_text())
    aliases={'plateau_raw':'seed42_raw','plateau_cma':'seed42_cma'}
    for row in rows:
        key=aliases.get(row['model'],row['model']);record=timings['models'].get(key)
        row['interleaved_batch1_median_ms']=record['summary']['1']['median_ms'] if record else ''
        row['interleaved_batch1_p95_ms']=record['summary']['1']['p95_ms'] if record else ''
        row['interleaved_batch64_images_per_second']=record['summary']['64']['images_per_second'] if record else ''
        row['frozen_handoff_candidate']=row['model']=='plateau_cma'
        source=second if row['model'].startswith('seed7_') else first
        models[row['model']]['source_evaluation']=str(source.resolve())
        models[row['model']]['predictions_path']=str((source/f"{row['model']}_predictions.pt").resolve())
    write_csv(root/'summary.csv',rows)
    per_class=[]
    for name in order:
        per_class.extend({'model':name,**r} for r in models[name]['conditions']['clean']['per_class'])
    write_csv(root/'per_class.csv',per_class)
    with (first/'epochs.csv').open() as f:epochs=list(csv.DictReader(f))
    fields=list(epochs[0])
    with Path('artifacts/phase4_repeat_comparison/seed7_epochs.csv').open() as f:
        epochs.extend({'run':'phase4_plateau_seed7',**r} for r in csv.DictReader(f))
    write_csv(root/'epochs.csv',[{key:r.get(key,'') for key in fields} for r in epochs])
    output={**{k:v for k,v in a.items() if k!='models'},'models':models,
            'frozen_selection':frozen,'optimisation_frozen':True,'no_best_seed_switching':True,
            'source_evaluations':[str(first.resolve()),str(second.resolve())]}
    (root/'metrics.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    lines=['# Complete Phase 4 comparison','',
           '17 unique saved states, including the fixed seed-7 replication. All use the same 8,317 validation rows. '
           'BN variants share learned weights with their source run. The frozen handoff remains seed-42 plateau/CMA; '
           'the repeat is not an opportunity to choose a more favourable seed. No test evaluation.','',
           '| State | Seed | Epoch | Accuracy | Macro-F1 | CE | Noise .05 F1 | Blur F1 | False healthy |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        label=row['model']+(' (frozen)' if row['frozen_handoff_candidate'] else '')
        lines.append(f"| {label} | {row['seed']} | {row['selected_epoch']} | {100*float(row['accuracy']):.3f}% | {float(row['macro_f1']):.5f} | {float(row['cross_entropy']):.5f} | {float(row['noise005_macro_f1']):.4f} | {float(row['blur_macro_f1']):.4f} | {row['false_healthy']} |")
    lines += ['', 'The CSV retains original-pass timings and adds separately named interleaved finalist timings. '
              'Blank interleaved fields mean that a state was not in the eight-finalist timing check. '
              'Do not interpret the original pass’s large timing drift as a benefit from changing BN buffers. '
              'The timing JSON retains 150 synchronised measurements per batch/model across five rounds. '
              'Hardware/power/OS state remains imperfectly controlled.','',
              'All scalar metrics, configuration paths, checkpoint sizes/hashes, per-class metrics, confusion matrices, '
              'reliability bins and source-prediction paths are retained in summary.csv, per_class.csv and metrics.json. '
              'epochs.csv joins all recorded histories without inventing missing historical update macro-F1. '
              'Read the overfitting diagnosis before interpreting high clean development scores.','']
    (root/'comparison.md').write_text('\n'.join(lines))
    print('Consolidated',len(rows),'states; frozen candidate unchanged; test set untouched',flush=True)


if __name__=='__main__':main()
