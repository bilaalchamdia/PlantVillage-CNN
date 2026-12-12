"""Consolidate measured Phase-4 artifacts; never perform test-set inference."""

import csv
import hashlib
import json
from pathlib import Path

import torch


ROOT = Path('artifacts/phase4_evaluation')
RUNS = {
    'baseline': 'official_baseline_run1', 'v1_unaug': 'cnn_v1_run1',
    'v1_aug_raw': 'cnn_v1_aug_run1', 'previous_best': 'cnn_v1_aug_run1',
    'adamw_raw': 'phase4_adamw25_run1', 'adamw_cma': 'phase4_adamw25_run1',
    'adamw_ema': 'phase4_adamw25_run1', 'adamw_last_cma': 'phase4_adamw25_run1',
    'plateau_raw': 'phase4_adamw_plateau_run1', 'plateau_cma': 'phase4_adamw_plateau_run1',
    'plateau_ema': 'phase4_adamw_plateau_run1', 'noise005_raw': 'phase4_noise005_run1',
    'noise005_cma': 'phase4_noise005_run1', 'avgpool_raw': 'phase4_avgpool_run1',
    'avgpool_cma': 'phase4_avgpool_run1',
}


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    data = json.loads((ROOT/'metrics.json').read_text())
    assert data['validation_size'] == 8317 and data['test_evaluated'] is False
    summary = []; epochs = []; bn = []; class_changes = []
    previous = data['models']['previous_best']['conditions']['clean']
    previous_predictions=torch.load(ROOT/'previous_best_predictions.pt',weights_only=True)
    previous_wrong=previous_predictions['probabilities'].argmax(1)!=previous_predictions['targets']
    for name, result in data['models'].items():
        clean = result['conditions']['clean']
        run_dir = Path('artifacts')/RUNS[name]
        report = json.loads((run_dir/'report.json').read_text())
        probabilities = torch.load(ROOT/f'{name}_predictions.pt', weights_only=True)
        probs, labels = probabilities['probabilities'], probabilities['targets']
        assert probabilities['row_ids']==previous_predictions['row_ids']
        assert torch.equal(labels,previous_predictions['targets'])
        wrong = probs.argmax(1) != labels
        assert clean['total'] == len(labels) == 8317
        checkpoint = torch.load(result['checkpoint_path'], map_location='cpu', weights_only=True)
        summary.append({
            'model': name, 'architecture': 'V1.1 first average pool' if 'avgpool' in name else 'baseline' if name=='baseline' else 'V1',
            'parameters': result['parameters'], 'manifest_sha256': data['manifest_sha256'],
            'seed': 42, 'input_size': '128x128', 'selected_epoch': result['selected_epoch'],
            'accuracy': clean['accuracy'], 'macro_f1': clean['macro_f1'],
            'macro_precision': clean['macro_precision'], 'macro_recall': clean['macro_recall'],
            'cross_entropy': clean['loss'], 'ece_15bins': clean['ece'],
            'training_clean_cross_entropy': result['training_clean']['loss'],
            'training_clean_accuracy': result['training_clean']['accuracy'],
            'training_clean_macro_f1': result['training_clean']['macro_f1'],
            'top3_accuracy': clean['top3_accuracy'], 'top5_accuracy': clean['top5_accuracy'],
            'errors': int(wrong.sum()), 'wrong_probability_ge_09': int((wrong & (probs.max(1).values >= .9)).sum()),
            'corrected_previous_errors': int((previous_wrong & ~wrong).sum()),
            'introduced_errors_vs_previous': int((~previous_wrong & wrong).sum()),
            'persistent_errors': int((previous_wrong & wrong).sum()),
            'false_healthy': clean['disease_status']['false_healthy_count'],
            'noise001_macro_f1': result['conditions']['noise_std0.01']['macro_f1'],
            'noise003_macro_f1': result['conditions']['noise_std0.03']['macro_f1'],
            'noise005_macro_f1': result['conditions']['noise_std0.05']['macro_f1'],
            'noise008_macro_f1': result['conditions']['noise_std0.08']['macro_f1'],
            'blur_macro_f1': result['conditions']['blur_sigma1']['macro_f1'],
            'brightness075_macro_f1': result['conditions']['brightness:0.75']['macro_f1'],
            'brightness125_macro_f1': result['conditions']['brightness:1.25']['macro_f1'],
            'rotation_minus15_macro_f1': result['conditions']['rotation:-15']['macro_f1'],
            'rotation_plus15_macro_f1': result['conditions']['rotation:15']['macro_f1'],
            'border_macro_f1': result['conditions']['border15pct_gray']['macro_f1'],
            'train_duration_seconds': (sum(h['duration_seconds'] for h in report['history'])
                if 'duration_seconds' in report['history'][0] else report['history'][-1]['elapsed_seconds']),
            'inference_batch1_median_ms': result['benchmark']['1']['median_ms'],
            'inference_batch64_images_per_second': result['benchmark']['64']['images_per_second'],
            'inference_export_bytes': result['comparable_inference_export_bytes'],
            'checkpoint_path': result['checkpoint_path'], 'checkpoint_sha256': result['checkpoint_sha256'],
            'configuration_path': str((run_dir/'configuration.json').resolve()),
            'training_duration_note': 'Source gradient run; excludes BN refresh and evaluation',
        })
        for old, new in zip(previous['per_class'], clean['per_class']):
            assert old['name'] == new['name']
            class_changes.append({'model': name, 'class': new['name'], 'support': new['support'],
                                  'recall': new['recall'], 'f1': new['f1'],
                                  'recall_delta_previous_best': new['recall']-old['recall'],
                                  'f1_delta_previous_best': new['f1']-old['f1']})
        for key, value in checkpoint['model_state_dict'].items():
            if key.endswith(('running_mean', 'running_var')):
                bn.append({'model': name, 'buffer': key, 'channels': value.numel(),
                           'mean': value.mean().item(), 'std_across_channels': value.std().item(),
                           'minimum': value.min().item(), 'maximum': value.max().item()})
    for directory in sorted(set(RUNS.values())):
        report = json.loads((Path('artifacts')/directory/'report.json').read_text())
        previous_elapsed = 0.
        for record in report['history']:
            row = {'run': directory, 'epoch': record['epoch'], 'lr': record.get('lr', .001),
                   'duration_seconds': record.get('duration_seconds', record.get('elapsed_seconds', 0.)-previous_elapsed)}
            previous_elapsed = record.get('elapsed_seconds', 0.)
            for split in ('training_update', 'training_eval', 'validation'):
                if split in record:
                    row.update({f'{split}_{metric}': record[split][metric]
                                for metric in ('accuracy', 'loss', 'macro_f1') if metric in record[split]})
            for metric in ('loss', 'accuracy'):
                if f'training_update_{metric}' in record:
                    row[f'training_update_{metric}'] = record[f'training_update_{metric}']
            epochs.append(row)
    # Historical baseline history may not carry update-mode macro-F1.
    fields = list(dict.fromkeys(key for row in epochs for key in row))
    epochs = [{key: row.get(key, '') for key in fields} for row in epochs]
    write_csv(ROOT/'summary.csv', summary); write_csv(ROOT/'epochs.csv', epochs)
    write_csv(ROOT/'bn_buffers.csv', bn); write_csv(ROOT/'class_changes.csv', class_changes)
    rows = ['| Model | Accuracy | Macro-F1 | CE | ECE | Noise .05 F1 | Blur F1 | Errors |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in summary:
        rows.append(f"| {row['model']} | {100*row['accuracy']:.3f}% | {row['macro_f1']:.4f} | {row['cross_entropy']:.4f} | {row['ece_15bins']:.4f} | {row['noise005_macro_f1']:.4f} | {row['blur_macro_f1']:.4f} | {row['errors']} |")
    (ROOT/'comparison.md').write_text('\n'.join(rows)+'\n')
    selected = max(summary, key=lambda r: (r['macro_f1'], -r['cross_entropy'], r['accuracy']))
    selected_predictions=torch.load(ROOT/f"{selected['model']}_predictions.pt",weights_only=True)
    selected_wrong=selected_predictions['probabilities'].argmax(1)!=selected_predictions['targets']
    transitions={category:[row for row,keep in zip(previous_predictions['row_ids'],mask.tolist()) if keep]
        for category,mask in [('corrected',previous_wrong & ~selected_wrong),
            ('introduced',~previous_wrong & selected_wrong),('persistent',previous_wrong & selected_wrong)]}
    (ROOT/'selected_error_transitions.json').write_text(json.dumps(transitions,indent=2)+'\n')
    (ROOT/'selection.json').write_text(json.dumps({'model': selected['model'],
        'checkpoint_path': selected['checkpoint_path'], 'checkpoint_sha256': selected['checkpoint_sha256'],
        'policy': 'clean validation macro-F1, lower loss, higher accuracy; existing order on exact ties',
        'development_selection_only': True, 'test_evaluated': False}, indent=2)+'\n')
    manifest = json.loads(Path('artifacts/official_cache_v1/manifest.json').read_text())
    appendix = ['# Phase 4 measured comparison', '',
        f"Manifest SHA-256: `{data['manifest_sha256']}`. Pinned revision: `{manifest['dataset_revision']}`.", '',
        f"Hardware for this inference comparison: **{data['hardware']}**, device `{data['device']}`, PyTorch {data['torch_version']}.", '',
        'All scores use the same 8,317 validation records, RGB 128×128, bilinear resize and /255 scaling. '
        'The held-out 8,319 test records are not evaluated. All gradient runs in this table use seed 42; '
        'buffer variants inherit their source weights and use train-only shuffle seed 31415.', '',
        *rows, '',
        f"Clean macro-F1 selection: **{selected['model']}**. Checkpoint: `{selected['checkpoint_path']}`.", '',
        'Variants named CMA/EMA change BN buffers only; their source gradient-run duration is inherited, '
        'not a second training run. CMA means cumulative batch averaging; EMA uses momentum .1. '
        'Unscheduled last-CMA is a post-hoc fixed-weight diagnostic, not selection of last epochs by default.', '',
        'Training/evaluation ownership: coordinate optimiser, scheduler, augmentation, BN and metric changes with Zain. '
        'The first-pool architectural ablation belongs to Vivaan.', '',
        '## Efficiency and reproducibility', '',
        '| Model | Epoch | Source training min | Batch-1 median ms | Batch-64 images/s | Inference MiB |',
        '|---|---:|---:|---:|---:|---:|']
    for row in summary:
        appendix.append(f"| {row['model']} | {row['selected_epoch']} | {row['train_duration_seconds']/60:.2f} | {row['inference_batch1_median_ms']:.3f} | {row['inference_batch64_images_per_second']:.1f} | {row['inference_export_bytes']/2**20:.3f} |")
    appendix += ['', 'Training duration is the measured gradient-run epoch time including epoch-end train/validation '
        'passes, excluding post-training BN refresh and the final evaluation suite. The original baseline was '
        'trained on CPU; V1/Phase 4 runs use Apple MPS, so training durations do not isolate architecture speed. '
        'Inference is timed serially with no active project training: forward only, synthetic tensors, '
        '10 warm-ups and 30 synchronised repetitions at batch 1 and 64, medians and p95 in metrics.json. '
        'Loading, preprocessing, host transfers and UI overhead are excluded. Comparable inference exports '
        'exclude optimiser state; original checkpoint file bytes and SHA-256 are also recorded.', '',
        'Full scalar results/configuration paths/checkpoint hashes: `artifacts/phase4_evaluation/summary.csv`. '
        'Every epoch: `epochs.csv`; class metrics: `per_class.csv`; class changes: `class_changes.csv`; '
        'BN buffer distributions: `bn_buffers.csv`; every condition’s per-class confusion/reliability '
        'and undefined flags: `metrics.json`. Undefined precision/recall/F1 contributes zero and remains '
        'in macro averages; empty reliability bins are null.', '',
        '## Evaluation limits', '',
        'Noise uses fixed CPU RNG seed 20261101, independent draws at each image, clipping to [0,1], '
        'and std .01/.03/.05/.08 on scaled RGB. Brightness factors .75/1.25, rotations ±15° '
        '(bilinear/reflection), blur 5×5 σ1, and 15%-per-edge grey masking are predefined. '
        'Masking removes leaf tissue as well as background. These perturbations do not establish field generalisation.', '',
        'The dHash/pHash union flags 58 validation rows. Excluding them is a post-hoc sensitivity '
        'diagnostic only; it is never the headline score or checkpoint criterion. A verified leaf-independent '
        'split remains unavailable. Repeated use of the development validation partition can produce '
        'optimistic selection; a frozen model still needs an independently justified final evaluation. '
        'Global ECE is bin-dependent and cannot certify every disease probability or robustness condition.', '']
    Path('docs/phase4_measured.md').write_text('\n'.join(appendix))
    from scripts.plot_v1 import plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for directory, label in [('phase4_adamw25_run1', 'AdamW fixed LR'),
                             ('phase4_adamw_plateau_run1', 'AdamW plateau')]:
        history = json.loads((Path('artifacts')/directory/'report.json').read_text())['history']
        x = [h['epoch'] for h in history]
        for key, style in [('training_update', ':'), ('training_eval', '--'), ('validation', '-')]:
            axes[0].plot(x, [h[key]['loss'] for h in history], style, label=f'{label}: {key}')
        axes[1].plot(x, [h['validation']['macro_f1'] for h in history], 'o-', label=label)
        axes[2].step(x, [h['lr'] for h in history], where='post', label=label)
    axes[0].set(yscale='log', ylabel='Cross-entropy (log scale)', xlabel='Epoch')
    axes[1].set(ylabel='Validation macro-F1', xlabel='Epoch', ylim=(.78, 1.005))
    axes[2].set(yscale='log', ylabel='Learning rate used in epoch', xlabel='Epoch')
    for ax in axes: ax.grid(alpha=.2); ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(ROOT/'optimisation_learning_curves.png', dpi=180);plt.close(fig)
    focus = list(dict.fromkeys(['baseline', 'previous_best', selected['model'], 'noise005_cma', 'avgpool_cma']))
    conditions = list(data['models']['baseline']['conditions'])
    fig, ax = plt.subplots(figsize=(12, 5.8))
    for name in focus:
        ax.plot(range(len(conditions)), [data['models'][name]['conditions'][c]['macro_f1'] for c in conditions],
                'o-', label=name)
    ax.set(xticks=range(len(conditions)), xticklabels=conditions, ylim=(0, 1.02), ylabel='Macro-F1',
           title='Clean selection versus targeted robustness candidates (fixed validation copies)')
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(ROOT/'robustness_focus.png', dpi=180);plt.close(fig)
    fig, axes=plt.subplots(1,4,figsize=(15,4))
    for ax,condition in zip(axes,('clean','noise_std0.01','noise_std0.05','blur_sigma1')):
        metrics=data['models'][selected['model']]['conditions'][condition]
        bins=[r for r in metrics['reliability'] if r['count']]
        ax.plot([0,1],[0,1],'--',color='gray')
        ax.plot([r['mean_probability'] for r in bins],[r['accuracy'] for r in bins],'o-')
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean maximum probability',ylabel='Empirical correctness',
               title=f"{condition}\nECE {metrics['ece']:.4f}")
    fig.suptitle(selected['model']+': probability reliability under distribution changes')
    fig.tight_layout();fig.savefig(ROOT/'selected_reliability_shift.png',dpi=180);plt.close(fig)
    before = json.loads(Path('artifacts/phase4_integrity/prior_hashes.json').read_text())
    altered = [path for path, digest in before.items()
               if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest]
    integrity = {'historical_files_checked': len(before), 'changed': altered,
                 'test_evaluated': False, 'manifest_sha256': data['manifest_sha256']}
    Path('artifacts/phase4_integrity/verification.json').write_text(json.dumps(integrity, indent=2)+'\n')
    if altered: raise RuntimeError(f'Historical artifact changed: {altered}')
    print('\n'.join(rows)); print('Historical integrity verified', len(before))


if __name__ == '__main__':
    main()
