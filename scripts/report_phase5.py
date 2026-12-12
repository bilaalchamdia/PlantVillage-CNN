"""Consolidate measured Phase-5 results without mixing historical protocols."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.metrics import classification_metrics
from scripts.plot_v1 import plt

ROOT=Path('artifacts/phase5')


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def group_bootstrap(output,models,metadata,prediction_root=None):
    """Paired resampling of audited components, conditional on incomplete grouping."""
    torch.set_num_threads(8)
    rows=metadata['splits']['validation'];values=[metadata['group_ids'][i] for i in rows]
    unique=sorted(set(values));index={g:i for i,g in enumerate(unique)}
    group=torch.tensor([index[g] for g in values]);g=len(unique)
    rng=np.random.default_rng(20261102)
    weights=np.stack([np.bincount(rng.integers(0,g,size=g),minlength=g) for _ in range(1000)])
    weights=torch.from_numpy(weights).float();distributions={};summaries={}
    for name in models:
        path=(prediction_root or ROOT/'development_evaluation')/f'{name}_clean_predictions.pt'
        saved=torch.load(path,weights_only=True);y=saved['targets'];pred=saved['probabilities'].argmax(1)
        stats=torch.zeros(g,117)
        ones=torch.ones(len(y))
        stats[:,:39].index_put_((group,y),ones,accumulate=True)
        stats[:,39:78].index_put_((group,pred),ones,accumulate=True)
        stats[:,78:].index_put_((group,y),(pred==y).float(),accumulate=True)
        sample=weights@stats;support=sample[:,:39];predicted=sample[:,39:78];tp=sample[:,78:]
        acc=tp.sum(1)/support.sum(1);f1=(2*tp/(support+predicted).clamp_min(1)).mean(1)
        distributions[name]={'accuracy':acc,'macro_f1':f1}
        summaries[name]={metric:{'lower':float(torch.quantile(v,.025)),'upper':float(torch.quantile(v,.975))}
                         for metric,v in distributions[name].items()}
    paired={}
    for name in models:
        if name=='baseline_seed42':continue
        paired[name+'_minus_baseline']={}
        for metric,v in distributions[name].items():
            delta=v-distributions['baseline_seed42'][metric]
            paired[name+'_minus_baseline'][metric]={'lower':float(torch.quantile(delta,.025)),
                                                   'upper':float(torch.quantile(delta,.975))}
    result={'replicates':1000,'seed':20261102,'audited_validation_components':g,
            'scope':'Conditional paired component-bootstrap percentile intervals for these fixed models/validation records; does not resample training leaves or account for model-selection adaptation. Unknown physical relationships can invalidate independence assumptions and make intervals too narrow; not field-generalisation intervals',
            'metrics':summaries,'paired_differences':paired}
    (output/'conditional_component_bootstrap.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    output=ROOT/'final_report';output.mkdir(exist_ok=False)
    selected=json.loads((ROOT/'final_selection_freeze.json').read_text())
    development=Path(selected.get('development_evaluation_directory',ROOT/'development_evaluation')).resolve()
    dev=json.loads((development/'metrics.json').read_text())
    repeat=json.loads((ROOT/'repeat_evaluation/metrics.json').read_text())
    stress=json.loads((ROOT/'reserved_stress/metrics.json').read_text())
    if not all(d.get('completed') for d in (dev,repeat,stress)):raise ValueError('Complete all recorded evaluations')
    metadata,digest=inspect_manifest(ROOT/'cache')
    if any(d['manifest_sha256']!=digest for d in (dev,repeat,stress)):raise ValueError('Different evaluation protocols')
    models={**repeat['models'],**dev['models']}
    summaries=[];epochs=[];class_rows=[];cohort_rows=[];robust_rows=[]
    for name,r in models.items():
        m=r['conditions']['clean'];status=m['disease_status']
        report=json.loads((Path(r['run_directory'])/'report.json').read_text())
        config=json.loads((Path(r['run_directory'])/'configuration.json').read_text())['training']
        probs=torch.load((development if name in dev['models'] else ROOT/'repeat_evaluation')/f'{name}_clean_predictions.pt',weights_only=True)
        p,y=probs['probabilities'],probs['targets'];wrong=p.argmax(1)!=y
        summaries.append({'model':name,'accuracy':m['accuracy'],'macro_f1':m['macro_f1'],
            'macro_precision':m['macro_precision'],'macro_recall':m['macro_recall'],'cross_entropy':m['loss'],
            'top3_accuracy':m['top3_accuracy'],'top5_accuracy':m['top5_accuracy'],'ece':m['ece'],
            'false_healthy_count':status['false_healthy_count'],'false_healthy_rate':status['false_healthy_rate'],
            'leaf_predicted_background':status['leaf_predicted_background'],
            'diseased_predicted_background':status['confusion'][1][2],
            'high_probability_errors':int((wrong & (p.max(1).values>=.9)).sum()),
            'parameters':r['parameters'],'checkpoint_bytes':r['checkpoint_bytes'],
            'inference_batch1_ms':r['benchmark']['1']['median_ms'],
            'batch64_images_per_second':r['benchmark']['64']['images_per_second'],
            'training_minutes':r['training_duration_seconds']/60,'selected_epoch':r['selected_epoch'],
            'completed_epochs':len(report['history']),'epoch_budget':config['epochs'],
            'optimizer':config['optimizer'],'lr':config['lr'],'weight_decay':config['weight_decay'],
            'batch_size':config['batch_size'],'augmentation_policy':config.get('augmentation_policy','mixed') if config['augmentation'] else 'none',
            'train_accuracy':r['training_clean']['accuracy'],'train_macro_f1':r['training_clean']['macro_f1'],
            'train_loss':r['training_clean']['loss'],'checkpoint_path':r['checkpoint_path']})
        for label,row in enumerate(m['per_class']):
            mask=y==label;conditional=classification_metrics(p[mask],y[mask])
            class_rows.append({'model':name,**row,
                'true_class_conditional_toplabel_ece':conditional['ece'],
                'high_probability_errors':int((wrong & mask & (p.max(1).values>=.9)).sum()),
                'mean_max_probability':float(p[mask].max(1).values.mean()),
                'false_healthy_count':conditional['disease_status']['false_healthy_count']})
        for cohort,sub in r['cohorts']['clean'].items():
            cohort_rows.append({'model':name,'cohort':cohort,'samples':sub['total'],
                'classes_with_support':sub.get('classes_with_support',0),'accuracy':sub.get('accuracy'),
                'fixed39_macro_f1':sub.get('macro_f1'),'supported_class_macro_f1':sub.get('supported_class_macro_f1'),
                'loss':sub.get('loss'),'ece':sub.get('ece'),
                'false_healthy_count':sub.get('disease_status',{}).get('false_healthy_count')})
        for condition,c in r['conditions'].items():
            robust_rows.append({'model':name,'condition':condition,'accuracy':c['accuracy'],'macro_f1':c['macro_f1'],
                                'ece':c['ece'],'loss':c['loss'],'reserved_severity':False})
        if name in stress['models']:
            c=stress['models'][name]['conditions']['noise_std0.065']
            robust_rows.append({'model':name,'condition':'noise_std0.065','accuracy':c['accuracy'],'macro_f1':c['macro_f1'],
                                'ece':c['ece'],'loss':c['loss'],'reserved_severity':True})
        if not r.get('calibration'):
            for epoch in report['history']:
                epochs.append({'model':name,'epoch':epoch['epoch'],'lr':epoch['lr'],
                    'train_update_accuracy':epoch['training_update']['accuracy'],
                    'train_update_macro_f1':epoch['training_update']['macro_f1'],
                    'train_update_loss':epoch['training_update']['loss'],
                    'train_accuracy':epoch['training_eval']['accuracy'],'train_macro_f1':epoch['training_eval']['macro_f1'],
                    'train_loss':epoch['training_eval']['loss'],'validation_accuracy':epoch['validation']['accuracy'],
                    'validation_macro_f1':epoch['validation']['macro_f1'],'validation_loss':epoch['validation']['loss'],
                    'duration_seconds':epoch['duration_seconds']})
    write_csv(output/'summary.csv',summaries);write_csv(output/'epochs.csv',epochs)
    write_csv(output/'per_class.csv',class_rows);write_csv(output/'cohorts.csv',cohort_rows);write_csv(output/'robustness.csv',robust_rows)
    aggregates={}
    for family in ('baseline','v1','v1_cma'):
        names=[f'{family}_seed{s}' if family!='v1_cma' else f'v1_seed{s}_cma' for s in (42,7,2026)]
        aggregates[family]={'seeds':[42,7,2026],'models':names}
        for metric in ('accuracy','macro_f1','loss'):
            values=[models[n]['conditions']['clean'][metric] for n in names]
            aggregates[family][metric]={'values':values,'mean':statistics.mean(values),'sample_sd':statistics.stdev(values)}
    (output/'seed_aggregates.json').write_text(json.dumps(aggregates,indent=2)+'\n')
    bootstrap=group_bootstrap(output,dev['models'],metadata,development)
    primary=selected['primary'];alternative=selected['robustness_alternative']
    rows={r['model']:r for r in summaries}
    lines=['# Phase 5 comparative research results','',
        '**Qualified group-aware research; full physical leaf independence is not certified. Original test remains reserved and unscored.**','',
        '## A. Dataset protocol','',
        f'Protocol `{dev["provenance_protocol_identifier"]}`; frozen manifest SHA-256 `{digest}`.',
        'Train 22,187; validation 4,775; sealed test 8,319; quarantine 20,166. All 39 classes retained. '
        'There are 8,829 unresolved training and 1,894 unresolved validation identities. Known author/source/duplicate components are disjoint. '
        'Full source-backed selection, candidate A/B/C comparison and limitations are in `docs/phase5_protocol.md` and `protocol_comparison.json`.',
        'Minimum validation support is ten; rare-class estimates remain imprecise. Quarantine excluded relatives of sealed-test components without using predictions.',
        '', '## B. Experimental methodology','',
        'Both architectures start from random weights on the same frozen split. AdamW .001, weight decay .01, batch 64, '
        'Plateau factor .5/patience 2, loss early-stop patience 6, RGB128 bilinear /255. Initial maximum 15 epochs, '
        'extension to 30 under the prospectively recorded loss-curve rule. Macro-F1 selects checkpoints; ties use lower CE, higher accuracy, earlier epoch. '
        f'Seeds 42/7/2026 are fixed; no best-seed switching. Hardware: {dev["hardware"]}; PyTorch {dev["torch_version"]}, {dev["device"]}, float32. Timing details are in evaluation metadata.',
        'The architecture comparison includes width, depth, BN and dropout together; it cannot attribute all improvement to depth. '
        'BN refresh uses only training images and holds learned weights fixed. Noise-only training changes one augmentation factor, '
        'p=.5 per batch, std uniform[0,.05], clipped [0,1]. Probability calibration is not fitted to validation.',
        'Following the user\'s augmentation question, a separately declared full mixed policy was added before its training and before reserved stress scoring: '
        'H/V flips, rotations ±15°, brightness/saturation .9–1.1, optional blur sigma .5–1 and optional noise max .05. '
        'This is a bundle intervention, not proof that any individual transform caused a gain. Initial controls/Cherry failures had already been observed; '
        'the candidate-list amendment is explicitly exploratory and preserved alongside the original policy. Normal validation remains unaugmented.',
        '', '## C. Historical image-level results — different protocol','',
        '| Historical state | Accuracy | Macro-F1 | Interpretation |','| --- | ---: | ---: | --- |',
        '| Original five-epoch baseline | 78.7664% | 0.728275 | Image split; known related leaves |',
        '| Phase-4 seed42 CMA V1 | 99.7956% | 0.997134 | Image split; known related leaves |','',
        'Historical training conditions and data volume also differ. Do not subtract these values from the repaired scores and attribute the change solely to leaf overlap.',
        '', '## C. Repaired-protocol results','',
        '| Model | Accuracy | Macro-F1 | CE | ECE | False healthy | Selected / completed epochs | Train min |','| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in summaries:
        lines.append(f"| {r['model']} | {100*r['accuracy']:.3f}% | {r['macro_f1']:.5f} | {r['cross_entropy']:.5f} | {r['ece']:.5f} | {r['false_healthy_count']} | {r['selected_epoch']} / {r['completed_epochs']} | {r['training_minutes']:.2f} |")
    lines+=['',f'Primary clean candidate: **{primary}**. Separately labelled robustness alternative: **{alternative}**. '
            'Selection was frozen before the reserved noise pass; seed42 remains primary.',
            '', '### Three fixed seeds','', '| Procedure | Mean accuracy ± sample SD (pp) | Mean macro-F1 ± sample SD |',
            '| --- | ---: | ---: |']
    for name,a in aggregates.items():lines.append(f"| {name} | {100*a['accuracy']['mean']:.3f}% ± {100*a['accuracy']['sample_sd']:.3f} | {a['macro_f1']['mean']:.5f} ± {a['macro_f1']['sample_sd']:.5f} |")
    lines+=['','Three seeds quantify limited optimisation variability on one partition, not variability across independent datasets.',
            f"Conditional component-bootstrap intervals use {bootstrap['audited_validation_components']} audited components, 1,000 paired resamples. "
            'Their grouping assumptions remain incomplete; unobserved relationships can make intervals too narrow. Full intervals and paired differences are saved separately.',
            '', '### Provenance subcohorts','', '| Model | Cohort | Support | Classes present | Accuracy | Fixed-39 macro-F1 | Supported-class macro-F1 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in cohort_rows:
        if r['model'] not in dev['models']:continue
        lines.append(f"| {r['model']} | {r['cohort']} | {r['samples']} | {r['classes_with_support']} | {100*r['accuracy']:.3f}% | {r['fixed39_macro_f1']:.5f} | {r['supported_class_macro_f1']:.5f} |")
    lines+=['','Subcohorts are not comparable closed-set tasks: absent classes contribute zero to fixed-39 macros; supported-class summaries omit unsupported true classes. '
            'The classifier still predicts all 39 classes. Unknown training relatives remain possible.',
            '', '## D. Disease and error analysis','', '| Disease | Baseline recall / F1 | Primary recall / F1 | Support | Primary true-class ECE |',
            '| --- | ---: | ---: | ---: | ---: |']
    baseline={r['name']:r for r in models['baseline_seed42']['conditions']['clean']['per_class']}
    classes={r['name']:r for r in models[primary]['conditions']['clean']['per_class']}
    class_diagnostics={r['name']:r for r in class_rows if r['model']==primary}
    focus=['Apple___Cedar_apple_rust','Grape___Black_rot','Tomato___Early_blight']
    focus+= [r['name'] for r in sorted(classes.values(),key=lambda r:r['f1'])[:5] if r['name'] not in focus]
    for name in focus:
        a,b=baseline[name],classes[name]
        lines.append(f"| {name} | {a['recall']:.3f} / {a['f1']:.3f} | {b['recall']:.3f} / {b['f1']:.3f} | {b['support']} | {class_diagnostics[name]['true_class_conditional_toplabel_ece']:.4f} |")
    improved=sum(classes[n]['f1']>baseline[n]['f1'] for n in classes)
    deteriorated=sum(classes[n]['f1']<baseline[n]['f1'] for n in classes)
    lines+=['',f'Against the matched seed42 baseline, primary per-class F1 improves in {improved} classes, deteriorates in {deteriorated}, '
            f'and ties in {39-improved-deteriorated}. High-probability errors (max softmax ≥.9): {rows[primary]["high_probability_errors"]}. '
            'Exhaustive wrong predictions and representative real-image grids are saved under `primary_errors`. '
            'True-class ECE measures top-label probability versus correctness within each supplied true class; it is a development diagnosis, not a fitted calibration or a precise estimate for rare classes. '
            'Diseased-to-background errors are recorded separately in summary.csv and the full status confusion, since a low false-healthy count alone can hide them.',
            '', '## E. Robustness and probability reliability','',
            '| Model | Condition | Accuracy | Macro-F1 | ECE | Reserved? |','| --- | --- | ---: | ---: | ---: | --- |']
    for r in robust_rows:
        if r['model'] not in dev['models']:continue
        lines.append(f"| {r['model']} | {r['condition']} | {100*r['accuracy']:.3f}% | {r['macro_f1']:.5f} | {r['ece']:.5f} | {r['reserved_severity']} |")
    lines+=['','No post-reserved-severity tuning is permitted. Synthetic corruption and border masking are sensitivity tests, not field validation. '
            'ECE is an empirical 15-bin diagnostic; low clean ECE does not make softmax probabilities trustworthy under shift. '
            'Reliability diagrams, correct/error confidence distributions and the separately saved BN input-statistic diagnostic support the interpretation.',
            '', '## Computational cost','', '| Model | Parameters | Checkpoint MiB | Batch1 ms | Batch64 img/s |',
            '| --- | ---: | ---: | ---: | ---: |']
    for r in summaries:
        if r['model'] not in dev['models']:continue
        lines.append(f"| {r['model']} | {r['parameters']:,} | {r['checkpoint_bytes']/2**20:.3f} | {r['inference_batch1_ms']:.3f} | {r['batch64_images_per_second']:.1f} |")
    lines+=['','Forward-only float32, batch1/64, 10 warmups and 30 synchronised repetitions per batch, excluding loading/transfers. '
            'Measurements are serial with no concurrent project training; OS activity and thermals remain uncontrolled. '
            'Reported training duration sums update, full-train and validation epoch durations; it excludes startup, source snapshots, checkpoint serialization/IO and final restoration scoring. It is not complete process wall time. BN refresh has separate recorded duration.',
            '', '## F. Scientific conclusions and remaining limits','',
            'The matched comparison measures the architecture package under a stronger known-group separation protocol. '
            'Longer training, frozen-weight BN refresh and noise-only augmentation are separately recorded interventions. '
            'Class-by-class gains and corruption trade-offs must be assessed together; a high aggregate accuracy does not erase a weak disease class.',
            'These results do not certify full physical independence, field generalisation, safe diagnosis or calibrated deployment confidence. '
            'The original sealed test has not been evaluated. Protocol selection used provenance/support, not validation model performance; '
            'subsequent checkpoint/hyperparameter choices still use one development validation partition and carry adaptive-selection risk.',
            '', '## G. Next steps','',
            '1. Highest priority: acquire identity-documented independent leaf/scene evaluation images; high information value, acquisition cost unknown.',
            '2. Repeat the selected noise-only intervention across fixed seeds if its clean/robustness trade-off is useful; moderate compute, currently one seed.',
            '3. Investigate train-only BN estimation and convergence on the recorded activation shifts; moderate compute, avoid validation-statistic fitting.',
            '4. Consider true-source 256×256 resolution only after these controls; roughly four times spatial compute/storage, benefit unmeasured.',
            '5. Add custom residual/capacity refinements only if remaining error/learning curves support them; higher search cost and validation-selection risk.',
            '', 'Vivaan owns architecture; Farhan data/split coordination; Zain training/evaluation. No teammate messages, commits, pushes or merges were made.']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    (output/'metrics.json').write_text(json.dumps({'manifest_sha256':digest,'models':models,'stress':stress['models'],
        'seed_aggregates':aggregates,'selection':selected,'test_evaluated':False},indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for name,r in dev['models'].items():
        points=[(0.,r['conditions']['clean'])]+[(s,r['conditions'][f'noise_std{s}']) for s in (.01,.03,.05)]
        points.append((.065,stress['models'][name]['conditions']['noise_std0.065']))
        for ax,metric in zip(axes,('accuracy','macro_f1')):
            ax.plot([x for x,_ in points],[m[metric] for _,m in points],'-o',label=name)
            ax.axvline(.065,color='gray',ls='--',alpha=.5);ax.set(xlabel='Gaussian noise standard deviation [0,1]',ylabel=metric,ylim=(0,1))
    axes[1].legend(fontsize=7);fig.tight_layout();fig.savefig(output/'noise_severity.png',dpi=180);plt.close(fig)
    ordered=sorted(classes,key=lambda n:classes[n]['f1'])
    fig,ax=plt.subplots(figsize=(12,13))
    for position,name in enumerate(ordered):
        a,b=baseline[name]['f1'],classes[name]['f1']
        ax.plot([a,b],[position,position],color='tab:green' if b>=a else 'tab:red',alpha=.6)
        ax.scatter(a,position,color='gray',s=18,label='Matched baseline' if position==0 else None)
        ax.scatter(b,position,color='tab:blue',s=22,label=primary if position==0 else None)
    ax.set(yticks=range(39),yticklabels=[n.replace('___',': ').replace('_',' ') for n in ordered],
           xlabel='Per-class F1 (same validation partition)',xlim=(-.02,1.02),title='Class-specific architecture comparison')
    ax.tick_params(axis='y',labelsize=8);ax.legend(fontsize=8);ax.grid(axis='x',alpha=.2)
    fig.tight_layout();fig.savefig(output/'per_class_comparison.png',dpi=180);plt.close(fig)
    relative_development=development.relative_to(ROOT.resolve()).as_posix()
    with (output/'report.md').open('a') as stream:
        stream.write('\n## Exportable figures and complete records\n\n'
            f'![Train and validation learning curves](../{relative_development}/learning_curves.png)\n\n'
            '![Per-class matched comparison](per_class_comparison.png)\n\n'
            '![Noise severity, including the reserved stress condition](noise_severity.png)\n\n'
            f'![Selected candidate reliability](../{relative_development}/{primary}_reliability.png)\n\n'
            f'![Selected candidate correct/error probability distributions](../{relative_development}/{primary}_confidence.png)\n\n'
            '![Representative labelled validation failures](../primary_errors/representative_errors.png)\n\n'
            '[All summary metrics](summary.csv), [every epoch](epochs.csv), [per-class metrics and conditional ECE](per_class.csv), '
            '[provenance cohorts](cohorts.csv), [corruptions](robustness.csv), [conditional paired component intervals](conditional_component_bootstrap.json).\n')
    print('REPORT COMPLETE',output/'report.md',flush=True)


if __name__=='__main__':main()
