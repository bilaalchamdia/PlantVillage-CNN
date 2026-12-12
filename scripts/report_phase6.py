"""Measured decision report: historical, A, E and supplementary Cherry CV stay separate."""

from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.metrics import classification_metrics
from plant_disease_cnn.research.cherry import cherry_metrics
from scripts.compare_common_unseen import compare
from scripts.plot_v1 import plt

ROOT=Path('artifacts/phase6')
A_ROOT=Path('artifacts/phase5')


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def oof(output):
    anchor,_=inspect_manifest(A_ROOT/'cache');label=anchor['class_names'].index('Cherry___Powdery_mildew')
    expected={i for s in ('train','validation') for i in anchor['splits'][s] if anchor['labels'][i]==label}
    probabilities=[];targets=[];losses=[];rows=[];group_fold={};folds=[];epoch_rows=[];hard_training=[]
    for fold in range(3):
        cache=ROOT/'cv'/f'fold{fold}'/'cache';m,digest=inspect_manifest(cache)
        directory=ROOT/f'cv_fold{fold}_evaluation';data=json.loads((directory/'metrics.json').read_text())
        record=data['models'][f'cv_fold{fold}']
        if record['selected_epoch']!=15 or record.get('scored_checkpoint_kind')!='last':raise ValueError('CV must score fixed final weights')
        for metric in record['conditions'].values():
            if metric['total']!=len(m['splits']['validation']) or sum(map(sum,metric['confusion']))!=metric['total']:
                raise ValueError('CV evaluation did not account for the full validation partition')
        saved=torch.load(directory/f'cv_fold{fold}_clean_predictions.pt',weights_only=True)
        if saved['manifest_sha256']!=digest or saved['row_ids']!=m['splits']['validation']:raise ValueError('CV predictions differ')
        keep=(saved['targets']==label).nonzero().flatten();ids=[saved['row_ids'][i] for i in keep.tolist()]
        train_groups={m['group_ids'][i] for i in m['splits']['train']}
        for row in ids:
            group=m['group_ids'][row]
            if group in train_groups or (group in group_fold and group_fold[group]!=fold):raise ValueError('OOF training/group leakage')
            group_fold[group]=fold
        probabilities.append(saved['probabilities'][keep]);targets.append(saved['targets'][keep]);losses.append(saved['nll'][keep]);rows+=ids
        c=record['cherry_conditions']['clean'];overall=record['conditions']['clean']
        for group in record['cherry_training'].get('group_results',[]):
            if group['group_id']==5891:hard_training.append({'fold':fold,**group,'scope':'Training-seen diagnostic only; excluded from held-out estimates'})
        if 'run_directory' in record:
            history=json.loads((Path(record['run_directory'])/'report.json').read_text())['history']
            for epoch in history:
                t=epoch['training_eval'];v=epoch['validation']
                epoch_rows.append({'fold':fold,'epoch':epoch['epoch'],'lr':epoch['lr'],
                    'training_update_accuracy':epoch['training_update']['accuracy'],
                    'training_update_CE':epoch['training_update']['loss'],
                    'train_accuracy':t['accuracy'],'train_CE':t['loss'],'validation_accuracy':v['accuracy'],
                    'validation_CE':v['loss'],'validation_macro_f1':v['macro_f1'],
                    'Cherry_train_recall':t['per_class'][label]['recall'],'Cherry_held_recall':v['per_class'][label]['recall']})
        folds.append({'fold':fold,'images':c['support'],'groups':c['groups'],'recall':c['recall'],
            'Cherry_training_recall':record['cherry_training']['recall'],
            'Cherry_training_CE':record['cherry_training']['cross_entropy'],
            'mean_group_recall':c['mean_group_recall'],'precision':c['precision'],'f1':c['f1'],
            'cross_entropy':c['cross_entropy'],'top5':c['top5_accuracy'],'overall_accuracy':overall['accuracy'],
            'overall_macro_f1':overall['macro_f1'],'overall_macro_precision':overall['macro_precision'],
            'overall_macro_recall':overall['macro_recall'],'overall_CE':overall['loss'],
            'overall_top3':overall['top3_accuracy'],'overall_top5':overall['top5_accuracy'],
            'overall_ECE':overall['ece'],'false_healthy_count':overall['disease_status']['false_healthy_count'],
            'scored_epoch':15,'recorded_training_minutes':record['training_duration_seconds']/60})
    if len(rows)!=len(set(rows)) or set(rows)!=expected:raise ValueError('OOF does not cover each available Cherry image exactly once')
    p,y,nll=torch.cat(probabilities),torch.cat(targets),torch.cat(losses)
    metrics=classification_metrics(p,y);pred=p.argmax(1);correct=pred==y
    group_positions=defaultdict(list)
    for pos,row in enumerate(rows):group_positions[anchor['group_ids'][row]].append(pos)
    lineage=json.loads(Path(anchor['provenance']['lineage']['path']).read_text())['records']
    groups=[]
    for group,positions in sorted(group_positions.items()):
        groups.append({'group_id':group,'author_leaf_id':lineage[rows[positions[0]]]['author_leaf_ids'][0],
            'fold':group_fold[group],'images':len(positions),'correct':int(correct[positions].sum()),
            'recall':float(correct[positions].float().mean()),'cross_entropy':float(nll[positions].mean()),
            'wrong_predictions':dict(Counter(anchor['class_names'][int(pred[i])] for i in positions if not correct[i]))})
    values=np.array([g['recall'] for g in groups]);rng=np.random.default_rng(20261102)
    bootstrap=values[rng.integers(0,len(values),size=(10000,len(values)))].mean(1)
    result={'images':len(rows),'author_source_groups':len(groups),'image_recall':metrics['accuracy'],
        'mean_group_recall':float(values.mean()),'group_recall_sample_sd':float(values.std(ddof=1)),
        'minimum_group_recall':float(values.min()),'cross_entropy':float(nll.mean()),
        'top3_accuracy':metrics['top3_accuracy'],'top5_accuracy':metrics['top5_accuracy'],
        'conditional_toplabel_ece':metrics['ece'],'confusion_row':metrics['confusion'][label],
        'wrong_predictions':dict(Counter(anchor['class_names'][int(i)] for i in pred[~correct])),
        'high_probability_errors':int(((p.max(1).values>=.9)&~correct).sum()),
        'conditional_group_bootstrap_95_interval':np.quantile(bootstrap,[.025,.975]).tolist(),
        'interval_scope':'Resampling eleven observed author/source groups, conditional on fitted models and incomplete grouping assumptions. Degenerate all-correct intervals do not imply zero population risk. No independence guarantee.',
        'pooled_precision_f1':None,'pooled_precision_f1_note':'Positive-only Cherry OOF lacks an independently folded negative cohort. Use full39 per-fold precision/F1; do not manufacture pooled precision.',
        'scope':'Supplementary Cherry-only grouped CV; non-Cherry validation is reused, not full multiclass OOF. Fixed15epoch raw recipe differs from extended/modified E models.',
        'folds':folds,'group_results':groups,'hard_leaf_training_diagnostics':hard_training,'test_evaluated':False}
    (output/'cherry_oof.json').write_text(json.dumps(result,indent=2)+'\n')
    write_csv(output/'cv_folds.csv',folds);write_csv(output/'cv_groups.csv',groups);write_csv(output/'cv_epochs.csv',epoch_rows)
    torch.save({'row_ids':rows,'probabilities':p,'targets':y,'nll':nll,'group_fold':group_fold},output/'cherry_oof_probabilities.pt')
    fig,ax=plt.subplots(figsize=(11,4))
    ax.bar(range(len(groups)),[g['recall'] for g in groups],color='tab:blue')
    ax.set(xticks=range(len(groups)),xticklabels=[g['author_leaf_id'].split(':::')[-1] for g in groups],
           ylim=(0,1.15),xlabel='Author-derived Cherry leaf ID',ylabel='Recall across photographs',title='Out-of-group Cherry recall: eleven source groups')
    for i,g in enumerate(groups):ax.text(i,g['recall']+.025,f"n={g['images']}",ha='center',fontsize=8)
    fig.tight_layout();fig.savefig(output/'cherry_oof_groups.png',dpi=180);plt.close(fig)
    return result


def group_stability(data,metadata,output):
    """Describe every held-out Cherry group; never score training-seen groups."""
    sources=[(name,record,metadata,ROOT/'E_development_evaluation') for name,record in data['models'].items()]
    for fold in range(3):
        m,_=inspect_manifest(ROOT/'cv'/f'fold{fold}'/'cache')
        directory=ROOT/f'cv_fold{fold}_evaluation'
        payload=json.loads((directory/'metrics.json').read_text())
        name=f'cv_fold{fold}';sources.append((name,payload['models'][name],m,directory))
    lineage=json.loads(Path(metadata['provenance']['lineage']['path']).read_text())['records']
    rows=[]
    for name,record,m,directory in sources:
        saved=torch.load(directory/f'{name}_clean_predictions.pt',weights_only=True)
        label=m['class_names'].index('Cherry___Powdery_mildew')
        positions=defaultdict(list)
        seen={m['group_ids'][row] for row in m['splits']['train']}
        for pos,row in enumerate(saved['row_ids']):
            if m['labels'][row]==label:positions[m['group_ids'][row]].append(pos)
        for group,indices in sorted(positions.items()):
            if group in seen:raise ValueError('Cannot describe training-seen group as held out')
            p=saved['probabilities'][indices];pred=p.argmax(1);wrong=pred!=label
            row=saved['row_ids'][indices[0]]
            rows.append({'candidate':name,'group_id':group,'author_leaf_id':lineage[row]['author_leaf_ids'][0],
                'images':len(indices),'correct':int((~wrong).sum()),'recall':float((~wrong).float().mean()),
                'cross_entropy':float(saved['nll'][indices].mean()),
                'mean_max_probability_on_errors':float(p[wrong].max(1).values.mean()) if wrong.any() else None,
                'high_probability_errors':int(((p.max(1).values>=.9)&wrong).sum()),
                'wrong_predictions':dict(Counter(m['class_names'][int(i)] for i in pred[wrong])),
                'selected_epoch':record['selected_epoch'],
                'scope':'Fixed final15 raw OOF, one held fold per group' if name.startswith('cv_') else 'E fixed validation; seed42 controls share initial seed and models share training data'})
    write_csv(output/'Cherry_group_stability.csv',rows)
    return rows


def source_consistency(output):
    paths=('plant_disease_cnn/v1.py','plant_disease_cnn/model.py',
           'plant_disease_cnn/research/training.py','plant_disease_cnn/research/data.py',
           'plant_disease_cnn/research/sampling.py','plant_disease_cnn/research/metrics.py')
    snapshots={}
    for directory in ROOT.iterdir():
        if not directory.is_dir() or not (directory/'configuration.json').exists():continue
        recorded=json.loads((directory/'source_hashes.json').read_text())['sha256']
        snapshots[directory.name]={}
        for path in paths:
            digest=hashlib.sha256((directory/'source'/path).read_bytes()).hexdigest()
            if digest!=recorded[path]:raise ValueError('Captured training source has changed')
            snapshots[directory.name][path]=digest
    if len(snapshots)!=9:raise ValueError('Expected six E run directories and three fresh CV fits')
    if any(len({values[path] for values in snapshots.values()})!=1 for path in paths):
        raise ValueError('Core modelling implementation differs across Phase6 fits; inspect before asserting a matched comparison')
    result={'same_core_implementation':True,'run_snapshots':snapshots,
            'note':'Profiles/data memberships differ only as declared; reporting scripts can evolve without changing model updates.'}
    (output/'training_source_consistency.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def plot_learning_groups(data,selected,output):
    """Separate matched controls from seed repeats so the curves stay legible."""
    from matplotlib.lines import Line2D
    groups=[('E_controls_learning_curves','Matched seed42 controls',
             [('E_baseline42','Image sampling'),('E_sqrt_class42','Class-aware sampling'),('E_geometry_colour42','Sampler + geometry/colour')]),
            ('E_seed_learning_curves','Chosen recipe: three fixed seeds',
             [(selected,'Seed 42'),('E_selected_seed7','Seed 7'),('E_selected_seed2026','Seed 2026')])]
    for filename,title,candidates in groups:
        fig,axes=plt.subplots(1,3,figsize=(15,4.3));handles=[]
        for (name,label),colour in zip(candidates,('tab:blue','tab:orange','tab:green')):
            if name not in data['models']:continue
            record=data['models'][name]
            history=json.loads((Path(record['run_directory'])/'report.json').read_text())['history']
            x=[e['epoch'] for e in history]
            for ax,key in zip(axes,('loss','accuracy','macro_f1')):
                ax.plot(x,[e['training_eval'][key] for e in history],ls='--',color=colour,alpha=.7,lw=1.4)
                ax.plot(x,[e['validation'][key] for e in history],color=colour,lw=1.7)
                ax.set(xlabel='Epoch',ylabel={'loss':'Cross-entropy (log scale)','accuracy':'Accuracy','macro_f1':'Macro-F1'}[key])
                ax.grid(alpha=.18)
            point=next(e for e in history if e['epoch']==record['selected_epoch'])
            axes[2].scatter([point['epoch']],[point['validation']['macro_f1']],marker='*',s=95,color=colour,zorder=5)
            handles.append(Line2D([0],[0],color=colour,label=label,lw=2))
        axes[0].set_yscale('log')
        handles+=[Line2D([0],[0],color='.3',ls='--',label='Training (unaugmented eval)'),
                  Line2D([0],[0],color='.3',label='Validation'),
                  Line2D([0],[0],color='.3',marker='*',ls='None',label='Macro-F1 checkpoint')]
        fig.suptitle(title+' — exploratory E; same four validation groups',fontsize=12)
        fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,fontsize=9)
        fig.tight_layout(rect=(0,.15,1,.94));fig.savefig(output/(filename+'.png'),dpi=180);plt.close(fig)


def main():
    torch.set_num_threads(8);output=ROOT/'final_report'
    status=json.loads((ROOT/'pipeline_status.json').read_text())
    if status.get('stage')!='phase6_experiments_complete' or not status.get('completed'):
        raise ValueError('Finish the existing bounded queue before writing the decision report')
    output.mkdir(exist_ok=False)
    selected=json.loads((ROOT/'selected_configuration.json').read_text())
    data=json.loads((ROOT/'E_development_evaluation/metrics.json').read_text())
    if not data.get('completed'):raise ValueError('Complete E evaluation')
    metadata,digest=inspect_manifest(ROOT/'E/cache');label=metadata['class_names'].index('Cherry___Powdery_mildew')
    rows=[];class_rows=[];harms=[];robust=[];epochs=[];exposure=[]
    baseline=data['models']['E_baseline42']['conditions']['clean']
    for name,r in data['models'].items():
        m=r['conditions']['clean'];c=r['cherry_conditions']['clean'];t=r['cherry_training']
        for metric in r['conditions'].values():
            total=metric['total'];confusion=metric['confusion']
            if total!=len(metadata['splits']['validation']) or sum(map(sum,confusion))!=total:
                raise ValueError('E evaluation did not account for the full validation partition')
            if sum(confusion[i][i] for i in range(39))!=metric['correct']:
                raise ValueError('Confusion diagonal differs from recorded correct predictions')
        config=json.loads((Path(r['run_directory'])/'configuration.json').read_text())['training']
        history=json.loads((Path(r['run_directory'])/'report.json').read_text())['history']
        rows.append({'candidate':name,'seed':config['seed'],'accuracy':m['accuracy'],'macro_f1':m['macro_f1'],
            'macro_precision':m['macro_precision'],'macro_recall':m['macro_recall'],'CE':m['loss'],
            'top3':m['top3_accuracy'],'top5':m['top5_accuracy'],'ECE':m['ece'],
            'noise03_macro_f1':r['conditions']['noise_std0.03']['macro_f1'],
            'noise05_macro_f1':r['conditions']['noise_std0.05']['macro_f1'],
            'blur_sigma1_macro_f1':r['conditions']['blur_sigma1']['macro_f1'],
            'Cherry_train_recall':t['recall'],'Cherry_recall':c['recall'],'Cherry_group_mean_recall':c['mean_group_recall'],
            'Cherry_precision':c['precision'],'Cherry_F1':c['f1'],'Cherry_CE':c['cross_entropy'],
            'Cherry_images':c['support'],'Cherry_groups':c['groups'],'Cherry_top5':c['top5_accuracy'],
            'false_healthy_count':m['disease_status']['false_healthy_count'],'false_healthy_rate':m['disease_status']['false_healthy_rate'],
            'diseased_predicted_background':m['disease_status']['confusion'][1][2],
            'parameters':r['parameters'],'inference_export_bytes':r.get('inference_export_bytes',r['checkpoint_bytes']),
            'batch1_ms':r['benchmark']['1']['median_ms'],'batch64_images_per_second':r['benchmark']['64']['images_per_second'],
            'recorded_epoch_minutes':r['training_duration_seconds']/60,'selected_epoch':r['selected_epoch'],
            'completed_epochs':len(history),'sampling':config.get('sampling_policy','image'),
            'augmentation':config.get('augmentation_policy','mixed') if config['augmentation'] else 'none',
            'checkpoint':r['checkpoint_path']})
        for a,b in zip(m['per_class'],baseline['per_class']):
            class_rows.append({'candidate':name,**a})
            harms.append({'candidate':name,'class':a['name'],'support':a['support'],
                          'recall_change':a['recall']-b['recall'],'F1_change':a['f1']-b['f1']})
        for condition,v in r['conditions'].items():
            robust.append({'candidate':name,'condition':condition,'accuracy':v['accuracy'],'macro_f1':v['macro_f1'],
                           'ECE':v['ece'],'Cherry_recall':r['cherry_conditions'][condition]['recall'],
                           'Cherry_group_mean_recall':r['cherry_conditions'][condition]['mean_group_recall']})
        for e in history:
            epochs.append({'candidate':name,'epoch':e['epoch'],'lr':e['lr'],'train_accuracy':e['training_eval']['accuracy'],
                'training_update_accuracy':e['training_update']['accuracy'],'training_update_CE':e['training_update']['loss'],
                'train_CE':e['training_eval']['loss'],'validation_accuracy':e['validation']['accuracy'],
                'validation_CE':e['validation']['loss'],'validation_macro_f1':e['validation']['macro_f1'],
                'Cherry_train_recall':e['training_eval']['per_class'][label]['recall'],
                'Cherry_validation_recall':e['validation']['per_class'][label]['recall'],
                'sampling_counts':e.get('training_sampling',{})})
            sampled=e['training_sampling'];draws=sampled['class_draw_counts'][label]
            components=sampled.get('cherry_component_draws',{})
            exposure.append({'candidate':name,'epoch':e['epoch'],'Cherry_draws':draws,
                'Cherry_unique_groups_drawn':len([n for n in components.values() if n]),
                'draws_from_two_22_view_groups':sum(components.get(str(g),0) for g in (5854,5890)),
                'fraction_from_two_22_view_groups':sum(components.get(str(g),0) for g in (5854,5890))/draws if draws else None,
                'component_draws':components})
    for filename,values in [('E_summary.csv',rows),('E_per_class.csv',class_rows),('E_class_changes.csv',harms),
                             ('E_robustness.csv',robust),('E_epochs.csv',epochs),('E_sampling_exposure.csv',exposure)]:write_csv(output/filename,values)
    pairwise=[]
    for left,right in (('E_baseline42','E_sqrt_class42'),('E_sqrt_class42','E_geometry_colour42')):
        if left not in data['models'] or right not in data['models']:continue
        a=data['models'][left]['conditions']['clean'];b=data['models'][right]['conditions']['clean']
        for x,y in zip(a['per_class'],b['per_class']):
            if x['name']!=y['name'] or x['support']!=y['support']:raise ValueError('Paired class support differs')
            pairwise.append({'reference':left,'candidate':right,'class':x['name'],'support':x['support'],
                'reference_recall':x['recall'],'candidate_recall':y['recall'],'recall_change':y['recall']-x['recall'],
                'reference_F1':x['f1'],'candidate_F1':y['f1'],'F1_change':y['f1']-x['f1']})
    write_csv(output/'E_pairwise_class_changes.csv',pairwise)
    a_meta,_=inspect_manifest(A_ROOT/'cache');a_data=json.loads((A_ROOT/'augmented_development_evaluation/metrics.json').read_text())
    a_rows=[]
    for name,r in a_data['models'].items():
        if name not in ('v1_seed42','noise_only_seed42','noise_only_seed42_cma','mixed_seed42','mixed_seed42_cma'):continue
        saved=torch.load(A_ROOT/'augmented_development_evaluation'/f'{name}_clean_predictions.pt',weights_only=True)
        c=cherry_metrics(saved['probabilities'],saved['targets'],saved['nll'],saved['row_ids'],a_meta,r['conditions']['clean'])
        a_rows.append({'candidate':name,'accuracy':r['conditions']['clean']['accuracy'],'macro_f1':r['conditions']['clean']['macro_f1'],
            'Cherry_train_recall':r['training_clean']['per_class'][label]['recall'],'Cherry_recall':c['recall'],
            'Cherry_group_mean_recall':c['mean_group_recall'],'Cherry_CE':c['cross_entropy'],'Cherry_top5':c['top5_accuracy'],
            'noise05_macro_f1':r['conditions']['noise_std0.05']['macro_f1'],'blur_macro_f1':r['conditions']['blur_sigma1']['macro_f1'],
            'recorded_epoch_minutes':r['training_duration_seconds']/60,'checkpoint':r['checkpoint_path'],'Cherry_confusion':c['confusion_row']})
    write_csv(output/'A_augmentation_reference.csv',a_rows)
    common={}
    for name in dict.fromkeys(['E_baseline42',selected['candidate']]):
        result=compare(A_ROOT/'cache',A_ROOT/'augmented_development_evaluation/v1_seed42_clean_predictions.pt',
            ROOT/'E/cache',ROOT/'E_development_evaluation'/f'{name}_clean_predictions.pt')
        common[name]=result;(output/f'common_unseen_{name}.json').write_text(json.dumps(result,indent=2)+'\n')
    cv=oof(output)
    stability=group_stability(data,metadata,output)
    sources=source_consistency(output)
    plot_learning_groups(data,selected['candidate'],output)
    names=[selected['candidate'],'E_selected_seed7','E_selected_seed2026']
    aggregates={}
    for key in ('accuracy','macro_f1'):
        values=[data['models'][n]['conditions']['clean'][key] for n in names]
        aggregates[key]={'values':values,'mean':statistics.mean(values),'sample_sd':statistics.stdev(values)}
    for key in ('recall','mean_group_recall','f1'):
        values=[data['models'][n]['cherry_conditions']['clean'][key] for n in names]
        aggregates['Cherry_'+key]={'values':values,'mean':statistics.mean(values),'sample_sd':statistics.stdev(values)}
    (output/'seed_aggregates.json').write_text(json.dumps(aggregates,indent=2)+'\n')
    winner=next(r for r in rows if r['candidate']==selected['candidate'])
    winner_record=data['models'][selected['candidate']]
    winner_clean=winner_record['conditions']['clean']
    losses=sorted((r for r in harms if r['candidate']==selected['candidate']),key=lambda r:r['recall_change'])
    weak_names=('Apple___Cedar_apple_rust','Grape___Black_rot','Tomato___Early_blight')
    selected_exposure=[e for e in exposure if e['candidate']==selected['candidate']]
    dominant_draws=sum(e['draws_from_two_22_view_groups'] for e in selected_exposure)
    cherry_draws=sum(e['Cherry_draws'] for e in selected_exposure)
    hard_models=[r for r in stability if r['group_id']==5891]
    hard_fresh=[r for r in hard_models if r['candidate'] in names or r['candidate'].startswith('cv_')]
    hard_summary=('The hard leaf fails every photo in all three chosen-recipe seeds and its held-out CV fit.'
                  if all(r['correct']==0 for r in hard_fresh) else
                  'The hard leaf is not uniformly missed across the chosen-recipe seeds and its held-out CV fit; the table separates those results.')
    lines=['# Phase 6 — Cherry generalisation decision report','',
        '**Exploratory research, not certified physical-leaf independence. Original sealed test remains unscored.**','',
        f"Current primary research candidate: **{selected['candidate']}**, accuracy **{100*winner['accuracy']:.3f}%**, macro-F1 **{winner['macro_f1']:.5f}**. "
        f"Cherry recall: **{100*winner['Cherry_recall']:.1f}% of 11 photos**, equal-group mean **{100*winner['Cherry_group_mean_recall']:.1f}% across 4 groups**. "
        f"Supplementary raw-recipe OOF: {100*cv['image_recall']:.1f}% image recall / {100*cv['mean_group_recall']:.1f}% group mean across 60 photos / 11 source groups. "
        'V1 remains under investigation; no deployment or additional training grid is approved.', '',
        '## Historical image-level results — context only','',
        'Original official baseline: 78.7664% accuracy / .728275 macro-F1; historical V1: 99.7956% / .997134. '
        'Known shared-leaf leakage invalidates independent-leaf interpretation. Those protocols/training budgets differ and are not ranked against E.',
        '', '## Protocol A — finish the augmentation controls','',
        'Cherry training: 50 photos / 3 author groups; validation: 10 photos / 8 groups. Raw and separately BN-refreshed states are preserved. '
        'Normal validation is unaugmented. The full mixed policy was added at user steering before its outcomes and reserved stress scoring.',
        '', '| A candidate | Accuracy | Macro-F1 | Cherry recall | Cherry CE | Cherry top5 | Noise .05 MF | Blur MF |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in a_rows:lines.append(f"| {r['candidate']} | {100*r['accuracy']:.3f}% | {r['macro_f1']:.5f} | {100*r['Cherry_recall']:.1f}% | {r['Cherry_CE']:.3f} | {r['Cherry_top5']:.3f} | {r['noise05_macro_f1']:.4f} | {r['blur_macro_f1']:.4f} |")
    lines+=['','Augmentation improves some corruption measures without supplying additional biological leaves. '
        'The A class failure is not concealed by its aggregate scores. Complete confusion/support/duration/checkpoint records are in A_augmentation_reference.csv and the preserved Phase5 report.',
        '', '## Exploratory protocol E — separately frozen','',
        f'Identifier phase6-E-exploratory-v1; manifest SHA-256 `{digest}`. Train: 22,186; validation: 4,776; test: 8,319; quarantine: 20,166. '
        'Cherry: 49 training photos / 7 groups and 11 validation photos / 4 groups. All 39 classes remain. Only Cherry components moved; test/quarantine, original data/labels and preprocessing are unchanged. '
        'E was motivated after A failure and chosen by the user/metadata counts, not model performance. Complete independence remains uncertified.',
        'Architecture fixed: four two-convolution stages, channels 32/64/128/256, BN/ReLU/maxpool, GAP, dropout .2, 39 raw logits, 1,183,239 parameters. '
        'Fresh weights, AdamW .001 / weight decay .01, batch 64, Plateau patience 2 / factor .5, loss early-stop patience 6. Initial 15 then common maximum 30 if the predeclared loss rule triggered. '
        'Sampler weights are 1/sqrt(training class counts), replacement epoch size unchanged. Geometry/colour adds mild flips/rotation/brightness/saturation without blur/noise; no simultaneous loss/optimiser/architecture change. '
        'Saved source snapshots confirm identical model, training, preprocessing, sampling and metric implementations across the six E run directories and three CV fits; profiles and memberships differ as declared.',
        '', '| E candidate | Accuracy | Macro-F1 | Cherry recall | Mean group recall | Cherry P / F1 | Cherry CE | Epoch selected / completed |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:lines.append(f"| {r['candidate']} | {100*r['accuracy']:.3f}% | {r['macro_f1']:.5f} | {100*r['Cherry_recall']:.1f}% | {100*r['Cherry_group_mean_recall']:.1f}% | {r['Cherry_precision']:.3f} / {r['Cherry_F1']:.3f} | {r['Cherry_CE']:.3f} | {r['selected_epoch']} / {r['completed_epochs']} |")
    lines+=['',f"Selected E recipe for research: **{selected['candidate']}**, seed 42 remains primary. Checkpoint `{winner['checkpoint']}`. "
        'Within-run checkpoint selection uses macro-F1, lower CE, higher accuracy, earlier exact tie. Recipe selection prioritises Cherry group recall only within the preregistered macro-F1/false-healthy/other-class harm bounds. '
        'This is an explicitly labelled class-repair tradeoff, not a global ranking across protocols.',
        '', '### Interventions and three fixed seeds','','```json',json.dumps(selected['decisions'],indent=2),'```',
        '',f"Accuracy mean {100*aggregates['accuracy']['mean']:.3f}% ± {100*aggregates['accuracy']['sample_sd']:.3f} percentage points (sample SD). "
        f"Macro-F1 mean {aggregates['macro_f1']['mean']:.5f} ± {aggregates['macro_f1']['sample_sd']:.5f}. "
        f"Cherry image recall values {aggregates['Cherry_recall']['values']}; group-mean values {aggregates['Cherry_mean_group_recall']['values']}. "
        'These seeds share the same four held groups; optimisation variability is not new-subject evidence. No best-seed switching.',
        '', f"Seven E training groups still have highly unequal views: two leaves supply 44/49 Cherry photos. Across selected seed 42 training, those two groups receive {dominant_draws}/{cherry_draws} Cherry draws ({100*dominant_draws/cherry_draws:.1f}%). "
        'Class-aware sampling increases the class mass but does not equalise leaves within that class. '
        'The inverse concentration 1/Σ(photo fraction per group)² is 2.47 for E versus 2.49 for A, despite nominal 7 versus 3 groups; this describes view-frequency concentration, not an independent biological sample-size estimate. '
        'This is training-only evidence for considering a within-class group allocation; it does not prove that balancing would fix the held-out leaf.',
        '', '### Common unseen cases — sensitivity only','']
    for name,c in common.items():
        a,b=c['models']['left']['cherry'],c['models']['right']['cherry']
        lines.append(f"{name}: common cohort {len(c['row_ids'])} images across 39 classes; Cherry: {a['support']} images / {a['groups']} groups. "
            f"A recall {a['recall']:.3f}, E recall {b['recall']:.3f}; group means {a['mean_group_recall']:.3f}/{b['mean_group_recall']:.3f}. "
            'Both models exclude these known groups from training. This helps diagnose validation-composition effects but is post-hoc, tiny for Cherry, '
            'and cannot isolate leaf count from capture coverage, optimisation or added interventions.')
    lines+=['', '## Supplementary Cherry-only grouped CV','',
        'Three deterministic folds hold each of the 11 available author/source groups once. Every fold trains a fresh 39-class V1. '
        'Other class partitions stay fixed, so their repeated validation metrics are not full multiclass out-of-fold estimates. '
        'Fixed 15 epochs, StepLR at epoch 10 × .5, no early stopping, image sampler, no augmentation; final weights are scored, with no held-fold-driven LR/stopping/checkpoint choice. '
        'This fixed raw recipe differs from the selected E intervention and 15 epochs do not establish convergence.',
        '', '| Fold | Cherry images / groups | Training recall | Held image recall | Held group mean | Precision / F1 on full39 validation | Held CE |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in cv['folds']:lines.append(f"| {r['fold']} | {r['images']} / {r['groups']} | {r['Cherry_training_recall']:.3f} | {r['recall']:.3f} | {r['mean_group_recall']:.3f} | {r['precision']:.3f} / {r['f1']:.3f} | {r['cross_entropy']:.3f} |")
    lines+=['',f"OOF Cherry: {cv['images']} photos / {cv['author_source_groups']} author groups, image recall {cv['image_recall']:.3f}, "
        f"mean group recall {cv['mean_group_recall']:.3f}, lowest group recall {cv['minimum_group_recall']:.3f}, CE {cv['cross_entropy']:.3f}. "
        f"Conditional group-bootstrap 95% interval {cv['conditional_group_bootstrap_95_interval']}. "
        'This resamples observed source groups only; incomplete physical independence and small support limit interpretation. '
        'A degenerate all-correct bootstrap interval is not proof of perfect population recall. Pooled positive-only OOF precision/F1 are not estimable; use per-fold full39 metrics.',
        '', '| Author leaf | Held fold | Correct / photos | Recall |',
        '| --- | ---: | ---: | ---: |']
    for row in cv['group_results']:
        lines.append(f"| {row['author_leaf_id'].split(':::')[-1]} | {row['fold']} | {row['correct']} / {row['images']} | {row['recall']:.3f} |")
    lines+=['', '### Persistent hard leaf: diagnostic, never an optimisation target','',hard_summary,'',
        'Author leaf 63 is component 5891 and accounts for six of eleven E Cherry photos but only one of four groups. '
        'All E candidates and the one CV model holding it out are shown below. Other CV models trained on this group and are deliberately excluded. '
        'Fresh fits share training images; these are not independent acquisition replications. CV uses seed42, matching the initial random weights of E seed42 controls. The held CV model also has a shorter fixed raw recipe.',
        '', '| Candidate | Correct / photos | Recall | CE | High-probability errors (p≥.9) |',
        '| --- | ---: | ---: | ---: | ---: |']
    for row in stability:
        if row['group_id']==5891:
            lines.append(f"| {row['candidate']} | {row['correct']} / {row['images']} | {row['recall']:.3f} | {row['cross_entropy']:.3f} | {row['high_probability_errors']} |")
    lines+=['', 'All eleven source-group outcomes, including groups that succeed, remain in Cherry_group_stability.csv and cv_groups.csv. '
        'No additional transform, label edit, checkpoint choice or training trial is selected against these six photos.',
        f"In the folds that include leaf 63 in training, its in-sample correct/photo counts are {[(r['fold'],r['correct'],r['images']) for r in cv['hard_leaf_training_diagnostics']]}. "
        'These training-seen results describe fitting ability only and are not additional independent validation evidence.',
        '', '## Disease harm, reliability, robustness and compute','',
        'E_class_changes.csv reports every per-class recall/F1 change relative to the same E baseline. '
        'E_robustness.csv includes accuracy/macro-F1/ECE and Cherry group/image recall for clean, noise, blur, lighting and rotation. '
        'Severities: brightness multipliers .75/1.25; rotations ±15° with bilinear interpolation/reflection padding; 5×5 Gaussian blur σ=1 pixel; independent Gaussian RGB noise σ=.01/.03/.05 on [0,1] with clipping; outer 15% border replaced by .5 grey. Evaluation uses fixed seed 20261102 and batch 64. '
        'Reliability/confidence/error plots distinguish empirical softmax probabilities from calibrated confidence; none is claimed calibrated. '
        'False-healthy rates and diseased-to-background errors are separate. All support/undefined-class flags remain explicit.',
        f"All E candidates keep {winner['parameters']:,} parameters. Selected lean weight file for size measurement: {winner['inference_export_bytes']/2**20:.3f} MiB; "
        f"batch-1 latency: {winner['batch1_ms']:.3f} ms; batch-64 throughput: {winner['batch64_images_per_second']:.1f} images/s. No deployment is performed or approved. "
        'Timing is float32 forward-only, 10 warmups / 30 synchronised repeats, excluding decoding/transfers; serial GPU work, OS/thermals uncontrolled. '
        'Recorded training times sum update/train-eval/validation epoch durations and exclude startup, snapshots, checkpoint I/O and final restoration scoring. '
        'CV last.pt includes optimiser state; lean exports are used for comparable inference size.',
        '', '### Measured disease tradeoffs on the same E rows','',
        f"The selected recipe changes accuracy by {100*(winner_clean['accuracy']-baseline['accuracy']):+.3f} percentage points and macro-F1 by {winner_clean['macro_f1']-baseline['macro_f1']:+.5f} versus the fresh E baseline. "
        f"False-healthy predictions: {winner_clean['disease_status']['false_healthy_count']} of {winner_clean['disease_status']['diseased_support']} diseased images; diseased-to-background errors: {winner_clean['disease_status']['confusion'][1][2]}. "
        f"Clean global ECE is {winner_clean['ece']:.5f}; conditional Cherry ECE is {winner_record['cherry_conditions']['clean']['conditional_toplabel_ece']:.5f}. These measurements do not establish calibration.",
        '', '| Candidate | Disease | Recall | F1 | Support |', '| --- | --- | ---: | ---: | ---: |']
    for name,record in data['models'].items():
        for row in record['conditions']['clean']['per_class']:
            if row['name'] in weak_names:
                lines.append(f"| {name} | {row['name']} | {row['recall']:.3f} | {row['f1']:.3f} | {row['support']} |")
    lines+=['', 'Largest recall deteriorations of the selected seed42 recipe versus the same-protocol baseline (ties may include zero change):']
    for row in losses[:5]:
        lines.append(f"- {row['class']}: {100*row['recall_change']:+.2f} percentage points, F1 {row['F1_change']:+.4f}, support {row['support']}.")
    lines+=['', 'The augmentation factor is compared with the sampler control, rather than attributing its difference from image sampling to augmentation alone. Largest recall deteriorations in that one-factor comparison:']
    augmentation_harms=sorted((r for r in pairwise if r['candidate']=='E_geometry_colour42'),key=lambda r:r['recall_change'])
    for row in augmentation_harms[:5]:
        lines.append(f"- {row['class']}: {100*row['recall_change']:+.2f} percentage points, F1 {row['F1_change']:+.4f}, support {row['support']}.")
    lines+=['', 'Selected Cherry errors and source-group outcomes:', '',
        '```json',json.dumps(winner_record['cherry_conditions']['clean'],indent=2),'```',
        '', '| E candidate | Parameters | Lean checkpoint MiB | Batch1 ms | Batch64 images/s | Recorded training min |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        lines.append(f"| {row['candidate']} | {row['parameters']} | {row['inference_export_bytes']/2**20:.3f} | {row['batch1_ms']:.3f} | {row['batch64_images_per_second']:.1f} | {row['recorded_epoch_minutes']:.1f} |")
    lines+=['', '| Selected E condition | Macro-F1 | Change versus clean | Cherry recall | Cherry group mean |',
        '| --- | ---: | ---: | ---: | ---: |']
    for row in robust:
        if row['candidate']==selected['candidate']:
            lines.append(f"| {row['condition']} | {row['macro_f1']:.4f} | {row['macro_f1']-winner_clean['macro_f1']:+.4f} | {row['Cherry_recall']:.3f} | {row['Cherry_group_mean_recall']:.3f} |")
    lines+=['', 'The border-grey intervention is only a coarse background-sensitivity probe: it also changes any leaf at the image border. Synthetic noise, blur, rotation and lighting do not prove field generalisation. All severities and fixed perturbation seeds are recorded in the evaluator/source snapshot.',
        '', '## Training-only next-sampler feasibility — no additional fit','']
    feasibility=json.loads((ROOT/'sampler_feasibility/exposure.json').read_text())
    if feasibility['training_manifest_sha256']!=digest or feasibility['training_experiment_executed']:
        raise ValueError('Sampler feasibility must use the frozen training data without a new fit')
    lines+=[f"All policies preserve approximately {feasibility['policies'][0]['expected_Cherry_class_draws']:.2f} Cherry draws per epoch and the expected mass of every other class. "
        'Only verified training Cherry groups are redistributed; other within-class probabilities remain unchanged. '
        'No held-out image, CV result, prediction or quarantine/test row enters this calculation.',
        '', '| Within-Cherry policy | Each singleton draws | Each 22-photo leaf draws | Two-leaf share | Expected unique Cherry photos |',
        '| --- | ---: | ---: | ---: | ---: |']
    for row in feasibility['policies']:
        lines.append(f"| {row['policy']} | {row['expected_draws_each_single_image_group']:.2f} | {row['expected_draws_each_22_image_group']:.2f} | {100*row['fraction_from_two_22_image_groups']:.1f}% | {row['expected_unique_Cherry_photos_per_epoch']:.2f} |")
    lines+=['', 'An expected cap is not a hard realised-draw ceiling. For one specified singleton photo in one epoch, the probability of more than 16 draws is approximately .18% with the 2× cap, 6.13% with the 3× cap, and 97.53% under uncapped uniform leaves. These are not family-wise guarantees. '
        'Hard caps/quotas would change the sampling law and need separate specification. Source groups with one photo still supply one biological leaf and one captured view, regardless of repetition.',
        '', 'This is an analytically feasible, narrow intervention, not demonstrated generalisation repair. Capped redistribution can test whether the present domination by two leaves matters while retaining class mass, architecture, loss, augmentation and budget. '
        'More diverse identity-documented acquisitions address missing information more directly. The completed CV evidence must determine how strongly to prioritise the sampler hypothesis; no extra experiment is automatically launched.',
        '', '[Complete expected exposures, caps and uncertainty](../sampler_feasibility/report.md).',
        '', '## Diagnosis ranked by evidence','',
        '1. **Group-dependent generalisation with limited and concentrated source coverage: strongest evidence.** E fits all 49 training Cherry photos but misses one whole held-out leaf across seeds. '
        'The source-group OOF table tests other leaves too; its between-leaf variation prevents treating six photos as the entire problem. Two E leaves still supply 44/49 training views and dominate the class-aware draws. '
        'This identifies the failure structure and a data/weighting hypothesis, not proof that any particular sampler will repair it.',
        '2. **Acquisition/appearance coverage: plausible, not causally isolated.** A diagnosis documented tabletop-only training versus mixed outdoor/tabletop validation. '
        'E changes which captures are available; its hard leaf 63 was among the tabletop A training photos, so outdoor background alone cannot explain the remaining failure. '
        'Lighting, pose, scale, disease appearance and background are not separately controlled, and acquisition logs/independent field data are absent. Border masking changes foreground too.',
        '3. **Optimisation exposure and finite budget: possible contributors, partly tested.** More class exposure and the geometry/colour bundle did not recover Cherry on E; fixed-seed agreement weakens a seed-luck explanation. '
        'Within-class group dominance remains untested experimentally. CV has a shorter raw 15-epoch schedule and does not establish convergence; its scores are conditional on that recipe. '
        'No mapping/preprocessing/backend-only/BN-only explanation is supported by the completed checks, and strong training fit does not motivate adding capacity first.',
        '', '## Decision answers and limits','',
        '1. More distinct training groups: E and common-unseen evidence are exploratory. Changed validation/capture composition prevents a causal claim solely from higher E accuracy.',
        '2. Seed consistency: see the three fixed seed vectors above; all use four E validation groups.',
        '3. Sampling: compare E_sqrt_class42 if executed against E_baseline42 on identical validation rows. Naive global component sampling was rejected by training-only exposure analysis; class-stratified group sampling was not executed.',
        '4. Augmentation: A fullmixed improves corruption measures without resolving Cherry; the E geometry/colour intervention is separately recorded or skipped under its criterion. It does not create new physical leaves.',
        '5. Composition effects: use common-unseen diagnostics and the separately labelled11-group OOF study, with their small-support/recipe limitations.',
        '6. Other disease harm: inspect the complete changes table, including Cedar apple rust,Grape black rot,Tomato early blight and healthy-class errors; successful class repair must respect the predeclared harm bounds.',
        '7. Architecture: near-perfect training fit does not demonstrate a capacity shortage. No deeper/wider model was introduced; sufficiency for field generalisation is unproven.',
        '8. Uncertainty: unresolved identities elsewhere, four E groups, eleven CV groups, shared-source images, post-hoc protocol design and adaptive development analysis remain. Photos are not independent biological samples.',
        '9. Strongest defensible configuration: the selected E recipe/primaryseed above is a research candidate within E. A and CV scores are separate estimates; no combined leaderboard or perfect-recall claim is justified.',
        '10. Proposed next intervention for review: class-stratified within-class group sampling, using training identities only, could reduce domination by repeated views without lowering expected class exposure. This is justified as a narrow optimisation hypothesis, not a promised fix. Identity-documented diverse leaf/scene acquisition offers stronger coverage evidence. Any future validation analysis must disclose continued reuse of this exploratory partition; the current six hard photos cannot become a tuning objective. No further trial is initiated. True-source256resolution would require independent detail-loss evidence and roughly4×spatial cost; added architecture complexity remains unproven.',
        '', 'Vivaan owns architecture; Farhan data coordination; Zain training/evaluation. Local work was authorised; no teammate messages, commits, pushes or merges were made.',
        '', '## Figures and complete measured records','',
        '![Matched E control learning curves](E_controls_learning_curves.png)',
        '![Fixed-seed E learning curves](E_seed_learning_curves.png)',
        '![Cherry out-of-group recall](cherry_oof_groups.png)',
        f"![Selected E reliability](../E_development_evaluation/{selected['candidate']}_reliability.png)",
        f"![Selected E prediction probabilities](../E_development_evaluation/{selected['candidate']}_confidence.png)",
        '[E summary](E_summary.csv),[epochs](E_epochs.csv),[allclass metrics](E_per_class.csv),[class changes](E_class_changes.csv),[controlled pairwise class changes](E_pairwise_class_changes.csv),'
        '[robustness](E_robustness.csv),[CVfolds](cv_folds.csv),[CV epochs](cv_epochs.csv),[CVgroups](cv_groups.csv),[all Cherry group outcomes](Cherry_group_stability.csv),[seed aggregates](seed_aggregates.json).',
        '', '[CV fold0 full metrics](../cv_fold0_evaluation/metrics.json), [fold1](../cv_fold1_evaluation/metrics.json), [fold2](../cv_fold2_evaluation/metrics.json). '
        '[CV fold0 learning curves](../cv_fold0_evaluation/learning_curves.png), [fold1](../cv_fold1_evaluation/learning_curves.png), [fold2](../cv_fold2_evaluation/learning_curves.png).']
    # Adjacent literals above intentionally build paragraphs; actual data remain in CSV/JSON.
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    (output/'metrics.json').write_text(json.dumps({'E_manifest_sha256':digest,'selection':selected,'E_models':data['models'],
        'A_augmentation_reference':a_rows,'cv':cv,'seed_aggregates':aggregates,'group_stability':stability,
        'training_source_consistency':sources,'test_evaluated':False},indent=2)+'\n')
    print('PHASE6 DECISION REPORT COMPLETE',output/'report.md',flush=True)


if __name__=='__main__':main()
