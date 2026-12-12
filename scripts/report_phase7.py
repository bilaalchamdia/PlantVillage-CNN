"""Compare the single approved fit, audit exposure and preserve earlier phases."""

from collections import Counter
import ast
import csv
import difflib
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.sampling import AuditedWeightedSampler,cherry_cap3_weights,sqrt_class_weights,sampling_summary
from plant_disease_cnn.research.training import atomic_save
from scripts.plot_v1 import plt
from scripts.prepare_phase7 import ROOT,CACHE,sha


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def audit_sampling(metadata,directory,policy,output):
    config=json.loads((directory/'configuration.json').read_text());report=json.loads((directory/'report.json').read_text())
    ids=metadata['splits']['train'];labels=[metadata['labels'][i] for i in ids];n=len(ids)
    weights,expected=(cherry_cap3_weights(metadata) if policy=='sqrt_class_cherry_cap3' else sqrt_class_weights(labels))
    generator=torch.Generator().manual_seed(config['training']['seed'])
    sampler=AuditedWeightedSampler(weights,n,replacement=True,generator=generator)
    loader=DataLoader(range(n),batch_size=config['training']['batch_size'],sampler=sampler,generator=generator,num_workers=0)
    class_totals=Counter();group_totals=Counter();epoch_rows=[];max_photo=0
    for epoch in report['history']:
        for _ in loader:pass  # Index-only replay: no image data or model calls.
        replay=sampling_summary(SimpleNamespace(ids=ids),metadata,sampler.last_draws,policy)
        if replay!=epoch['training_sampling']:raise ValueError('Actual sampling audit differs from exact RNG replay')
        observed=epoch['training_sampling'];confusion=epoch['training_update']['confusion']
        if observed['class_draw_counts']!=[sum(row) for row in confusion] or observed['draws']!=n:
            raise ValueError('Observed draws differ from training labels/counts')
        for c,count in enumerate(observed['class_draw_counts']):class_totals[c]+=count
        group_totals.update(observed['cherry_component_draws'])
        max_photo=max(max_photo,max(observed.get('cherry_image_draws',{}).values(),default=0))
        epoch_rows.append({'epoch':epoch['epoch'],'Cherry_draws':sum(observed['cherry_component_draws'].values()),
            'Cherry_group_draws':observed['cherry_component_draws'],
            'Cherry_photo_draws':observed.get('cherry_image_draws'),
            'unique_images':observed['unique_images'],'class_draw_counts':observed['class_draw_counts']})
    final=torch.load(directory/'last.pt',weights_only=True,map_location='cpu')
    if not torch.equal(generator.get_state(),final['loader_rng']):raise ValueError('Final sampler RNG state differs')
    t=len(report['history']);cherry=metadata['class_names'].index('Cherry___Powdery_mildew')
    class_rows=[]
    for c,name in enumerate(metadata['class_names']):
        p=expected['expected_class_probabilities'][c];mean=n*p;sd=math.sqrt(t*n*p*(1-p))
        class_rows.append({'policy':policy,'class':name,'training_images':labels.count(c),'epochs':t,
            'expected_per_epoch':mean,'observed_total':class_totals[c],'observed_mean_per_epoch':class_totals[c]/t,
            'binomial_total_z':(class_totals[c]-t*mean)/sd})
    counts=Counter(metadata['group_ids'][i] for i in ids if metadata['labels'][i]==cherry)
    leaf=json.loads(Path(metadata['provenance']['lineage']['path']).read_text())['records']
    conditional=({r['group_id']:r['conditional_probability'] for r in expected['cherry_groups']} if policy=='sqrt_class_cherry_cap3'
                 else {g:k/sum(counts.values()) for g,k in counts.items()})
    group_rows=[]
    for group,k in sorted(counts.items()):
        row=next(i for i in ids if metadata['group_ids'][i]==group and metadata['labels'][i]==cherry)
        p=expected['expected_class_probabilities'][cherry]*conditional[group];mean=n*p;sd=math.sqrt(t*n*p*(1-p))
        group_rows.append({'policy':policy,'group_id':group,'author_leaf_id':leaf[row]['author_leaf_ids'][0],
            'training_photos':k,'epochs':t,'expected_per_epoch':mean,'observed_total':group_totals[str(group)],
            'observed_mean_per_epoch':group_totals[str(group)]/t,
            'observed_fraction_of_Cherry':group_totals[str(group)]/sum(group_totals.values()),
            'binomial_total_z':(group_totals[str(group)]-t*mean)/sd})
    write_csv(output/(policy+'_epoch_draws.csv'),epoch_rows)
    return {'classes':class_rows,'groups':group_rows,'completed_epochs':t,
        'exact_index_sampler_replay_passed':True,'final_loader_rng_equal':True,
        'maximum_observed_single_photo_draws_in_one_epoch':max_photo if policy=='sqrt_class_cherry_cap3' else None,
        'draw_cap_note':'3x bounds expected repetition, not observed per-epoch counts. Binomial z scores are audit descriptions, not multiple-testing or independence guarantees.'}


def learning_plot(control,new,output):
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(1,3,figsize=(14,4.2));handles=[]
    for name,record,colour in [('E class sampler',control,'tab:blue'),('Capped3x Cherry groups',new,'tab:orange')]:
        history=json.loads((Path(record['run_directory'])/'report.json').read_text())['history']
        x=[e['epoch'] for e in history]
        for ax,key in zip(axes,('loss','accuracy','macro_f1')):
            ax.plot(x,[e['training_eval'][key] for e in history],ls='--',color=colour,alpha=.7)
            ax.plot(x,[e['validation'][key] for e in history],color=colour)
            ax.set(xlabel='Epoch',ylabel={'loss':'Cross-entropy (log scale)','accuracy':'Accuracy','macro_f1':'Macro-F1'}[key]);ax.grid(alpha=.2)
        point=next(e for e in history if e['epoch']==record['selected_epoch'])
        axes[2].scatter([point['epoch']],[point['validation']['macro_f1']],color=colour,marker='*',s=90)
        handles.append(Line2D([0],[0],color=colour,label=name))
    axes[0].set_yscale('log')
    handles+=[Line2D([0],[0],color='.3',ls='--',label='Clean training evaluation'),
        Line2D([0],[0],color='.3',label='Validation'),Line2D([0],[0],color='.3',marker='*',ls='None',label='Macro-F1 checkpoint')]
    fig.suptitle('One-factor comparison: identical E partition, seed42 and initial weights',fontsize=12)
    fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,fontsize=9)
    fig.tight_layout(rect=(0,.16,1,.94));fig.savefig(output/'learning_curves.png',dpi=180);plt.close(fig)


def main():
    torch.set_num_threads(8)
    state=json.loads((ROOT/'pipeline_status.json').read_text())
    if not state.get('completed') or state['stage']!='single_experiment_complete':raise ValueError('Finish the single fit and its evaluation')
    output=ROOT/'comparison';output.mkdir(exist_ok=False)
    registration=json.loads((ROOT/'preregistration.json').read_text());metadata,digest=inspect_manifest(CACHE)
    if digest!=registration['manifest_sha256']:raise ValueError('Frozen E manifest changed')
    control_dir=Path(registration['control_run']);new_dir=ROOT/'cap3_seed42'
    control=json.loads(Path(registration['control_evaluation']).read_text())['models']['E_sqrt_class42']
    evaluated=json.loads((ROOT/'evaluation/metrics.json').read_text())
    if not evaluated.get('completed') or evaluated['manifest_sha256']!=digest:raise ValueError('Evaluation incomplete or changed partition')
    new=evaluated['models']['cap3_seed42'];a=control['conditions']['clean'];b=new['conditions']['clean']
    ac=control['cherry_conditions']['clean'];bc=new['cherry_conditions']['clean']
    old_config=json.loads((control_dir/'configuration.json').read_text());new_config=json.loads((new_dir/'configuration.json').read_text())
    changes=[k for k in old_config['training'] if old_config['training'][k]!=new_config['training'][k]]
    if changes!=['sampling_policy']:raise ValueError('More than sampling policy changed')
    for key in ('model','manifest_sha256','preprocessing','selection_policy','scheduler_details','device','torch_version','split_counts'):
        if old_config[key]!=new_config[key]:raise ValueError('Control mismatch '+key)
    if (not new_config['fresh_initialisation'] or new_config['resume_source'] is not None
            or new_config['initial_state_sha256']!=registration['expected_initial_state_sha256']):raise ValueError('Not the approved fresh initial weights')
    if sha(control_dir/'best.pt')!=registration['control_checkpoint_sha256']:raise ValueError('Control checkpoint changed')
    for key in ('plant_disease_cnn/v1.py','plant_disease_cnn/model.py','plant_disease_cnn/coursework.py','plant_disease_cnn/research/data.py','plant_disease_cnn/research/metrics.py'):
        if sha(control_dir/'source'/key)!=sha(new_dir/'source'/key):raise ValueError('Model/data/metric implementation changed')
    old_training=(control_dir/'source/plant_disease_cnn/research/training.py').read_text()
    new_training=(new_dir/'source/plant_disease_cnn/research/training.py').read_text()
    step=lambda source:ast.dump(next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='run_epoch'))
    if step(old_training)!=step(new_training):raise ValueError('Training/evaluation step algorithm changed')
    differences=[]
    for name in ('training.py','sampling.py'):
        relative=Path('plant_disease_cnn/research')/name
        differences+=list(difflib.unified_diff((control_dir/'source'/relative).read_text().splitlines(True),
            (new_dir/'source'/relative).read_text().splitlines(True),fromfile='control/'+str(relative),tofile='cap3/'+str(relative)))
    (output/'implementation_diff.patch').write_text(''.join(differences))
    history=json.loads((new_dir/'report.json').read_text())['history']
    selected=max(history,key=lambda e:(e['validation']['macro_f1'],-e['validation']['loss'],e['validation']['accuracy']))
    if selected['epoch']!=new['selected_epoch']:raise ValueError('Checkpoint selection differs from original rule')
    labels=metadata['class_names'];cherry=labels.index('Cherry___Powdery_mildew')
    lineage=json.loads(Path(metadata['provenance']['lineage']['path']).read_text())['records']
    group_rows=[]
    for x,y in zip(ac['group_results'],bc['group_results']):
        if x['group_id']!=y['group_id'] or x['images']!=y['images']:raise ValueError('Validation groups changed')
        row=next(i for i in metadata['splits']['validation'] if metadata['group_ids'][i]==x['group_id'])
        group_rows.append({'group_id':x['group_id'],'author_leaf_id':lineage[row]['author_leaf_ids'][0],
            'photos':x['images'],'control_correct':x['correct'],
            'cap3_correct':y['correct'],'control_recall':x['recall'],'cap3_recall':y['recall'],'recall_change':y['recall']-x['recall']})
    class_rows=[]
    for x,y in zip(a['per_class'],b['per_class']):
        if x['name']!=y['name'] or x['support']!=y['support']:raise ValueError('Validation classes changed')
        class_rows.append({'class':x['name'],'support':x['support'],'control_precision':x['precision'],
            'cap3_precision':y['precision'],'control_recall':x['recall'],'cap3_recall':y['recall'],
            'recall_change':y['recall']-x['recall'],'control_F1':x['f1'],'cap3_F1':y['f1'],'F1_change':y['f1']-x['f1'],
            'cap3_precision_undefined':y['precision_undefined'],'cap3_F1_undefined':y['f1_undefined']})
    write_csv(output/'per_class_comparison.csv',class_rows);write_csv(output/'validation_groups.csv',group_rows)
    audits={name:audit_sampling(metadata,path,policy,output) for name,path,policy in (
        ('control',control_dir,'sqrt_class'),('cap3',new_dir,'sqrt_class_cherry_cap3'))}
    old_history=json.loads((control_dir/'report.json').read_text())['history']
    class_count_prefix_identical=all(x['training_sampling']['class_draw_counts']==y['training_sampling']['class_draw_counts']
        for x,y in zip(old_history,history))
    write_csv(output/'class_exposure.csv',audits['control']['classes']+audits['cap3']['classes'])
    write_csv(output/'training_group_exposure.csv',audits['control']['groups']+audits['cap3']['groups'])
    theory=json.loads((new_dir/'sampling_policy.json').read_text());registered=json.loads((ROOT/'theoretical_sampling.json').read_text())
    if theory!=registered:raise ValueError('Executed sampler differs from registered theory')
    reference=json.loads((control_dir/'sampling_policy.json').read_text())
    if max(abs(x-y) for x,y in zip(theory['expected_class_probabilities'],reference['expected_class_probabilities']))>1e-12:
        raise ValueError('Class expected exposure changed')
    epoch_rows=[]
    for name,record in [('control',control),('cap3',new)]:
        for e in json.loads((Path(record['run_directory'])/'report.json').read_text())['history']:
            epoch_rows.append({'run':name,'epoch':e['epoch'],'lr':e['lr'],'training_update_CE':e['training_update']['loss'],
                'clean_train_CE':e['training_eval']['loss'],'validation_CE':e['validation']['loss'],
                'train_accuracy':e['training_eval']['accuracy'],'validation_accuracy':e['validation']['accuracy'],
                'validation_macro_f1':e['validation']['macro_f1'],'Cherry_train_recall':e['training_eval']['per_class'][cherry]['recall'],
                'Cherry_validation_recall':e['validation']['per_class'][cherry]['recall']})
    write_csv(output/'epochs.csv',epoch_rows);learning_plot(control,new,output)
    saved=torch.load(ROOT/'evaluation/cap3_seed42_clean_predictions.pt',weights_only=True)
    if saved['row_ids']!=metadata['splits']['validation'] or saved['targets'].tolist()!=[metadata['labels'][i] for i in saved['row_ids']]:
        raise ValueError('Prediction labels or row membership changed')
    if b['total']!=len(saved['row_ids']) or b['correct']!=int((saved['probabilities'].argmax(1)==saved['targets']).sum()):
        raise ValueError('Validation accuracy/count mismatch')
    prediction_files=[]
    for path in (ROOT/'evaluation').glob('*_predictions.pt'):
        payload=torch.load(path,weights_only=True)
        if payload['manifest_sha256']!=digest or payload['row_ids']!=metadata['splits']['validation']:
            raise ValueError('Unexpected prediction partition')
        if payload['targets'].tolist()!=[metadata['labels'][i] for i in payload['row_ids']]:raise ValueError('Prediction labels differ')
        prediction_files.append(str(path))
    if (CACHE/'pixels.uint8').stat().st_size!=registration['pixel_storage']['size'] or str((CACHE/'pixels.uint8').resolve())!=registration['pixel_storage']['path']:
        raise ValueError('Original pixel storage changed')
    for name in ('preserved_phase6_hashes.json',):
        protected=json.loads((ROOT/name).read_text())
        bad=[p for p,h in protected.items() if sha(p)!=h]
        if bad:raise ValueError('Protected Phase6 result changed: '+str(bad))
    historical=[]
    for path in ('artifacts/phase6/preserved_phase5_artifact_hashes.json','artifacts/phase5/previous_artifact_hashes.json','artifacts/phase4_integrity/prior_hashes.json'):
        checks=json.loads(Path(path).read_text())
        if any(sha(p)!=h for p,h in checks.items()):raise ValueError('Earlier historical artifact changed')
        historical.append({'snapshot':path,'files':len(checks),'unchanged':True})
    tests=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-q'],capture_output=True,text=True)
    (ROOT/'final_tests.log').write_text(tests.stdout+'\n'+tests.stderr)
    if tests.returncode:raise RuntimeError('Final tests failed')
    positive=(bc['recall']>ac['recall'] and bc['mean_group_recall']>ac['mean_group_recall']
        and all(g['recall_change']>=-1e-8 for g in group_rows)
        and b['macro_f1']>=a['macro_f1']-registration['success_review']['macro_f1_maximum_material_decline'])
    regressions=sorted((r for r in class_rows if r['F1_change']<0),key=lambda r:r['F1_change'])
    summaries=[]
    for name,r in [('E control',control),('Phase7 cap3',new)]:
        m=r['conditions']['clean'];c=r['cherry_conditions']['clean']
        summaries.append({'run':name,'accuracy':m['accuracy'],'macro_f1':m['macro_f1'],'macro_precision':m['macro_precision'],
            'macro_recall':m['macro_recall'],'validation_CE':m['loss'],'top3':m['top3_accuracy'],'top5':m['top5_accuracy'],
            'Cherry_training_recall':r['cherry_training']['recall'],'Cherry_recall':c['recall'],
            'Cherry_group_mean':c['mean_group_recall'],'Cherry_F1':c['f1'],'Cherry_CE':c['cross_entropy'],
            'false_healthy':m['disease_status']['false_healthy_count'],'selected_epoch':r['selected_epoch'],
            'completed_epochs':audits['control' if name=='E control' else 'cap3']['completed_epochs'],
            'recorded_training_minutes':r['training_duration_seconds']/60})
    write_csv(output/'summary.csv',summaries)
    result={'manifest_sha256':digest,'only_training_change':changes,'control':control,'cap3':new,'exposure_audits':audits,
        'validation_groups':group_rows,'per_class_changes':class_rows,'positive_under_prospective_review_rule':positive,
        'macro_f1_change':b['macro_f1']-a['macro_f1'],'accuracy_change':b['accuracy']-a['accuracy'],
        'historical_artifacts_preserved':historical,'protected_phase6_files':len(protected),
        'initial_state_matched':True,'training_step_algorithm_unchanged':True,'exact_sampler_replays_passed':True,'test_evaluated':False,
        'actual_class_counts_identical_over_shared_epoch_prefix':class_count_prefix_identical,
        'validation_prediction_files_checked':prediction_files,
        'full_leaf_independence_certified':False,'additional_training_started':False}
    atomic_save(result,output/'metrics.json')
    lines=['# Phase 7: one controlled Cherry group-balancing experiment','',
        '**Exploratory after Phase6; same E partition, source identities and all39 classes. Test remains unscored.**','',
        '| Run | Accuracy | Macro-F1 | Cherry train recall | Cherry held recall | Mean group recall | Cherry F1 | Val CE | False healthy | Best / trained epochs |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in summaries:lines.append(f"| {r['run']} | {100*r['accuracy']:.3f}% | {r['macro_f1']:.5f} | {r['Cherry_training_recall']:.3f} | {r['Cherry_recall']:.3f} | {r['Cherry_group_mean']:.3f} | {r['Cherry_F1']:.3f} | {r['validation_CE']:.5f} | {r['false_healthy']} | {r['selected_epoch']} / {r['completed_epochs']} |")
    lines+=['',f"Macro-F1 change {b['macro_f1']-a['macro_f1']:+.5f}; accuracy change {100*(b['accuracy']-a['accuracy']):+.3f} percentage points. "
        'Only sampling policy changed. AdamW .001/wd.01, batch64, seed42, Plateau2×.5, CE early-stop6, maximum30epochs, augmentation off, same V1/preprocessing and macro-F1/lowerCE/accuracy/earlier-epoch checkpoint rule. '
        'Fresh initial hash matches the control; no fitted checkpoint was loaded. Actual epoch counts can differ under the same loss-stopping policy.',
        '', '## All four held-out groups','', '| Author leaf / source group | Photos | Control correct | Cap3 correct | Recall change |',
        '| --- | ---: | ---: | ---: | ---: |']
    for r in group_rows:lines.append(f"| {r['author_leaf_id'].split(':::')[-1]} / {r['group_id']} | {r['photos']} | {r['control_correct']} | {r['cap3_correct']} | {r['recall_change']:+.3f} |")
    lines+=['', 'Group5891 is author leaf63. Counts refer to photos; the four author/source groups are the limited subject units. No changes to validation membership, labels, source pixels, test or quarantine.',
        '', '## Sampling: expected versus observed','',
        'All39 class expected masses match the control within1e-12. Expected Cherry draws remain182.02/epoch. '
        'The new policy redistributes only within verified Cherry training groups; the multiplier3 was fixed from the earlier training-only analysis, without consulting the failing photos. '
        'Both the old and new samplers replay exactly from their saved seed/loader states using index-only CPU datasets, matching every recorded epoch audit and final RNG state.',
        '', f"Actual class draw counts are identical over the shared epoch prefix: {class_count_prefix_identical}. Expected masses are preserved regardless of stochastic realisations. "
        f"Observed means use {audits['control']['completed_epochs']} control epochs and {audits['cap3']['completed_epochs']} cap3 epochs.",
        '', '| Training source group | Photos | Cap3 expected / epoch | Cap3 observed / epoch | Control observed / epoch | Cap3 observed total |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    old_groups={r['group_id']:r for r in audits['control']['groups']}
    for r in audits['cap3']['groups']:lines.append(f"| {r['author_leaf_id'].split(':::')[-1]} / {r['group_id']} | {r['training_photos']} | {r['expected_per_epoch']:.2f} | {r['observed_mean_per_epoch']:.2f} | {old_groups[r['group_id']]['observed_mean_per_epoch']:.2f} | {r['observed_total']} |")
    lines+=['',f"Maximum recorded repetitions of one Cherry photo in one epoch: {audits['cap3']['maximum_observed_single_photo_draws_in_one_epoch']}. "
        'This does not violate an expected cap:3× bounds the mean, not a hard realised maximum. Class/group expected counts, observed counts, descriptive binomial residuals and every epoch/photo draw count are retained in the CSVs.',
        '', '## Regressions and probability/robustness limits','',
        'Every class F1/recall/precision change and support is in per_class_comparison.csv. The largest F1 decreases are:']
    for r in regressions[:8]:lines.append(f"- {r['class']}: F1 {r['F1_change']:+.4f}, recall {100*r['recall_change']:+.2f}pp, support {r['support']}.")
    if not regressions:lines.append('No per-class F1 regressions were observed at the selected checkpoints; supports and all differences remain recorded.')
    lines += ['',f"False healthy: {a['disease_status']['false_healthy_count']}→{b['disease_status']['false_healthy_count']} of {b['disease_status']['diseased_support']} diseased validation images. "
        f"Global ECE {a['ece']:.5f}→{b['ece']:.5f}; conditional Cherry ECE {ac['conditional_toplabel_ece']:.4f}→{bc['conditional_toplabel_ece']:.4f}. "
        'Probabilities are uncalibrated softmax outputs. Full fixed synthetic perturbation metrics and reliability plots are retained in ../evaluation; no field-generalisation claim follows.',
        '', '## Decision and next step for review','']
    if positive:
        lines+=['The selected checkpoint improves Cherry photo and equal-group recall without losing recall on the other held groups or crossing the prospective .005 macro-F1 decline threshold. '
            'Because the other three groups were already perfect in the control, the gain is confined to the one previously failing group; it is not evidence of gains across multiple new biological subjects. '
            'This is a promising single-fit exploratory result, not proof of population improvement. All other-class regressions still require review.',
            'Propose only: fresh seeds7/2026 with this exact frozen policy, compared with their existing E sampler controls; then prospectively fixed group-aware evaluation with final weights and no held-label-driven stopping/checkpoint choice. '
            'New identity-documented independent Cherry leaf/scene acquisitions provide stronger evidence than repeatedly using the already examined E/CV groups. No replication or evaluation-training grid has started.']
    else:
        lines+=['The selected checkpoint does not meet the prospective combined Cherry repair / macro-F1 criterion. Verified exposure redistribution alone has not established a generalisation repair. '
            'Any partial metric improvement or deterioration must be interpreted with the table rather than described as a fix.',
            'Additional independently sourced, identity-documented Cherry leaves with diverse capture/disease appearances are now the most defensible next step. '
            'Further repetitions of these seven leaves cannot supply missing biological coverage. No automatic augmentation, loss, resolution, capacity or seed grid follows this result.']
    lines+=['', 'Four reused exploratory validation groups, a single seed, incomplete identities elsewhere and post-hoc intervention choice limit causal and generalisation claims. '
        'Existing evidence supports class-specific generalisation failure rather than adding capacity first; acquisition/appearance causes remain unisolated.',
        '',f"All {len(protected)} protected Phase6 files and prior historical snapshots are unchanged. Final regression checks pass; the separately executed MPS and CPU synthetic BN/dropout/optimizer/sampler resumption tests are exact. "
        'Sampler weights/theory, RNG/optimizer/scheduler/BN states, source/environment snapshots and all results are saved. V1 is not deployed or frozen. No commits, pushes or teammate messages. '
        'Vivaan owns architecture; sampler changes belong to Zain’s training/evaluation coordination.',
        '', '![Matched learning curves](learning_curves.png)','',
        '[Summary](summary.csv), [all39 class changes](per_class_comparison.csv), [validation groups](validation_groups.csv), '
        '[training group exposure](training_group_exposure.csv), [all-class exposure](class_exposure.csv), [epochs](epochs.csv).']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    sources=[*Path('plant_disease_cnn').rglob('*.py'),*Path('scripts').glob('*.py'),*Path('tests').glob('*.py')]
    atomic_save({str(p):sha(p) for p in sorted(sources)},ROOT/'delivery_source_hashes.json')
    atomic_save({'stage':'phase7_report_complete','completed':True,'test_evaluated':False,
        'positive_under_prospective_review_rule':positive,'additional_training_started':False,
        'report':str(output/'report.md'),'visual_review_pending':True},ROOT/'finalization_status.json')
    print('PHASE7 SINGLE-EXPERIMENT REPORT COMPLETE',output/'report.md',flush=True)


if __name__=='__main__':main()
