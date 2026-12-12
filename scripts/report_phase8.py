"""Read saved development results, exact sampler replay, preservation and decision."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import torch
from torch.utils.data import DataLoader
from plant_disease_cnn.research.data import inspect_manifest,CachedImages
from plant_disease_cnn.research.sampling import cherry_cap3_weights,AuditedWeightedSampler,sampling_summary
from plant_disease_cnn.research.training import atomic_save
from scripts.prepare_phase7 import sha
from scripts.plot_v1 import plt,plot_all

ROOT=Path('artifacts/phase8')


def csv_write(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()})


def main():
    output=ROOT/'comparison';output.mkdir(exist_ok=False)
    meta,digest=inspect_manifest(ROOT/'cache');ids=meta['splits']['validation']
    newrun=ROOT/'native256_seed42';oldrun=Path('artifacts/phase7/cap3_seed42')
    neweval=json.loads((ROOT/'evaluation/metrics.json').read_text())
    oldeval=json.loads(Path('artifacts/phase7/evaluation/metrics.json').read_text())
    new=neweval['models']['native256_seed42'];old=oldeval['models']['cap3_seed42']
    runs=[('phase7_128',old,oldrun),('phase8_256',new,newrun)]
    for k in ('training','model','initial_state_sha256'):
        a=json.loads((oldrun/'configuration.json').read_text())[k];b=json.loads((newrun/'configuration.json').read_text())[k]
        assert a==b,(k,a,b)
    assert new['parameters']==1183239
    expected=cherry_cap3_weights(meta)[1]
    sampling=[];summaries=[];epochrows=[]
    for name,r,run in runs:
        history=json.loads((run/'report.json').read_text())['history'];g=torch.Generator().manual_seed(42)
        weights,theory=cherry_cap3_weights(meta);assert theory==expected
        sampler=AuditedWeightedSampler(weights,len(meta['splits']['train']),replacement=True,generator=g)
        loader=DataLoader(range(len(meta['splits']['train'])),batch_size=64,sampler=sampler,generator=g)
        stream=hashlib.sha256();draw_hashes=[]
        for epoch in history:
            for _ in loader:pass
            observed=sampling_summary(SimpleNamespace(ids=meta['splits']['train']),meta,sampler.last_draws,'sqrt_class_cherry_cap3')
            assert observed==epoch['training_sampling']
            raw=torch.tensor(sampler.last_draws,dtype=torch.int64).numpy().tobytes();stream.update(raw)
            draw_hashes.append(hashlib.sha256(raw).hexdigest())
            sampling.append({'model':name,'epoch':epoch['epoch'],**observed})
            epochrows.append({'model':name,'epoch':epoch['epoch'],'lr':epoch['lr'],
                **{split+'_'+metric:epoch[key][metric] for split,key in [('train','training_eval'),('validation','validation')] for metric in ('accuracy','macro_f1','loss')}})
        checkpoint=torch.load(run/'last.pt',map_location='cpu',weights_only=True)
        assert torch.equal(g.get_state(),checkpoint['loader_rng'])
        summaries.append({'model':name,**{k:r['conditions']['clean'][k] for k in ('accuracy','macro_f1','macro_precision','macro_recall','loss','top3_accuracy','top5_accuracy','ece')},
            'false_healthy':r['conditions']['clean']['disease_status']['false_healthy_count'],
            'Cherry_training_recall':r['cherry_training']['recall'],'Cherry_recall':r['cherry_conditions']['clean']['recall'],
            'Cherry_group_recall':r['cherry_conditions']['clean']['mean_group_recall'],
            'Cherry_CE':r['cherry_conditions']['clean']['cross_entropy'],
            'selected_epoch':r['selected_epoch'],'completed_epochs':len(history),
            'epoch_minutes':r['training_duration_seconds']/60,'checkpoint_bytes':r['checkpoint_bytes'],
            'draw_hashes':draw_hashes})
    prefix=min(len(summaries[0]['draw_hashes']),len(summaries[1]['draw_hashes']))
    assert summaries[0]['draw_hashes'][:prefix]==summaries[1]['draw_hashes'][:prefix]
    csv_write(output/'summary.csv',summaries);csv_write(output/'epochs.csv',epochrows);csv_write(output/'sampling.csv',sampling)
    perclass=[]
    for a,b in zip(old['conditions']['clean']['per_class'],new['conditions']['clean']['per_class']):
        perclass.append({'name':a['name'],'support':a['support'],'f1_128':a['f1'],'f1_256':b['f1'],
            'f1_delta':b['f1']-a['f1'],'recall_128':a['recall'],'recall_256':b['recall'],'recall_delta':b['recall']-a['recall']})
    csv_write(output/'per_class.csv',perclass)
    groups=[]
    for a,b in zip(old['cherry_conditions']['clean']['group_results'],new['cherry_conditions']['clean']['group_results']):
        assert a['group_id']==b['group_id']
        groups.append({'group_id':a['group_id'],'images':a['images'],'correct128':a['correct'],'correct256':b['correct'],
            'recall128':a['recall'],'recall256':b['recall']})
    csv_write(output/'Cherry_groups.csv',groups)
    perturb=[]
    for condition in new['conditions']:
        perturb.append({'condition':condition,'macro_f1_128':old['conditions'][condition]['macro_f1'],
            'macro_f1_256':new['conditions'][condition]['macro_f1'],
            'Cherry_recall_128':old['cherry_conditions'][condition]['recall'],'Cherry_recall_256':new['cherry_conditions'][condition]['recall']})
    csv_write(output/'robustness.csv',perturb)
    for p in (ROOT/'evaluation').glob('*_predictions.pt'):
        saved=torch.load(p,map_location='cpu',weights_only=True)
        assert saved['row_ids']==ids and saved['manifest_sha256']==digest
        assert saved['targets'].tolist()==[meta['labels'][i] for i in ids]
    predictions=torch.load(ROOT/'evaluation/native256_seed42_clean_predictions.pt',map_location='cpu',weights_only=True)
    dataset=CachedImages(ROOT/'cache',meta,'validation');leaf=[(i,row) for i,row in enumerate(ids) if meta['group_ids'][row]==5891]
    assert len(leaf)==6
    fig,axes=plt.subplots(2,3,figsize=(10,7));leafrows=[]
    for ax,(position,row) in zip(axes.flat,leaf):
        probs=predictions['probabilities'][position];pred=int(probs.argmax());pixels,_=dataset[position]
        ax.imshow(pixels.permute(1,2,0).numpy());ax.axis('off');ax.set_title(f"row {row}\n{meta['class_names'][pred]}\np(Cherry)={float(probs[6]):.4g}",fontsize=8)
        leafrows.append({'row':row,'prediction':meta['class_names'][pred],'p_Cherry':float(probs[6]),'max_probability':float(probs.max()),'correct':pred==6})
    fig.suptitle('Leaf 63: post-selection diagnostic only');fig.tight_layout();fig.savefig(output/'leaf63.png',dpi=150);plt.close(fig)
    csv_write(output/'leaf63.csv',leafrows)
    protected=json.loads((ROOT/'historical_hashes.json').read_text())
    assert all(sha(p)==h for p,h in protected.items())
    for registry in ['artifacts/phase6/preserved_phase5_artifact_hashes.json','artifacts/phase5/previous_artifact_hashes.json']:
        if Path(registry).exists():assert all(sha(p)==h for p,h in json.loads(Path(registry).read_text()).items())
    sourcehashes=json.loads((newrun/'source_hashes.json').read_text())['sha256']
    assert all(sha(p)==h for p,h in sourcehashes.items())
    tests=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-q'],capture_output=True,text=True)
    (ROOT/'final_tests.log').write_text(tests.stdout+'\n'+tests.stderr);assert tests.returncode==0
    # Paired plots use saved results only.
    paired={'models':{'phase7_128':old,'phase8_256':new}}
    atomic_save(paired,output/'metrics.json');plot_all(output)
    delta=new['conditions']['clean']['macro_f1']-old['conditions']['clean']['macro_f1']
    material=delta<-.005
    # Primary macro-F1 selection; lower CE, higher accuracy, control on exact tie.
    score=lambda r:(r['conditions']['clean']['macro_f1'],-r['conditions']['clean']['loss'],r['conditions']['clean']['accuracy'])
    preferred='phase8_256' if score(new)>score(old) else 'phase7_128'
    ch=new['cherry_conditions']['clean'];oldch=old['cherry_conditions']['clean']
    losses=sorted([r for r in perclass if r['f1_delta']<0],key=lambda r:r['f1_delta'])
    text=['# Phase 8 measured comparison — local optimisation concluded','',
        'One fresh seed42 native-resolution fit. Validation is repeatedly used and exploratory; test remains sealed.','',
        '| Metric | Phase7 128 | Phase8 256 |','| --- | ---: | ---: |']
    for k in ('accuracy','macro_f1','macro_precision','macro_recall','loss','top3_accuracy','top5_accuracy','ece','false_healthy','Cherry_training_recall','Cherry_recall','Cherry_group_recall','Cherry_CE','selected_epoch','completed_epochs','epoch_minutes','checkpoint_bytes'):
        text.append(f"| {k} | {summaries[0][k]:.6g} | {summaries[1][k]:.6g} |")
    text += ['',f'Provisional checkpoint under primary macro-F1 / lower CE / higher accuracy: **{preferred}**. Macro-F1 delta {delta:+.6f}; material decline below −.005: {material}.',
        '',f"Cherry recall {ch['recall']:.4f}, group mean {ch['mean_group_recall']:.4f}, precision {ch['precision']:.4f}, F1 {ch['f1']:.4f}, top5 {ch['top5_accuracy']:.4f}; old recall {oldch['recall']:.4f}.",
        f"Cherry incorrect mean maximum softmax probability {ch['incorrect_mean_max_probability']}; conditional ECE {ch['conditional_toplabel_ece']:.4f}. Misclassifications {ch['wrong_predictions']}. Probabilities are not certified calibrated.",
        '', '| Source group (5891 = leaf63) | Photos | Correct128 | Correct256 |','| --- | ---: | ---: | ---: |']
    text += [f"| {r['group_id']} | {r['images']} | {r['correct128']} | {r['correct256']} |" for r in groups]
    text += ['', 'Largest F1 regressions (all39 precision/recall/F1 and support are retained in evaluation/per_class.csv):']
    text += [f"- {r['name']}: F1 {r['f1_delta']:+.4f}; recall {r['recall_delta']:+.4f}; n={r['support']}" for r in losses[:8]]
    text += ['',f"Actual sampled row-index streams match across all {prefix} shared epochs; complete streams and loader RNG states replay exactly. All class/group expected probabilities unchanged.",
        '', 'Resolution interpretation: more detail, smaller relative receptive fields, altered feature statistics and greater compute change together. One reused validation partition cannot establish a causal detail mechanism or population benefit. The eleven Cherry photos are four groups; six photos are one leaf. Even a recovery of leaf63 is exploratory. More independently acquired, disease-verified Cherry leaves remain necessary.',
        '', 'Robustness: blur_sigma1 filenames at256 mean sigma2, radius4 (source-equivalent to sigma1/radius2 at128). Noise SD is identical in /255 intensity units, independently sampled at each resolution; it is not an identical source-noise realisation. Brightness factors and rotation angles match; interpolation grids differ. Synthetic robustness is not field validation. See robustness.csv.',
        '',f"Native source dimensions: {json.loads((ROOT/'source_audit.json').read_text())['source_dimensions']}. Non-square source images are bilinearly resized from originals, following the same square-resize policy; all development Cherry originals are256×256. Supplied resolution is not verified camera-native resolution.",
        '',f"Training time is recorded epoch time (excludes IO/startup); max30/CEstop policy unchanged, realised compute differs. Hardware Apple M4 Pro MPS float32, batch64. Batch1/64 timing: {new['benchmark']}. Forward-only, ten warmups/thirty synchronised repeats, decoding/transfers excluded. training_memory.json reports observed active/driver memory; these are lower bounds on transient peaks, not an instrumented peak. Feasibility observations separately retained.",
        '',f"Historical protected files unchanged: {len(protected)}; source snapshots unchanged: {len(sourcehashes)}; final CPU suite passes; explicit Metal256 resume check passed. Label/split/source checks pass; test/quarantine decoded rows0. Initial state matches Phase7; no learned control weights loaded. Partial preparation attempt1 is preserved: it stopped on a256×192 background image before training; source-size handling was corrected and all rows reverified.",
        '',f"Inference contract proposed for review: use {preferred}, RGB, saved square bilinear resize ({'256' if preferred=='phase8_256' else '128'}), float32 /255, no augmentation, model.eval(), fixed39 label order, raw logits; display softmax as model probability with validation limitations. Preserve both best/last checkpoints. No deployment has started.",
        '', 'No further fits, seeds, optimisations, commits, pushes or test scoring authorised. See integration_readiness.md.']
    (output/'report.md').write_text('\n'.join(text)+'\n')
    readiness='''# Integration readiness after final local CNN experiment

Implemented mandatory elements: custom PyTorch CNN from scratch, 39-output label contract, pinned real-data preparation, training/checkpointing, comprehensive development evaluation, code and research documentation. This is repository evidence, not external coursework acceptance.

Advanced capabilities: author/source-aware leakage repair, quarantine, grouped CV, capped exposure audits, exact CPU/Metal resumption fixtures, source/checkpoint provenance, calibration diagnostics, perturbation suites and computational benchmarking.

Mandatory deliverables still incomplete or unverified: active ClearML experiment tracking; Gradio inference interface; public Hugging Face Space; complete end-to-end integration/package acceptance; final report/demo/project-management evidence and final responsible-AI/AI-use submission. Local AI assistance disclosures exist but do not complete the full assessed deliverable. Verify ownership and status with teammates before integration. No external services were inspected or published.

Protocol E has22186train/4776validation/8319sealedtest plus20166quarantined rows (55447total), rather than approximate70/15/15. The teaching ratio is subordinate to keeping known related leaves out of multiple modelling partitions and preserving the already sealed test. Quarantine prevents relatives of test subjects from entering training/validation; it cannot be reassigned for a larger training set. There remain12932unresolved identities; author IDs and grouping do not certify complete physical/plant/acquisition independence. These effective sample sizes and limitations must accompany aggregate accuracy.

Recommended integration gate: review provisional selection and class harms, freeze the saved preprocessing/label/checkpoint hashes, then coordinate Zain's training/evaluation contract and Vivaan's model with integration owners. Define final independent evaluation before opening test. This report authorises no deployment or test scoring.

High-value optional work for later review: Grad-CAM with explanation limits, model comparison, probability/reliability visualisation, integration tests and reproducible inference packaging. No optional feature implemented here. More independent Cherry leaves remain a data priority; new training would require separate authorisation.
'''
    (output/'integration_readiness.md').write_text(readiness)
    atomic_save({'completed':True,'preferred':preferred,'macro_f1_delta':delta,'material_regression':material,
        'matched_sampling_epochs':prefix,'historical_files_unchanged':len(protected),'training_source_files_unchanged':len(sourcehashes),
        'tests_passed':True,'test_evaluated':False,'test_quarantine_pixels_decoded':0,
        'review_required':'Human scientific/visual review of figures and class harms; no further experiments or deployment'},ROOT/'verification.json')
    print('Measured Phase8 report complete; HARD STOP',flush=True)


if __name__=='__main__':main()
