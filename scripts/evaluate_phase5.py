"""Comprehensive qualified-protocol validation; sealed test is never loaded."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from plant_disease_cnn import CNNConfig, COURSEWORK_CLASS_NAMES
from plant_disease_cnn.research.data import CachedImages, inspect_manifest
from plant_disease_cnn.research.metrics import classification_metrics
from plant_disease_cnn.research.cherry import cherry_metrics
from plant_disease_cnn.research.training import choose_device, make_model, atomic_save
from scripts.evaluate_v1 import perturb, benchmark

DEVELOPMENT_CONDITIONS = ['clean','brightness:0.75','brightness:1.25','rotation:-15',
                          'rotation:15','blur_sigma1','border15pct_gray',
                          'noise_std0.01','noise_std0.03','noise_std0.05']


def collect(model, loader, device, condition):
    model.eval(); probabilities=[]; targets=[]; losses=[]
    rng=torch.Generator().manual_seed(20261102)
    with torch.inference_mode():
        for pixels, labels in loader:
            images=perturb(pixels.to(device,dtype=torch.float32)/255,condition,rng)
            logits=model(images)
            if not torch.isfinite(logits).all(): raise ValueError('Non-finite inference logits')
            losses.append(F.cross_entropy(logits,labels.to(device),reduction='none').cpu())
            probabilities.append(logits.softmax(1).cpu());targets.append(labels)
    probs, labels, nll=torch.cat(probabilities),torch.cat(targets),torch.cat(losses)
    if len(labels)!=len(loader.dataset): raise ValueError('Incomplete evaluation')
    metrics=classification_metrics(probs,labels);metrics['loss']=nll.mean().item()
    return metrics,probs,labels,nll


def cohort_metrics(probabilities, labels, nll, positions):
    if not positions:
        return {'total':0,'undefined':True,'reason':'Empty provenance cohort'}
    index=torch.tensor(positions,dtype=torch.long)
    result=classification_metrics(probabilities[index],labels[index]);result['loss']=nll[index].mean().item()
    present=[r for r in result['per_class'] if r['support']>0]
    result['classes_with_support']=len(present)
    result['supported_class_macro_f1']=sum(r['f1'] for r in present)/len(present)
    result['supported_class_macro_recall']=sum(r['recall'] for r in present)/len(present)
    result['scope']='Supplementary provenance slice; not an independent full-39-class benchmark. Fixed-39 macro metrics include absent classes as zero; supported-class summaries explicitly omit classes without support.'
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=Path('artifacts/phase5/cache'))
    parser.add_argument('--checkpoint',action='append',required=True,help='NAME=PATH; repeat for each completed run')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='mps')
    parser.add_argument('--suite',choices=('clean','development','reserved'),default='development')
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError('Preserve previous evaluations')
    metadata,digest=inspect_manifest(args.cache)
    if not metadata.get('research_training_ready'): raise ValueError('Use the accepted research protocol')
    candidates={}
    for value in args.checkpoint:
        name,path=value.split('=',1)
        if not name.replace('_','').isalnum() or name in candidates: raise ValueError('Invalid or duplicate name')
        candidates[name]=Path(path)
    conditions=['clean'] if args.suite=='clean' else DEVELOPMENT_CONDITIONS
    if args.suite=='reserved':
        frozen=json.loads(Path('artifacts/phase5/final_selection_freeze.json').read_text())
        for name,path in candidates.items():
            if frozen['stress_candidates'].get(name)!=hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError('Stress evaluation requires pre-frozen candidates')
        conditions=['noise_std0.065']
    device=choose_device(args.device);torch.set_num_threads(8)
    loader=DataLoader(CachedImages(args.cache,metadata,'validation'),batch_size=64,shuffle=False)
    train_loader=DataLoader(CachedImages(args.cache,metadata,'train'),batch_size=64,shuffle=False)
    lineage=json.loads(Path(metadata['provenance']['lineage']['path']).read_text())
    identity={r['row']:r for r in lineage['records']}
    cohort_sets={name:set(rows) for name,rows in metadata['cohorts'].items()}
    cohorts={name:[p for p,row in enumerate(metadata['splits']['validation']) if row in rows]
             for name,rows in cohort_sets.items()}
    cohorts['namespace_reconciled_validation']=[p for p,row in enumerate(metadata['splits']['validation'])
                                               if identity[row]['status']=='author_namespace_reconciled']
    result={'manifest_sha256':digest,'provenance_protocol_identifier':metadata['research_protocol']['identifier'],
            'validation_size':len(loader.dataset),'validation_row_ids':metadata['splits']['validation'],
            'suite':args.suite,'device':str(device),'torch_version':str(torch.__version__),
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'robustness_seed':20261102,'test_evaluated':False,'models':{},
            'limitations':metadata['research_protocol']['limitations']+[
                'Synthetic perturbations do not establish real-world field generalisation',
                'Border masking is sensitivity analysis, not causal background removal',
                'Softmax probabilities are not assumed calibrated; ECE depends on binning and sample support'],
            'benchmark_method':'Forward-only float32 zero input, batch 1/64, ten warmups and 30 synchronised repetitions, excludes decoding/transfers; serial model timing without concurrent project training'}
    try:result['hardware']=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    except (OSError,subprocess.SubprocessError):result['hardware']=platform.machine()
    args.output.mkdir(parents=True)
    for name,path in candidates.items():
        saved=torch.load(path,map_location='cpu',weights_only=True)
        if saved['manifest_sha256']!=digest or tuple(saved['class_names'])!=COURSEWORK_CLASS_NAMES:
            raise ValueError('Checkpoint data contract mismatch')
        model=make_model(saved['model_type'],CNNConfig.from_dict(saved['model_config']),
                         allow_custom_architecture=saved.get('allow_custom_architecture',False)).to(device)
        model.load_state_dict(saved['model_state_dict'],strict=True);model.eval()
        buffers={k:v.detach().cpu().clone() for k,v in model.named_buffers()}
        source=Path(saved.get('calibration',{}).get('source_checkpoint_path',path))
        report=json.loads((source.parent/'report.json').read_text())
        if not report.get('completed'): raise ValueError('Evaluate completed training runs only')
        record={'checkpoint_path':str(path.resolve()),'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'scored_checkpoint_kind':saved.get('checkpoint_kind','inference'),
                'checkpoint_bytes':path.stat().st_size,'parameters':sum(p.numel() for p in model.parameters()),
                'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
                'selected_epoch':saved['epoch'],'run_directory':str(source.parent.resolve()),
                'training_duration_seconds':sum(r['duration_seconds'] for r in report['history']),
                'training_duration_method':'Sum of recorded update, train-eval and validation epoch durations; excludes startup, snapshots, checkpoint serialization/IO and final restoration scoring; BN refresh separate',
                'model_config':saved['model_config'],'calibration':saved.get('calibration'),
                'conditions':{},'cohorts':{}}
        export=args.output/f'{name}_inference.pt'
        torch.save({**{key:saved[key] for key in ('model_type','model_config','model_state_dict','class_names','preprocessing',
                     'manifest_sha256','dataset_revision','epoch','allow_custom_architecture') if key in saved},
                    'research_protocol':metadata['research_protocol'],
                    'complete_physical_leaf_independence_certified':False},export)
        record['inference_export_bytes']=export.stat().st_size
        if args.suite!='reserved':
            record['training_clean'],train_probs,train_targets,train_nll=collect(model,train_loader,device,'clean')
            record['cherry_training']=cherry_metrics(train_probs,train_targets,train_nll,metadata['splits']['train'],metadata,record['training_clean'])
        for condition in conditions:
            metrics,probs,labels,nll=collect(model,loader,device,condition)
            if (condition=='clean' and not saved.get('calibration')
                    and metrics['confusion']!=next(e['validation']['confusion'] for e in report['history'] if e['epoch']==saved['epoch'])):
                raise RuntimeError('Reloaded raw checkpoint differs from recorded best validation predictions')
            record['conditions'][condition]=metrics
            record.setdefault('cherry_conditions',{})[condition]=cherry_metrics(probs,labels,nll,metadata['splits']['validation'],metadata,metrics)
            record['cohorts'][condition]={c:cohort_metrics(probs,labels,nll,positions) for c,positions in cohorts.items()}
            torch.save({'probabilities':probs,'targets':labels,'nll':nll,'row_ids':metadata['splits']['validation'],
                        'manifest_sha256':digest,'condition':condition},args.output/f'{name}_{condition.replace(":","_")}_predictions.pt')
            print(name,condition,'accuracy',round(metrics['accuracy'],5),'macroF1',round(metrics['macro_f1'],5),flush=True)
        if args.suite!='reserved':record['benchmark']=benchmark(model,device)
        if any(not torch.equal(v.detach().cpu(),buffers[k]) for k,v in model.named_buffers()):
            raise RuntimeError('Evaluation changed model buffers')
        record['eval_buffers_unchanged']=True
        result['models'][name]=record;atomic_save(result,args.output/'metrics.json')
    with (args.output/'per_class.csv').open('w',newline='') as stream:
        fields=['model','condition','cohort','name','precision','recall','f1','support',
                'precision_undefined','recall_undefined','f1_undefined']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for name,record in result['models'].items():
            for condition,metrics in record['conditions'].items():
                for row in metrics['per_class']:writer.writerow({'model':name,'condition':condition,'cohort':'all',**row})
                for cohort,sub in record['cohorts'][condition].items():
                    for row in sub.get('per_class',[]):writer.writerow({'model':name,'condition':condition,'cohort':cohort,**row})
    if args.suite!='reserved':
        from scripts.plot_v1 import plot_all
        plot_all(args.output)
    result['completed']=True;atomic_save(result,args.output/'metrics.json')
    print('PHASE5 EVALUATION COMPLETE',args.output,flush=True)


if __name__=='__main__':main()
