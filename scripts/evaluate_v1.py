"""Compare baseline/V1 on fixed validation copies, never the held-out test set."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from plant_disease_cnn import CNNConfig, COURSEWORK_CLASS_NAMES
from plant_disease_cnn.research.data import CachedImages, inspect_manifest, flagged_validation_ids
from plant_disease_cnn.research.metrics import classification_metrics
from plant_disease_cnn.research.training import choose_device, make_model


def perturb(images, kind, generator):
    if kind=='clean':return images
    if kind.startswith('brightness'):
        return (images*float(kind.split(':')[1])).clamp(0,1)
    if kind.startswith('rotation'):
        angle=float(kind.split(':')[1])*torch.pi/180
        theta=torch.tensor([[torch.cos(torch.tensor(angle)),-torch.sin(torch.tensor(angle)),0],
                            [torch.sin(torch.tensor(angle)),torch.cos(torch.tensor(angle)),0]],dtype=images.dtype,device=images.device)
        grid=F.affine_grid(theta[None].expand(len(images),-1,-1),images.shape,align_corners=False)
        return F.grid_sample(images,grid,align_corners=False,padding_mode='reflection')
    if kind=='blur_sigma1':
        x=torch.arange(-2,3,dtype=images.dtype,device=images.device)
        g=(-x.square()/2).exp();g/=g.sum();kernel=(g[:,None]*g[None,:])[None,None].expand(3,1,5,5)
        return F.conv2d(F.pad(images,(2,2,2,2),mode='reflect'),kernel,groups=3)
    if kind.startswith('noise_std'):
        std=float(kind.removeprefix('noise_std'))
        noise=torch.randn(images.shape,generator=generator).to(images.device)*std
        return (images+noise).clamp(0,1)
    if kind=='border15pct_gray':
        result=images.clone();h,w=images.shape[-2:];a,b=round(h*.15),round(w*.15)
        result[:,:,:a,:]=.5;result[:,:,-a:,:]=.5
        result[:,:,:,:b]=.5;result[:,:,:,-b:]=.5
        return result
    raise ValueError(kind)


def collect(model,loader,device,condition):
    model.eval();probabilities=[];targets=[];loss_sum=0.
    rng=torch.Generator().manual_seed(20261101)
    with torch.inference_mode():
        for pixels,labels in loader:
            images=perturb(pixels.to(device,dtype=torch.float32)/255,condition,rng)
            logits=model(images)
            loss_sum+=F.cross_entropy(logits,labels.to(device),reduction='sum').item()
            probabilities.append(logits.softmax(1).cpu());targets.append(labels)
    probs,labels=torch.cat(probabilities),torch.cat(targets)
    metrics=classification_metrics(probs,labels);metrics['loss']=loss_sum/len(labels)
    return metrics,probs,labels


def benchmark(model,device):
    """Forward-only timings, warmed up, synchronised, excluding loading/transforms."""
    sync=lambda:torch.mps.synchronize() if device.type=='mps' else torch.cuda.synchronize() if device.type=='cuda' else None
    result={}
    model.eval()
    with torch.inference_mode():
        for batch in (1,64):
            x=torch.zeros(batch,3,128,128,device=device)
            for _ in range(10):model(x)
            sync();samples=[]
            for _ in range(30):
                start=time.perf_counter();model(x);sync();samples.append(time.perf_counter()-start)
            median=statistics.median(samples)
            result[batch]={'median_ms':1000*median,'p95_ms':1000*sorted(samples)[28],
                           'images_per_second':batch/median,'warmup':10,'repeats':30}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=Path('artifacts/official_cache_v1'))
    parser.add_argument('--baseline',type=Path,default=Path('artifacts/official_baseline_run1/best.pt'))
    parser.add_argument('--v1',type=Path,default=Path('artifacts/cnn_v1_run1/best.pt'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/cnn_v1_evaluation'))
    parser.add_argument('--device',default='auto')
    parser.add_argument('--candidate-name',default='v1')
    parser.add_argument('--extra-checkpoint',type=Path)
    parser.add_argument('--duplicate-audit',type=Path,default=Path('artifacts/v1_near_duplicate_audit.json'))
    parser.add_argument('--extra-name',default='v1_aug_bn_refreshed')
    parser.add_argument('--additional',action='append',default=[],help='Additional NAME=CHECKPOINT comparison, same validation records')
    parser.add_argument('--extended-noise',action='store_true',help='Add predeclared std 0.01/0.03/0.08; original 0.05 retained')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Preserve old evaluation outputs')
    metadata,manifest_hash=inspect_manifest(args.cache);device=choose_device(args.device);torch.set_num_threads(8)
    audit=json.loads(args.duplicate_audit.read_text())
    if audit['manifest_sha256']!=manifest_hash:raise ValueError('Near-duplicate audit split mismatch')
    flagged=flagged_validation_ids(audit)
    if not flagged<=set(metadata['splits']['validation']):raise ValueError('Flagged IDs outside validation')
    baseline_config=json.loads((args.baseline.parent/'configuration.json').read_text())
    if baseline_config['split_manifest_sha256']!=manifest_hash:raise ValueError('Baseline split differs')
    loader=DataLoader(CachedImages(args.cache,metadata,'validation'),batch_size=64,shuffle=False,num_workers=0)
    train_loader=DataLoader(CachedImages(args.cache,metadata,'train'),batch_size=64,shuffle=False,num_workers=0)
    args.output.mkdir(parents=True)
    output={'manifest_sha256':manifest_hash,'validation_size':len(loader.dataset),'device':str(device),
            'torch_version':str(torch.__version__),'test_evaluated':False,
            'duplicate_audit':{'path':str(args.duplicate_audit.resolve()),
                'sha256':hashlib.sha256(args.duplicate_audit.read_bytes()).hexdigest(),
                'flagged_validation_records':len(flagged)},
            'robustness_seed':20261101,'limitations':['No verified leaf-independent split','Synthetic robustness is not field generalisation','Border masking is a sensitivity proxy, not background segmentation'],
            'models':{}}
    try:
        output['hardware']=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    except (OSError,subprocess.SubprocessError):
        output['hardware']='Apple Metal GPU via PyTorch MPS; chip model unavailable'
    conditions=['clean','brightness:0.75','brightness:1.25','rotation:-15','rotation:15','blur_sigma1','noise_std0.05','border15pct_gray']
    if args.extended_noise:conditions+=['noise_std0.01','noise_std0.03','noise_std0.08']
    candidates=[('baseline',args.baseline),(args.candidate_name,args.v1)]
    if args.extra_checkpoint:candidates.append((args.extra_name,args.extra_checkpoint))
    for value in args.additional:
        name,path=value.split('=',1)
        if not name.replace('_','').isalnum():raise ValueError('Invalid candidate name')
        candidates.append((name,Path(path)))
    if len({name for name,_ in candidates})!=len(candidates):raise ValueError('Repeated candidate names')
    for name,path in candidates:
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        if tuple(checkpoint['class_names'])!=COURSEWORK_CLASS_NAMES:raise ValueError('Wrong label mapping')
        if name!='baseline' and checkpoint['manifest_sha256']!=manifest_hash:raise ValueError('V1 split differs')
        model=make_model(checkpoint.get('model_type','baseline'),CNNConfig.from_dict(checkpoint['model_config']),
                         allow_custom_architecture=checkpoint.get('allow_custom_architecture',False)).to(device)
        model.load_state_dict(checkpoint['model_state_dict'],strict=True);model.eval()
        result={'checkpoint_path':str(path.resolve()),'run_directory':str(path.parent.resolve()),
                'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'checkpoint_bytes':path.stat().st_size,
                'parameters':sum(p.numel() for p in model.parameters()),'conditions':{},'selected_epoch':checkpoint['epoch']}
        export_path=args.output/f'{name}_inference.pt'
        torch.save({'model_type':checkpoint.get('model_type','baseline'),
                    **{key:checkpoint[key] for key in ('model_config','model_state_dict','class_names','preprocessing')}},export_path)
        result['comparable_inference_export_bytes']=export_path.stat().st_size
        result['training_clean'],_,_=collect(model,train_loader,device,'clean')
        print(name,'full training eval loss',round(result['training_clean']['loss'],6),flush=True)
        for condition in conditions:
            metrics,probs,labels=collect(model,loader,device,condition)
            result['conditions'][condition]=metrics
            if condition=='clean':
                torch.save({'probabilities':probs,'targets':labels,'row_ids':metadata['splits']['validation']},args.output/f'{name}_predictions.pt')
                keep=torch.tensor([i not in flagged for i in metadata['splits']['validation']])
                result['excluding_hash_flags_diagnostic']=classification_metrics(probs[keep],labels[keep])
                result['excluding_hash_flags_diagnostic']['note']='Post-hoc sensitivity only, not used for selection or a complete leakage remedy'
            print(name,condition,'macroF1',round(metrics['macro_f1'],4),'accuracy',round(metrics['accuracy'],4),flush=True)
        result['benchmark']=benchmark(model,device)
        output['models'][name]=result
        (args.output/'metrics.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    with (args.output/'per_class.csv').open('w',newline='') as stream:
        fields=['model','name','precision','recall','f1','support','precision_undefined','recall_undefined','f1_undefined']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for name,r in output['models'].items():
            for row in r['conditions']['clean']['per_class']:writer.writerow({'model':name,**row})
    from scripts.plot_v1 import plot_all
    plot_all(args.output)
    print('Evaluation complete',args.output.resolve(),flush=True)


if __name__=='__main__':main()
