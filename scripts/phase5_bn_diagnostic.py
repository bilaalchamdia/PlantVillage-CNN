"""Fixed-weight BN input shifts and early-filter noise response; training/validation only."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from plant_disease_cnn import CNNConfig
from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.training import choose_device, make_model, atomic_save
from scripts.evaluate_v1 import perturb


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',action='append',required=True,help='NAME=PATH')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='mps')
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError('Preserve existing diagnostics')
    metadata,digest=inspect_manifest(Path('artifacts/phase5/cache'))
    device=choose_device(args.device);torch.set_num_threads(8)
    selections={s:[i for y in range(39) for i in [r for r in metadata['splits'][s] if metadata['labels'][r]==y][:8]]
                for s in ('train','validation')}
    selections['train_population']=metadata['splits']['train']
    pixels=torch.from_file('artifacts/phase5/cache/pixels.uint8',shared=False,
                           size=len(metadata['labels'])*3*128*128,dtype=torch.uint8).reshape(-1,3,128,128)
    result={'manifest_sha256':digest,'row_ids':selections,'balanced_samples_per_class':8,
            'device':str(device),'dtype':'float32','torch_version':str(torch.__version__),
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Full clean training-population BN input moments plus balanced eight-per-class train/validation sentinels in eval mode. Balanced absolute shifts can reflect class-mixture differences; compare full-train moments to running statistics and paired clean/noisy sentinel shifts. No proof of causal field behaviour.',
            'noise_std':.05,'noise_seed':20261102,'test_evaluated':False,'models':{}}
    args.output.mkdir()
    for value in args.checkpoint:
        name,text=value.split('=',1);path=Path(text);saved=torch.load(path,map_location='cpu',weights_only=True)
        if saved['manifest_sha256']!=digest: raise ValueError('Wrong protocol')
        model=make_model(saved['model_type'],CNNConfig.from_dict(saved['model_config'])).to(device)
        model.load_state_dict(saved['model_state_dict']);model.eval()
        norms={n:m for n,m in model.named_modules() if isinstance(m,nn.BatchNorm2d)}
        first=next(m for m in model.modules() if isinstance(m,nn.Conv2d))
        before={k:v.detach().cpu().clone() for k,v in model.named_buffers()}
        moments={};handles=[];captured={}
        def hook(name):
            def capture(module,inputs):
                x=inputs[0].detach();n=x.shape[0]*x.shape[2]*x.shape[3]
                mean=x.mean((0,2,3));var=x.var((0,2,3),unbiased=False)
                entry=moments.setdefault(name,{'n':0,'sum':torch.zeros_like(mean,device='cpu',dtype=torch.float64),
                                              'sum2':torch.zeros_like(mean,device='cpu',dtype=torch.float64)})
                entry['n']+=n;entry['sum']+=mean.cpu().double()*n
                entry['sum2']+=(var+mean.square()).cpu().double()*n
            return capture
        for n,m in norms.items():handles.append(m.register_forward_pre_hook(hook(n)))
        # Baseline ReLU is in-place: clone to retain the pre-activation response.
        handles.append(first.register_forward_hook(lambda module,inputs,output:captured.update(first=output.clone())))
        record={'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'conditions':{}}
        with torch.inference_mode():
            conditions=[('train_clean','train'),('validation_clean','validation'),('validation_noise005','validation')]
            if norms:conditions.insert(0,('train_population_clean','train_population'))
            for condition,split in conditions:
                moments.clear();rng=torch.Generator().manual_seed(20261102)
                input_sq=feature_sq=feature_reference_sq=0.;input_n=feature_n=0
                for ids in torch.tensor(selections[split]).split(32):
                    images=pixels[ids].to(device,dtype=torch.float32)/255
                    if condition.endswith('noise005'):
                        clean_first=first(images)
                        noisy=perturb(images,'noise_std0.05',rng)
                        model(noisy)
                        input_sq+=(noisy-images).square().sum().item();input_n+=images.numel()
                        feature_sq+=(captured['first']-clean_first).square().sum().item();feature_n+=clean_first.numel()
                        feature_reference_sq+=clean_first.square().sum().item()
                    else:model(images)
                layers={}
                for n,m in norms.items():
                    entry=moments[n];mean=entry['sum']/entry['n']
                    var=(entry['sum2']/entry['n']-mean.square()).clamp_min(0)
                    running_mean=m.running_mean.detach().cpu().double();running_var=m.running_var.detach().cpu().double()
                    layers[n]={'standardised_mean_shift_rms':float(((mean-running_mean)/(running_var+m.eps).sqrt()).square().mean().sqrt()),
                               'log_variance_ratio_rms':float(((var+m.eps)/(running_var+m.eps)).log().square().mean().sqrt()),
                               'mean_variance_ratio':float(((var+m.eps)/(running_var+m.eps)).mean()),
                               'observed_mean':mean.tolist(),'observed_variance':var.tolist()}
                record['conditions'][condition]={'layers':layers,'images':len(selections[split])}
                if input_n:
                    input_rms=(input_sq/input_n)**.5;feature_rms=(feature_sq/feature_n)**.5
                    record['first_conv_noise_response']={'input_rms_difference':input_rms,'feature_rms_difference':feature_rms,
                        'rms_gain':feature_rms/input_rms,'clean_feature_rms':(feature_reference_sq/feature_n)**.5,
                        'relative_feature_rms_change':feature_rms/(feature_reference_sq/feature_n)**.5,
                        'note':'Pre-BN convolution response to a paired fixed synthetic noise input, not evidence that filters specifically rely on high-frequency disease cues; absolute gain also depends on weight scale'}
        for handle in handles:handle.remove()
        if any(not torch.equal(v.detach().cpu(),before[k]) for k,v in model.named_buffers()):
            raise ValueError('Diagnostic mutated BN buffers')
        record['buffers_unchanged']=True;record['all_modules_eval']=all(not m.training for m in model.modules())
        result['models'][name]=record;atomic_save(result,args.output/'diagnostic.json')
        print('BN/noise diagnostic complete',name,flush=True)
    result['completed']=True;atomic_save(result,args.output/'diagnostic.json')


if __name__=='__main__':main()
