"""Isolate training-only BN refresh on the selected augmentation checkpoint."""

import hashlib
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from plant_disease_cnn import CNNConfig
from plant_disease_cnn.research.data import CachedImages, inspect_manifest
from plant_disease_cnn.research.training import make_model, run_epoch, choose_device


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=Path('artifacts/cnn_v1_aug_run1/best.pt'))
    parser.add_argument('--cache',type=Path,default=Path('artifacts/official_cache_v1'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/cnn_v1_aug_bn_refreshed'))
    parser.add_argument('--device',default='auto')
    parser.add_argument('--estimator',choices=('cumulative','ema'),default='cumulative')
    parser.add_argument('--momentum',type=float,default=.1)
    args=parser.parse_args()
    if not 0<args.momentum<=1:parser.error('momentum must be in (0,1]')
    source=args.checkpoint;output=args.output
    output.mkdir(exist_ok=False)
    saved=torch.load(source,map_location='cpu',weights_only=True)
    metadata,digest=inspect_manifest(args.cache)
    if saved['manifest_sha256']!=digest:raise ValueError('Split mismatch')
    device=choose_device(args.device);torch.set_num_threads(8)
    if saved.get('model_type')!='v1':raise ValueError('This diagnostic requires a V1 checkpoint')
    model=make_model('v1',CNNConfig.from_dict(saved['model_config']),
                     allow_custom_architecture=saved.get('allow_custom_architecture',False)).to(device)
    model.load_state_dict(saved['model_state_dict'],strict=True);model.eval()
    before={k:p.detach().cpu().clone() for k,p in model.named_parameters()}
    before_buffers={name:{'mean':layer.running_mean.detach().cpu().clone(),
                          'variance':layer.running_var.detach().cpu().clone(),
                          'batches':layer.num_batches_tracked.item()}
                    for name,layer in model.named_modules() if isinstance(layer,nn.BatchNorm2d)}
    dataset=CachedImages(args.cache,metadata,'train')
    loader=DataLoader(dataset,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(31415),num_workers=0)
    for layer in model.modules():
        if isinstance(layer,nn.BatchNorm2d):
            layer.reset_running_stats();layer.momentum=None if args.estimator=='cumulative' else args.momentum;layer.train()
    started=time.perf_counter()
    with torch.no_grad():
        for pixels,_ in loader:model(pixels.to(device,dtype=torch.float32)/255)
    if device.type=='mps':torch.mps.synchronize()
    if device.type=='cuda':torch.cuda.synchronize()
    refresh_seconds=time.perf_counter()-started
    model.eval()
    for k,p in model.named_parameters():
        torch.testing.assert_close(before[k],p.detach().cpu(),rtol=0,atol=0)
        if p.grad is not None:raise RuntimeError('Calibration must not create gradients')
    inference_metadata={key:saved[key] for key in ('model_type','model_config','class_names','preprocessing',
        'dataset_revision','manifest_sha256','epoch','allow_custom_architecture','provenance_protocol_identifier') if key in saved}
    checkpoint={**inference_metadata,'checkpoint_kind':'inference','model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                'calibration':{'training_only':True,'images':len(dataset),'batch_size':64,'shuffle_seed':31415,
                               'momentum':None if args.estimator=='cumulative' else args.momentum,
                               'estimator':args.estimator,'refresh_seconds':refresh_seconds,
                               'optimizer_updates':0,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                               'source_checkpoint_path':str(source.resolve())}}
    torch.save(checkpoint,output/'best.pt')
    val_loader=DataLoader(CachedImages(args.cache,metadata,'validation'),batch_size=64)
    result=run_epoch(model,val_loader,device)
    bn_summary={name:{'batches_before':before_buffers[name]['batches'],'batches_after':layer.num_batches_tracked.item(),
                     'mean_rms_change':(layer.running_mean.detach().cpu()-before_buffers[name]['mean']).square().mean().sqrt().item(),
                     'variance_rms_change':(layer.running_var.detach().cpu()-before_buffers[name]['variance']).square().mean().sqrt().item()}
                for name,layer in model.named_modules() if isinstance(layer,nn.BatchNorm2d)}
    (output/'report.json').write_text(json.dumps({'training_only':True,'parameters_identical':True,'validation':result,
                'estimator':args.estimator,'refresh_seconds':refresh_seconds,'bn_summary':bn_summary},indent=2)+'\n')
    print('BN-refreshed clean macroF1',result['macro_f1'],'accuracy',result['accuracy'],flush=True)


if __name__=='__main__':main()
