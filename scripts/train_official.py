"""Prepare and train the full official baseline; preserve prior experiments.

Exact duplicates stay together; exact matches to previous development images
are forced into training. Near-duplicate/leaf grouping remains a limitation.
"""

import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import time
from zipfile import ZipFile

from PIL import Image
import pyarrow.parquet as pq
import torch
from torch import nn

from plant_disease_cnn import (
    COURSEWORK_BASELINE_CONFIG, COURSEWORK_CLASS_NAMES, COURSEWORK_DATASET_REVISION,
    PlantDiseaseCNN,
)
from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.independence import check_training_protocol


def pixel_digest(image):
    rgb = image.convert("RGB")
    return hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()


def prepare(root):
    """Cache uint8 resized pixels on disk and assign content groups to splits."""
    root.mkdir(parents=True,exist_ok=False)
    prior = set()
    old = json.loads(Path('artifacts/real_data_sanity/report.json').read_text())
    manifest = json.loads(Path('artifacts/training_diagnosis/split_manifest.json').read_text())
    prior_names = {r['filename'] for r in old['sample_records']}
    for records in manifest['selected'].values():
        prior_names.update(r['filename'] for r in records)
    with ZipFile(old['archive']) as archive:
        for name in sorted(prior_names):
            with archive.open(name) as stream,Image.open(stream) as image:
                prior.add(pixel_digest(image))
    # Keep all official images used in model-wiring checks outside held-out sets.
    samples = torch.load('artifacts/official_dataset/class_samples.pt',weights_only=True)
    used = {(r['file'],r['row']) for r in samples['records']}
    audit = json.loads(Path('artifacts/official_dataset/audit.json').read_text())
    assert tuple(audit['class_names'])==COURSEWORK_CLASS_NAMES
    assert audit['revision']==COURSEWORK_DATASET_REVISION
    count = audit['rows']; width=3*128*128
    path = root/'pixels.uint8'
    with path.open('wb') as stream: stream.truncate(count*width)
    cache = torch.from_file(str(path),shared=True,size=count*width,dtype=torch.uint8).reshape(count,3,128,128)
    groups = {}; records=[];labels=[]
    for spec in audit['files']:
        file_path=Path('artifacts/official_dataset')/spec['name']
        sha=hashlib.sha256()
        with file_path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):sha.update(block)
        assert sha.hexdigest()==spec['sha256']
        local=0
        for batch in pq.ParquetFile(file_path).iter_batches(batch_size=128):
            for record in batch.to_pylist():
                index=len(records);label=record['label']
                with Image.open(BytesIO(record['image']['bytes'])) as image:
                    digest=pixel_digest(image)
                    resized=image.convert('RGB').resize((128,128),Image.Resampling.BILINEAR)
                    tensor=torch.frombuffer(bytearray(resized.tobytes()),dtype=torch.uint8).reshape(128,128,3).permute(2,0,1)
                    cache[index].copy_(tensor)
                group=groups.setdefault(digest,{'label':label,'ids':[],'force_train':False})
                assert group['label']==label
                group['ids'].append(index)
                group['force_train'] |= digest in prior or (spec['name'],local) in used
                records.append({'file':spec['name'],'row':local,'label':label,'pixel_sha256':digest})
                labels.append(label);local+=1
        print('Cached',len(records),'official images',flush=True)
    by_class=defaultdict(list)
    for group in groups.values():by_class[group['label']].append(group)
    rng=random.Random(20261101);splits={k:[] for k in ('train','validation','test')}
    forced_count=0
    for label in range(39):
        items=by_class[label];available=[g for g in items if not g['force_train']]
        forced=[g for g in items if g['force_train']];rng.shuffle(available)
        total=sum(len(g['ids']) for g in items);targets={'validation':round(total*.15),'test':round(total*.15)}
        for group in forced:
            splits['train'].extend(group['ids']);forced_count+=len(group['ids'])
        for split in ('validation','test'):
            taken=0
            while available and taken<targets[split]:
                group=available.pop();splits[split].extend(group['ids']);taken+=len(group['ids'])
            if taken<targets[split]:raise ValueError('Prior use leaves insufficient held-out images')
        for group in available:splits['train'].extend(group['ids'])
    all_ids=[i for ids in splits.values() for i in ids]
    assert len(all_ids)==len(set(all_ids))==count
    digest_sets={k:{records[i]['pixel_sha256'] for i in ids} for k,ids in splits.items()}
    assert not (digest_sets['train']&digest_sets['validation'] or digest_sets['train']&digest_sets['test'] or digest_sets['validation']&digest_sets['test'])
    for group in groups.values():
        if group['force_train']:assert set(group['ids'])<=set(splits['train'])
    metadata={'dataset_revision':COURSEWORK_DATASET_REVISION,'class_names':list(COURSEWORK_CLASS_NAMES),
              'records':records,'splits':splits,'labels':labels,'seed':20261101,
              'prior_used_records_forced_train':forced_count,
              'exact_pixel_overlap':0,'near_duplicate_leaf_grouping':'not verified',
              'preprocessing':{'mode':'RGB','resize':[128,128],'interpolation':'Pillow bilinear','scale':'/255','augmentation':None}}
    (root/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata


def evaluate(model,cache,labels,ids,batch_size):
    model.eval();confusion=torch.zeros(39,39,dtype=torch.long);total_loss=0.
    with torch.inference_mode():
        for indices in ids.split(batch_size):
            targets=labels[indices];logits=model(cache[indices].float()/255)
            if not torch.isfinite(logits).all():raise RuntimeError('Non-finite logits')
            total_loss+=nn.functional.cross_entropy(logits,targets,reduction='sum').item()
            confusion+=torch.bincount(targets*39+logits.argmax(1),minlength=39*39).reshape(39,39)
    assert confusion.sum().item()==len(ids)
    tp=confusion.diag().float();denom=(confusion.sum(0)+confusion.sum(1)).clamp_min(1)
    return {'loss':total_loss/len(ids),'accuracy':tp.sum().item()/len(ids),
            'macro_f1':(2*tp/denom).mean().item(),'correct':int(tp.sum()),'total':len(ids),'confusion':confusion.tolist()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=Path('artifacts/official_cache_v1'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/official_baseline_run1'))
    parser.add_argument('--epochs',type=int,default=5)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--batch-size',type=int,default=64)
    parser.add_argument('--allow-historical-leaf-overlap',action='store_true',
                        help='Historical-control reproduction only; not an independent experiment')
    args=parser.parse_args()
    if min(args.epochs,args.threads,args.batch_size)<1 or args.output.exists():parser.error('Use positive settings and a new output directory')
    torch.set_num_threads(args.threads);torch.manual_seed(42)
    if (args.cache/'manifest.json').exists():metadata=json.loads((args.cache/'manifest.json').read_text())
    else:metadata=prepare(args.cache)
    metadata,manifest_hash=inspect_manifest(args.cache)
    audit_path=Path(__file__).resolve().parents[1]/'artifacts/independence_v1/independence_audit.json'
    check_training_protocol(metadata,manifest_hash,json.loads(audit_path.read_text()) if audit_path.exists() else None,
                            args.allow_historical_leaf_overlap)
    assert tuple(metadata['class_names'])==COURSEWORK_CLASS_NAMES
    assert metadata['dataset_revision']==COURSEWORK_DATASET_REVISION
    args.output.mkdir(parents=True)
    n=len(metadata['labels']);cache=torch.from_file(str(args.cache/'pixels.uint8'),shared=False,size=n*3*128*128,dtype=torch.uint8).reshape(n,3,128,128)
    labels=torch.tensor(metadata['labels']);train_ids=torch.tensor(metadata['splits']['train']);val_ids=torch.tensor(metadata['splits']['validation'])
    model=PlantDiseaseCNN(COURSEWORK_BASELINE_CONFIG)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    generator=torch.Generator().manual_seed(42)
    config={'model':model.config.to_dict(),'optimizer':'Adam','lr':.001,'batch_size':args.batch_size,
            'allow_historical_leaf_overlap':args.allow_historical_leaf_overlap,
            'epochs':args.epochs,'seed':42,'threads':args.threads,'device':'cpu','early_stopping':None,'scheduler':None,
            'split_manifest_sha256':hashlib.sha256((args.cache/'manifest.json').read_bytes()).hexdigest(),
            'class_names':list(COURSEWORK_CLASS_NAMES),'dataset_revision':COURSEWORK_DATASET_REVISION,
            'split_counts':{k:len(v) for k,v in metadata['splits'].items()},'preprocessing':metadata['preprocessing']}
    report={'configuration':config,'history':[],'best_epoch':None,'best_validation_loss':None,'test_evaluated':False}
    (args.output/'configuration.json').write_text(json.dumps(config,indent=2)+'\n')
    print('Full official training:',config['split_counts'],'39 classes; test excluded',flush=True)
    start=time.monotonic()
    for epoch in range(1,args.epochs+1):
        model.train();total_loss=0.;correct=0;seen=0
        order=train_ids[torch.randperm(len(train_ids),generator=generator)]
        for step,indices in enumerate(order.split(args.batch_size),1):
            optimizer.zero_grad(set_to_none=True)
            targets=labels[indices];logits=model(cache[indices].float()/255)
            loss=nn.functional.cross_entropy(logits,targets)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):raise RuntimeError('Invalid gradients')
            optimizer.step();total_loss+=loss.item()*len(indices);correct+=(logits.argmax(1)==targets).sum().item();seen+=len(indices)
            if step%100==0:print('epoch',epoch,'step',step,'/',len(order.split(args.batch_size)),'train_loss',round(total_loss/seen,4),flush=True)
        train_eval=evaluate(model,cache,labels,train_ids,args.batch_size)
        validation=evaluate(model,cache,labels,val_ids,args.batch_size)
        row={'epoch':epoch,'training_update_loss':total_loss/seen,'training_update_accuracy':correct/seen,
             'training_eval':train_eval,'validation':validation,'elapsed_seconds':time.monotonic()-start}
        report['history'].append(row)
        improved=report['best_validation_loss'] is None or validation['loss']<report['best_validation_loss']
        if improved:report['best_validation_loss']=validation['loss'];report['best_epoch']=epoch
        checkpoint={'model_config':model.config.to_dict(),'model_state_dict':model.state_dict(),
                    'optimizer_state_dict':optimizer.state_dict(),'epoch':epoch,'configuration':config,
                    'class_names':list(COURSEWORK_CLASS_NAMES),'preprocessing':metadata['preprocessing'],
                    'torch_rng_state':torch.get_rng_state(),'shuffle_rng_state':generator.get_state(),
                    'validation':validation,'dataset_revision':COURSEWORK_DATASET_REVISION}
        torch.save(checkpoint,args.output/'last.pt')
        if improved:torch.save(checkpoint,args.output/'best.pt')
        (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print('EPOCH',epoch,'train',round(train_eval['accuracy'],4),'validation',round(validation['accuracy'],4),'val_loss',round(validation['loss'],4),flush=True)
    saved=torch.load(args.output/'best.pt',weights_only=True)
    restored=PlantDiseaseCNN(COURSEWORK_BASELINE_CONFIG).eval();restored.load_state_dict(saved['model_state_dict'],strict=True)
    check=evaluate(restored,cache,labels,val_ids,args.batch_size)
    assert check['confusion']==saved['validation']['confusion']
    report['best_validation']=check;report['checkpoint_restoration_verified']=True;report['completed']=True
    (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('COMPLETE',args.output.resolve(),check['accuracy'],flush=True)


if __name__=='__main__':main()
