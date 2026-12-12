"""Paired common-unseen sensitivity analysis, never a replacement benchmark."""

import argparse
import json
from pathlib import Path

import torch

from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.metrics import classification_metrics
from plant_disease_cnn.research.cherry import cherry_metrics


def compare(left_cache,left_predictions,right_cache,right_predictions):
    a,ha=inspect_manifest(left_cache);b,hb=inspect_manifest(right_cache)
    for key in ('records','labels','group_ids','class_names','dataset_revision','preprocessing'):
        if a[key]!=b[key]:raise ValueError('Common-cohort comparison requires identical source records and grouping')
    x=torch.load(left_predictions,weights_only=True);z=torch.load(right_predictions,weights_only=True)
    for m,d,h in ((a,x,ha),(b,z,hb)):
        if d['row_ids']!=m['splits']['validation'] or d['manifest_sha256']!=h:
            raise ValueError('Prediction/manifest mismatch')
        if d['targets'].tolist()!=[m['labels'][i] for i in d['row_ids']]:raise ValueError('Prediction labels differ')
    positions=[{row:i for i,row in enumerate(d['row_ids'])} for d in (x,z)]
    common=sorted(set(positions[0])&set(positions[1]))
    if not common:raise ValueError('No common validation records')
    seen={a['group_ids'][i] for m in (a,b) for i in m['splits']['train']}
    if any(a['group_ids'][i] in seen for i in common):raise ValueError('Known training group in common evaluation')
    result={'left_manifest_sha256':ha,'right_manifest_sha256':hb,'row_ids':common,
            'scope':'Post-hoc common-unseen sensitivity; same rows/known groups untrained in both models. Not a causal experiment or an independently selected benchmark; unresolved physical relationships remain.',
            'test_evaluated':False,'models':{}}
    for name,d,pos in [('left',x,positions[0]),('right',z,positions[1])]:
        indices=torch.tensor([pos[i] for i in common],dtype=torch.long);p=d['probabilities'][indices];y=d['targets'][indices];nll=d['nll'][indices]
        m=classification_metrics(p,y);m['loss']=nll.mean().item()
        result['models'][name]={'overall':m,'cherry':cherry_metrics(p,y,nll,common,a,m)}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for side in ('left','right'):
        parser.add_argument('--'+side+'-cache',type=Path,required=True)
        parser.add_argument('--'+side+'-predictions',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Preserve prior sensitivity analysis')
    result=compare(args.left_cache,args.left_predictions,args.right_cache,args.right_predictions)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print({k:v['cherry']['recall'] for k,v in result['models'].items()})


if __name__=='__main__':main()
