"""Exhaustive selected-V1 validation error records and labelled review grids."""

import csv
import argparse
import json
from pathlib import Path
import textwrap

import torch
from scripts.plot_v1 import plt
from plant_disease_cnn import COURSEWORK_CLASS_NAMES
from plant_disease_cnn.research.data import inspect_manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions',type=Path,default=Path('artifacts/cnn_v1_aug_evaluation/v1_aug_bn_refreshed_predictions.pt'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/phase4_errors'))
    parser.add_argument('--cache',type=Path,default=Path('artifacts/official_cache_v1'))
    args=parser.parse_args()
    root=args.output;root.mkdir(exist_ok=False)
    metadata,digest=inspect_manifest(args.cache)
    lineage = (json.loads(Path(metadata['provenance']['lineage']['path']).read_text())['records']
               if 'provenance' in metadata and 'lineage' in metadata['provenance'] else None)
    saved=torch.load(args.predictions,weights_only=True)
    if saved.get('manifest_sha256',digest)!=digest:raise ValueError('Prediction manifest differs')
    assert saved['row_ids']==metadata['splits']['validation']
    assert torch.equal(saved['targets'],torch.tensor([metadata['labels'][i] for i in saved['row_ids']]))
    p,y=saved['probabilities'],saved['targets'];scores,indices=p.topk(5,1);pred=p.argmax(1)
    errors=(pred!=y).nonzero().flatten();records=[]
    for position in errors.tolist():
        row=saved['row_ids'][position];target=y[position].item();top=indices[position].tolist()
        records.append({'validation_position':position,'official_row_id':row,'source':metadata['records'][row],
            'audited_group_id':metadata.get('group_ids',[None]*len(metadata['labels']))[row],
            'identity_evidence_status':lineage[row]['status'] if lineage else None,
            'author_leaf_ids':lineage[row]['author_leaf_ids'] if lineage else [],
            'false_healthy':(COURSEWORK_CLASS_NAMES[target]!='Background_without_leaves'
                             and not COURSEWORK_CLASS_NAMES[target].endswith('___healthy')
                             and COURSEWORK_CLASS_NAMES[pred[position].item()].endswith('___healthy')),
            'true_class':COURSEWORK_CLASS_NAMES[target],'predicted_class':COURSEWORK_CLASS_NAMES[pred[position].item()],
            'true_class_probability':p[position,target].item(),'max_softmax_probability':scores[position,0].item(),
            'high_apparent_confidence':scores[position,0].item()>=.9,'correct_in_top5':target in top,
            'top5':[{'index':i,'class':COURSEWORK_CLASS_NAMES[i],'score':score}
                    for i,score in zip(top,scores[position].tolist())]})
    (root/'errors.json').write_text(json.dumps({'manifest_sha256':digest,'errors':records},indent=2)+'\n')
    with (root/'errors.csv').open('w',newline='') as f:
        fields=['official_row_id','true_class','predicted_class','max_softmax_probability','true_class_probability','correct_in_top5','high_apparent_confidence','top5']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in records:w.writerow({key:json.dumps(row[key]) if key=='top5' else row[key] for key in fields})
    per_class={name:sum(row['true_class']==name for row in records) for name in COURSEWORK_CLASS_NAMES}
    pairs={}
    for row in records:
        key=row['true_class']+' -> '+row['predicted_class'];pairs[key]=pairs.get(key,0)+1
    summary={'errors':len(records),'high_probability_errors':sum(r['high_apparent_confidence'] for r in records),
        'correct_in_top5':sum(r['correct_in_top5'] for r in records),'errors_by_true_class':dict(sorted(per_class.items(),key=lambda x:-x[1])),
        'confusion_pairs':dict(sorted(pairs.items(),key=lambda x:-x[1])),'labels_changed':False}
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    cache=torch.from_file(str(args.cache/'pixels.uint8'),size=len(metadata['labels'])*3*128*128,dtype=torch.uint8).reshape(-1,3,128,128)
    render_errors(records,cache,root/'representative_errors.png')
    print(json.dumps(summary,indent=2),flush=True)


def render_errors(records,cache,output):
    # Highest apparent probability plus representatives from the largest error classes.
    ranked=sorted(records,key=lambda r:-r['max_softmax_probability']);chosen=ranked[:8]
    classes=sorted({r['true_class'] for r in records},key=lambda n:-sum(r['true_class']==n for r in records))
    for name in classes:
        sample=next((r for r in ranked if r['true_class']==name and r not in chosen),None)
        if sample:chosen.append(sample)
        if len(chosen)>=20:break
    rows=max(1,(len(chosen)+4)//5)
    fig,axes=plt.subplots(rows,5,figsize=(20,4.75*rows),squeeze=False)
    for ax,row in zip(axes.flat,chosen):
        ax.imshow(cache[row['official_row_id']].numpy().transpose(1,2,0));ax.axis('off')
        text=f"row {row['official_row_id']}\nTrue: {row['true_class']}\nPred: {row['predicted_class']}\np={row['max_softmax_probability']:.3f}; top5={row['correct_in_top5']}"
        ax.set_title('\n'.join(textwrap.fill(line,34) for line in text.splitlines()),fontsize=8)
    for ax in list(axes.flat)[len(chosen):]:ax.axis('off')
    fig.subplots_adjust(top=.91,bottom=.03,hspace=.85,wspace=.25);fig.savefig(output,dpi=150);plt.close(fig)


if __name__=='__main__':main()
