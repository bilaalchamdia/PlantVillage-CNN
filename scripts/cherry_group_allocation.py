"""Post-hoc structural alternatives only: no model metrics, training or split replacement."""

from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path

from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.independence import validate_group_split
from plant_disease_cnn.research.protocols import describe


def main():
    root=Path('artifacts/phase5');output=root/'cherry_diagnosis/structural_alternatives.json'
    if output.exists():raise FileExistsError('Preserve completed structural study')
    m,digest=inspect_manifest(root/'cache');label=m['class_names'].index('Cherry___Powdery_mildew')
    members=defaultdict(list)
    for row in m['splits']['train']+m['splits']['validation']:members[m['group_ids'][row]].append(row)
    available=set(m['splits']['train']+m['splits']['validation'])
    groups=sorted({m['group_ids'][row] for row in available if m['labels'][row]==label})
    # Identity counts, row supports and a fixed hash tie-break only; no predictions or visual setting input.
    target=round(sum(m['labels'][i]==label for rows in members.values() for i in rows)*3/17)
    result={'source_manifest_sha256':digest,'scope':'Post-hoc structural feasibility after a class failure; not a pretraining choice, primary replacement or model-selection benchmark',
        'training_ready':False,'research_training_ready':False,'test_evaluated':False,
        'unchanged_sealed_test':True,'unchanged_quarantine':True,'candidates':{}}
    for identifier,min_train_groups,min_val_groups in [('balanced_D',5,5),('train_diversity_E',5,3)]:
        choices=[]
        for n in range(min_val_groups,len(groups)-min_train_groups+1):
            for selected in itertools.combinations(groups,n):
                val=sum(m['labels'][i]==label for g in selected for i in members[g])
                train=sum(m['labels'][i]==label for g in groups if g not in selected for i in members[g])
                if val<10 or train<20:continue
                tie=hashlib.sha256(json.dumps([20261102,list(selected)]).encode()).hexdigest()
                choices.append(((abs(val-target),-(len(groups)-n),tie),selected))
        if not choices:raise ValueError('No candidate satisfies image/component floors')
        chosen=set(min(choices)[1]);affected={i for g in groups for i in members[g]}
        splits={k:[i for i in ids if i not in affected] for k,ids in m['splits'].items()}
        splits['train']=sorted(splits['train']+[i for g in groups if g not in chosen for i in members[g]])
        splits['validation']=sorted(splits['validation']+[i for g in chosen for i in members[g]])
        validate_group_split(splits,m['quarantined_row_ids'],m['group_ids'],m['splits']['test'],len(m['labels']))
        summary=describe(m,splits)
        if summary['minimum_support']['train']<20 or summary['minimum_support']['validation']<10:
            raise ValueError('Other class support would fail')
        result['candidates'][identifier]={'minimum_training_components':min_train_groups,'minimum_validation_components':min_val_groups,
            'cherry_training_images':sum(m['labels'][i]==label for i in splits['train']),
            'cherry_validation_images':sum(m['labels'][i]==label for i in splits['validation']),
            'cherry_training_components':len(set(groups)-chosen),'cherry_validation_components':len(chosen),
            'training_group_ids':sorted(set(groups)-chosen),'validation_group_ids':sorted(chosen),
            'full_summary':summary,'changed_training_row_ids':sorted(set(splits['train'])^set(m['splits']['train'])),
            'changed_validation_row_ids':sorted(set(splits['validation'])^set(m['splits']['validation'])),
            'limits':'Trades validation leaf diversity for training diversity; validation composition changes. Existing A checkpoints have seen some proposed validation leaves, so fresh weights are mandatory. No accuracy improvement or class fix can be claimed.'}
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:{x:v[x] for x in ('cherry_training_images','cherry_validation_images','cherry_training_components','cherry_validation_components')}
                      for k,v in result['candidates'].items()},indent=2))


if __name__=='__main__':main()
