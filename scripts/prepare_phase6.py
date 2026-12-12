"""Separate exploratory E and Cherry-only CV manifests, frozen from provenance only."""

from collections import defaultdict
import copy
import hashlib
import itertools
import json
import os
from pathlib import Path

from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.independence import RESEARCH_MANIFEST_SCHEMA,validate_group_split,check_training_protocol
from plant_disease_cnn.research.protocols import EXPLORATORY_E_ID,CHERRY_CV_IDS,LIMITATIONS,describe,fingerprint
from scripts.materialize_grouped_protocol import materialize


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2)+'\n')


def spec(path):
    return {'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def cherry_members(anchor):
    label=anchor['class_names'].index('Cherry___Powdery_mildew');members=defaultdict(list)
    for row in anchor['splits']['train']+anchor['splits']['validation']:
        if anchor['labels'][row]==label:members[anchor['group_ids'][row]].append(row)
    for group in members:
        all_rows=[i for s in ('train','validation') for i in anchor['splits'][s] if anchor['group_ids'][i]==group]
        if any(anchor['labels'][i]!=label for i in all_rows):raise ValueError('Cherry-only CV cannot move a mixed-class component')
    return dict(members)


def allocate(anchor,validation_groups):
    members=cherry_members(anchor);validation_groups=set(validation_groups)
    if not validation_groups<=set(members):raise ValueError('Unknown available Cherry component')
    affected={i for rows in members.values() for i in rows}
    splits={s:[i for i in rows if i not in affected] for s,rows in anchor['splits'].items()}
    splits['train']=sorted(splits['train']+[i for g,rows in members.items() if g not in validation_groups for i in rows])
    splits['validation']=sorted(splits['validation']+[i for g,rows in members.items() if g in validation_groups for i in rows])
    validate_group_split(splits,anchor['quarantined_row_ids'],anchor['group_ids'],anchor['splits']['test'],len(anchor['labels']))
    summary=describe(anchor,splits)
    if summary['minimum_support']['train']<20 or summary['minimum_support']['validation']<10:
        raise ValueError('Insufficient modelling class support')
    return splits


def cv_folds(anchor,seed=20261102):
    members=cherry_members(anchor);ordered=sorted(members,key=lambda g:(-len(members[g]),g))
    if len(ordered)<8:raise ValueError('Insufficient available groups for this supplementary study')
    best=None
    # Each 22-view group must be in a different fold to retain >=20 train images.
    for assignments in itertools.product(range(3),repeat=len(ordered)-2):
        folds=[[ordered[0]],[ordered[1]],[]]
        for group,fold in zip(ordered[2:],assignments):folds[fold].append(group)
        ns=[len(f) for f in folds];images=[sum(len(members[g]) for g in f) for f in folds]
        total=sum(images)
        if min(ns)<3 or any(len(ordered)-n<5 for n in ns) or min(images)<10 or any(total-n<20 for n in images):continue
        tie=hashlib.sha256(json.dumps([seed,[sorted(f) for f in folds]]).encode()).hexdigest()
        score=(max(ns)-min(ns),max(images)-min(images),tie)
        if best is None or score<best[0]:best=(score,[sorted(f) for f in folds])
    if best is None:raise ValueError('No defensible three-fold allocation satisfies the support floors')
    for groups in best[1]:allocate(anchor,groups)
    return best[1]


def build_protocol(anchor_root,splits,identifier,key,output,registration,evidence=None,cv_plan=None):
    if output.exists():raise FileExistsError('Preserve existing Phase-6 protocols')
    anchor,_=inspect_manifest(anchor_root)
    parent=Path(anchor['provenance']['parent']['path']).parent
    lineage=Path(anchor['provenance']['lineage']['path'])
    output.mkdir(parents=True)
    draft={'schema':'plantvillage-grouped-draft-v1','parent_manifest_sha256':anchor['provenance']['parent']['sha256'],
           'splits':splits,'quarantined_row_ids':anchor['quarantined_row_ids'],'group_ids':anchor['group_ids'],
           'author_resolved_row_ids':anchor['author_resolved_row_ids'],'training_ready':False,
           'complete_physical_leaf_independence_certified':False,'fresh_initialisation_required':True}
    draft_path=output/'draft.json';write(draft_path,draft)
    materialize(parent,draft_path,lineage,output/'blocked_cache')
    source,source_sha=inspect_manifest(output/'blocked_cache')
    summary=describe(source)
    decision={'performance_used':False,'choice':key,'post_hoc_exploratory':True,
              'registered_plan':spec(registration),'allocation':'Only predeclared Cherry components move; all other class rows/test/quarantine fixed'}
    comparison={'selected':key,'candidates':{key:{'summary':summary}},'decision_rule':decision}
    write(output/'decision.json',decision);write(output/'comparison.json',comparison)
    acceptance={'selected_protocol':identifier,'selected_summary':summary,'source_grouped_manifest_sha256':source_sha,
        'split_fingerprint_sha256':fingerprint(source),'comparison':spec(output/'comparison.json'),
        'decision_rule':spec(output/'decision.json'),'performance_used_for_split_selection':False,
        'post_hoc_exploratory':True,'phase5_reference':spec(anchor_root/'manifest.json'),
        'preregistration':spec(registration)}
    if evidence:acceptance['allocation_evidence']=spec(evidence)
    if cv_plan:acceptance['cv_plan']=spec(cv_plan)
    write(output/'acceptance.json',acceptance)
    view=copy.deepcopy(source)
    view.update(schema=RESEARCH_MANIFEST_SCHEMA,structurally_valid=True,research_training_ready=True,known_identity_disjoint=True,
        research_protocol={'identifier':identifier,'post_hoc_exploratory':True,'limitations':LIMITATIONS,
            'source_grouped_view':spec(output/'blocked_cache/manifest.json'),'acceptance':spec(output/'acceptance.json')})
    cache=output/'cache';cache.mkdir()
    write(cache/'manifest.json',view)
    (cache/'pixels.uint8').symlink_to(os.path.relpath((anchor_root/'pixels.uint8').resolve(),cache.resolve()))
    checked,digest=inspect_manifest(cache);check_training_protocol(checked,digest,None)
    result={'identifier':identifier,'manifest':spec(cache/'manifest.json'),'split_counts':summary['split_counts'],
            'quarantine':len(view['quarantined_row_ids']),'research_training_ready':True,
            'post_hoc_exploratory':True,'full_leaf_independence_certified':False,'test_evaluated':False,
            'test_rows_and_order_unchanged':view['splits']['test']==anchor['splits']['test'],
            'same_pixel_file':(cache/'pixels.uint8').samefile(anchor_root/'pixels.uint8')}
    write(output/'freeze.json',result)
    return result


def main():
    root=Path('artifacts/phase6');anchor_root=Path('artifacts/phase5/cache')
    # User execution order: finish the running A augmentation block first.
    state=json.loads(Path('artifacts/phase5/finalization_status.json').read_text())
    if not state.get('completed'):raise ValueError('Finish Protocol A before materialising E')
    anchor,digest=inspect_manifest(anchor_root)
    registration=root/'preregistration.json';evidence=Path('artifacts/phase5/cherry_diagnosis/structural_alternatives.json')
    alternative=json.loads(evidence.read_text())['candidates']['train_diversity_E']
    folds=cv_folds(anchor)
    plan={'source_manifest_sha256':digest,'seed':20261102,'available_groups':sorted(cherry_members(anchor)),
          'validation_group_sets':folds,'scope':'Cherry-only grouped CV; other class partitions fixed, not full multiclass OOF',
          'fixed_training':'Fresh V1, image sampler, no augmentation,15epochs, StepLR step10*.5, no early stop, score final weights',
          'selection':'Balance validation group counts then image counts; fixed hash tie-break, no prediction or visual-capture-setting input'}
    write(root/'cv_plan.json',plan)
    e=build_protocol(anchor_root,allocate(anchor,alternative['validation_group_ids']),EXPLORATORY_E_ID,'E',
                     root/'E',registration,evidence=evidence)
    results={'E':e,'cv':{}}
    for i,groups in enumerate(folds):
        results['cv'][f'fold{i}']=build_protocol(anchor_root,allocate(anchor,groups),CHERRY_CV_IDS[i],f'fold{i}',
            root/'cv'/f'fold{i}',registration,cv_plan=root/'cv_plan.json')
    write(root/'protocol_freezes.json',results)
    profile={'model_type':'v1','epochs':15,'batch_size':64,'lr':.001,'optimizer':'AdamW','weight_decay':.01,
             'scheduler':'plateau','patience':6,'augmentation':False,'sampling_policy':'image',
             'seed':42,'device':'mps','workers':0,'threads':8}
    write(root/'profiles/E_baseline42_initial.json',profile)
    cv={**profile,'scheduler':'step','patience':None}
    write(root/'profiles/cv_fixed15.json',cv)
    print(json.dumps({'protocols':results,'cv_validation_groups':folds},indent=2))


if __name__=='__main__':main()
