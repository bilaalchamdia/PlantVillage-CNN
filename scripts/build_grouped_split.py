"""Audited group-split draft. Never replace the historical split or certify unknown IDs."""

from collections import Counter,defaultdict
import hashlib
import argparse
import json
from pathlib import Path
import random
import re

from plant_disease_cnn import COURSEWORK_CLASS_NAMES
from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.independence import Components,validate_group_split,validate_identity_links,AUTHOR_ID_STATUSES
from scripts.phase4_report import write_csv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path,default=Path('artifacts/independence_v1'))
    parser.add_argument('--lineage',type=Path,default=Path('artifacts/independence_v1/lineage_verified.json'))
    args=parser.parse_args();root=args.output_root;output=root/'grouped_split_draft.json'
    if output.exists():raise FileExistsError('Preserve completed draft')
    parent,digest=inspect_manifest(Path('artifacts/official_cache_v1'))
    source=args.lineage;lineage=json.loads(source.read_text())
    if not lineage.get('lineage_valid') or lineage['decode_errors'] or lineage['class_conflicts']:
        raise ValueError('Source lineage is not valid')
    if lineage['manifest_sha256']!=digest:raise ValueError('Lineage split mismatch')
    size=len(parent['labels']);components=Components(size);seen={};old_split={}
    for split,rows in parent['splits'].items():old_split.update({row:split for row in rows})
    author_members=defaultdict(list)
    def link(key,row):
        if key in seen:components.union(row,seen[key])
        else:seen[key]=row
    for row,record in enumerate(parent['records']):link(('pixel',record['pixel_sha256']),row)
    for record in lineage['records']:
        row=record['row'];label=record['label']
        for leaf in record['author_leaf_ids']:
            link(('author',leaf),row);author_members[leaf].append(row)
        for source_record in record['sources']:
            frame=source_record['camera_key'];link(('source_frame',label,frame),row)
            token=re.search(r'\bleaf\s*([0-9]+(?:\.[0-9]+)?)',frame)
            if token:link(('named_leaf',label,frame[:token.start()].strip(),token.group(1)),row)
    suspected_edges=0
    for file in ['artifacts/v1_near_duplicate_audit_complete.json','artifacts/phase4_phash_audit.json']:
        audit=json.loads(Path(file).read_text())
        if audit['manifest_sha256']!=digest:raise ValueError('Similarity audit split mismatch')
        if len(audit['examples'])!=audit['flagged_pairs']:raise ValueError('Incomplete candidate edges')
        for edge in audit['examples']:
            components.union(edge['train_row'],edge['validation_row']);suspected_edges+=1
    groups=[components.find(row) for row in range(size)]
    validate_identity_links(parent['records'],groups,lineage)
    members=defaultdict(list)
    for row,group in enumerate(groups):members[group].append(row)
    reserved=parent['splits']['test'];test_rows=set(reserved);test_groups={groups[i] for i in reserved}
    quarantine=sorted(i for i in range(size) if i not in test_rows and groups[i] in test_groups)
    available=[g for g in sorted(members) if g not in test_groups]
    counts={g:Counter(parent['labels'][i] for i in members[g]) for g in available}
    totals=Counter(parent['labels'][i] for g in available for i in members[g])
    targets={y:round(totals[y]*3/17) for y in range(39)}
    rng=random.Random(20261102);rng.shuffle(available);chosen=set();val_counts=Counter()
    for g in available:
        c=counts[g]
        before=sum(abs(val_counts[y]-targets[y])/max(1,targets[y]) for y in c)
        after=sum(abs(val_counts[y]+n-targets[y])/max(1,targets[y]) for y,n in c.items())
        if after<before and all(totals[y]-val_counts[y]-n>0 for y,n in c.items()):
            chosen.add(g);val_counts.update(c)
    for y in range(39):
        if val_counts[y]:continue
        candidates=[g for g in available if g not in chosen and counts[g][y]
                    and all(totals[z]-val_counts[z]-n>0 for z,n in counts[g].items())]
        if not candidates:raise ValueError(f'Cannot retain class {y} in both modelling partitions')
        g=min(candidates,key=lambda k:len(members[k]));chosen.add(g);val_counts.update(counts[g])
    splits={'train':sorted(i for g in available if g not in chosen for i in members[g]),
            'validation':sorted(i for g in available if g in chosen for i in members[g]),'test':reserved}
    validate_group_split(splits,quarantine,groups,reserved,size)
    for name,rows in splits.items():
        if {parent['labels'][i] for i in rows}!=set(range(39)):raise ValueError('Missing class '+name)
    known={r['row'] for r in lineage['records'] if r['status'] in AUTHOR_ID_STATUSES}
    shared_tv={leaf for leaf,rows in author_members.items() if {'train','validation'}<={old_split[i] for i in rows}}
    leaked_val=sorted({i for leaf in shared_tv for i in author_members[leaf] if old_split[i]=='validation'})
    known_val=set(parent['splits']['validation']) & known
    missing=[name for name,c in lineage['class_counts'].items() if not sum(c.get(status,0) for status in AUTHOR_ID_STATUSES)]
    audit={'parent_manifest_sha256':digest,'lineage_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'author_resolved_rows':len(known),'unresolved_rows':size-len(known),'classes_with_no_author_ids':missing,
        'direct_author_rows':lineage['status_counts'].get('author_resolved',0),
        'namespace_reconciled_rows':lineage['status_counts'].get('author_namespace_reconciled',0),
        'historical_author_leaf_groups_crossing_train_validation':len(shared_tv),
        'historical_resolved_validation_rows':len(known_val),'historical_validation_rows_with_leaf_in_training':len(leaked_val),
        'known_leaked_fraction_of_all_validation':len(leaked_val)/len(parent['splits']['validation']),
        'known_leaked_fraction_of_resolved_validation':len(set(leaked_val)&known)/len(known_val),
        'historical_leaked_validation_row_ids':leaked_val,'suspected_similarity_edges_conservatively_grouped':suspected_edges,
        'draft_split_counts':{k:len(v) for k,v in splits.items()},'quarantined_test_sibling_rows':len(quarantine),
        'draft_known_author_validation_rows':len(known & set(splits['validation'])),
        'draft_unknown_validation_rows':len(set(splits['validation'])-known),
        'known_group_overlap_after_repair':0,'complete_physical_leaf_independence_certified':False,
        'reserved_test_rows_reassigned':0,'test_evaluated':False,
        'status':'Audited draft only; unresolved identities prevent a complete 39-class independence claim. No new training.'}
    draft={'schema':'plantvillage-grouped-draft-v1','dataset_revision':parent['dataset_revision'],
        'class_names':parent['class_names'],'parent_manifest_sha256':digest,'source_manifest_path':str(Path('artifacts/official_cache_v1/manifest.json').resolve()),
        'splits':splits,'quarantined_row_ids':quarantine,'group_ids':groups,
        'author_resolved_row_ids':sorted(known),'preprocessing':parent['preprocessing'],
        'split_seed':20261102,'fresh_initialisation_required':True,'training_ready':False,
        'independence_claim':'Known author/source/duplicate components disjoint; unresolved physical identities remain',
        'complete_physical_leaf_independence_certified':False,
        'quarantine_reason':'Non-test members of components touching the original sealed test; no performance-based filtering',
        'original_test_preserved':True,'author_group_metadata':lineage['provenance']}
    root.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(draft,indent=2)+'\n')
    (root/'independence_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    coverage=[]
    for name in COURSEWORK_CLASS_NAMES:
        c=lineage['class_counts'][name]
        coverage.append({'class':name,'total':sum(c.values()),'author_resolved':c.get('author_resolved',0),
                         'author_namespace_reconciled':c.get('author_namespace_reconciled',0),
                         'filename_only':c.get('filename_only',0),'source_unmatched':c.get('source_unmatched',0)})
    write_csv(root/'coverage.csv',coverage)
    review=[{'official_row_id':r['row'],'class':COURSEWORK_CLASS_NAMES[r['label']],'evidence_status':r['status'],
             'source_files':' | '.join(s['archive_filename'] for s in r['sources'])}
            for r in lineage['records'] if r['row'] not in test_rows and r['status'] not in AUTHOR_ID_STATUSES]
    write_csv(root/'unresolved_development_review.csv',review)
    print(json.dumps({k:v for k,v in audit.items() if k!='historical_leaked_validation_row_ids'},indent=2),flush=True)


if __name__=='__main__':main()
