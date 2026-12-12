"""Integrate the audited grouping draft as a validated, training-blocked cache view."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.independence import GROUPED_MANIFEST_SCHEMA,check_training_protocol


def materialize(parent_root: Path, draft_path: Path, lineage_path: Path, output: Path):
    parent,digest=inspect_manifest(parent_root)
    draft=json.loads(draft_path.read_text())
    if draft['parent_manifest_sha256']!=digest:
        raise ValueError('Draft parent does not match the actual source manifest')
    if output.exists():raise FileExistsError('Preserve existing cache views')
    known=set(draft['author_resolved_row_ids']);validation=draft['splits']['validation']
    def spec(path):return {'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    metadata={**parent,'schema':GROUPED_MANIFEST_SCHEMA,
        **{key:draft[key] for key in ('splits','quarantined_row_ids','group_ids','author_resolved_row_ids')},
        'training_ready':False,'complete_physical_leaf_independence_certified':False,
        'fresh_initialisation_required':True,
        'cohorts':{'author_resolved_validation':[i for i in validation if i in known],
                   'unresolved_validation':[i for i in validation if i not in known]},
        'provenance':{'parent':spec(parent_root/'manifest.json'),'draft':spec(draft_path),'lineage':spec(lineage_path)},
        'near_duplicate_leaf_grouping':'Known components disjoint; unresolved physical identities remain',
        'protocol_status':'Validated cache view for inspection; incomplete identity evidence blocks training',
        'cohort_note':'Author-resolved validation is a provenance cohort, not proof of independence from unresolved training images'}
    output.mkdir(parents=True)
    (output/'pixels.uint8').symlink_to(os.path.relpath((parent_root/'pixels.uint8').resolve(),output.resolve()))
    (output/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    checked,new_digest=inspect_manifest(output)
    try:
        check_training_protocol(checked,new_digest,None)
    except ValueError as error:
        blocked=str(error)
    else:raise RuntimeError('Incomplete identity evidence must block training')
    report={'manifest_sha256':new_digest,'parent_manifest_sha256':digest,
        'split_counts':{k:len(v) for k,v in checked['splits'].items()},
        'quarantined_rows':len(checked['quarantined_row_ids']),
        'cohort_counts':{k:len(v) for k,v in checked['cohorts'].items()},
        'validation_passed':True,'training_blocked':True,'training_block_reason':blocked,
        'test_ids_and_order_preserved':checked['splits']['test']==parent['splits']['test'],
        'same_pixel_file':(output/'pixels.uint8').samefile(parent_root/'pixels.uint8'),
        'test_evaluated':False}
    (output.parent/'protocol_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,default=Path('artifacts/official_cache_v1'))
    parser.add_argument('--draft',type=Path,default=Path('artifacts/independence_v1/grouped_split_draft.json'))
    parser.add_argument('--lineage',type=Path,default=Path('artifacts/independence_v1/lineage_verified.json'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/independence_v2/cache'))
    args=parser.parse_args()
    print(json.dumps(materialize(args.parent,args.draft,args.lineage,args.output),indent=2))


if __name__=='__main__':main()
