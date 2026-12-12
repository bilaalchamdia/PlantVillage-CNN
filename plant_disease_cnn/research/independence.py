"""Conservative source-lineage utilities; missing identity is never a singleton proof."""

from pathlib import PurePosixPath
from pathlib import Path
import copy
import csv
import hashlib
import json
import re
from ..coursework import COURSEWORK_DATASET_REVISION
from ..coursework import COURSEWORK_CLASS_NAMES

GROUPED_MANIFEST_SCHEMA = 'plantvillage-grouped-manifest-v1'
RESEARCH_MANIFEST_SCHEMA = 'plantvillage-qualified-research-v1'
AUTHOR_ID_STATUSES = {'author_resolved', 'author_namespace_reconciled'}


def reconcile_namespace(records, mapping, csv_rows, rule):
    """Accept only a complete reversible prefix match to the author image-ID table."""
    cls=rule['class_name'];prefix=rule['source_prefix'];replacement=rule['author_prefix']
    label=COURSEWORK_CLASS_NAMES.index(cls)
    selected=[r for r in records if r['label']==label]
    source_keys={s['camera_key'] for r in selected for s in r['sources']}
    if not source_keys or any(not key.startswith(prefix) for key in source_keys):
        raise ValueError('Source namespace does not match the declared prefix')
    transformed={replacement+key[len(prefix):]:key for key in source_keys}
    author_keys={key for key,values in mapping.items()
                 if any(value.rsplit(':::',1)[0]==cls for value in values)}
    if len(transformed)!=len(source_keys) or set(transformed)!=author_keys:
        raise ValueError('Namespace reconciliation is not a complete one-to-one bijection')
    expected={}
    for key in author_keys:
        ids=author_ids(key,cls,mapping)
        if len(ids)!=1:raise ValueError('Ambiguous author identity in namespace table')
        expected[key]=ids
    table={}
    for row in csv_rows:
        key=camera_key(row['File Name']);value=cls+':::'+row['Leaf #'].strip()
        if key in table and table[key]!=[value]:raise ValueError('Conflicting author CSV entries')
        table[key]=[value]
    if table!=expected:raise ValueError('Author CSV and compiled author map disagree')
    result=copy.deepcopy(records)
    for record in result:
        if record['label']!=label:continue
        ids=set()
        for source in record['sources']:
            key=replacement+source['camera_key'][len(prefix):]
            source['author_lookup_key']=key;source['author_leaf_ids']=expected[key]
            ids.update(expected[key])
        if len(ids)!=1:raise ValueError('Multiple author leaves assigned to one official row')
        record['author_leaf_ids']=sorted(ids);record['status']='author_namespace_reconciled'
    return result,{'rows':len(selected),'unique_source_frame_keys':len(source_keys),
                   'author_frame_keys':len(author_keys),'bijection':True,
                   'leaf_groups':len({leaf for ids in expected.values() for leaf in ids})}


def validate_namespace_proof(lineage):
    spec=lineage.get('namespace_reconciliation')
    has_reconciled=any(r['status']=='author_namespace_reconciled' for r in lineage['records'])
    if spec is None:
        if has_reconciled:raise ValueError('Reconciled identities lack source proof')
        return
    def read(entry):
        raw=Path(entry['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=entry['sha256']:raise ValueError('Namespace proof hash mismatch')
        return raw.decode('utf-8')
    base=json.loads(read(spec['base_lineage']));mapping=json.loads(read(spec['author_map']))
    if not base.get('lineage_valid') or base.get('decode_errors') or base.get('class_conflicts'):
        raise ValueError('Namespace proof uses an invalid source-lineage audit')
    import io
    rows=list(csv.DictReader(io.StringIO(read(spec['author_csv']))))
    expected,summary=reconcile_namespace(base['records'],mapping,rows,spec['rule'])
    if lineage['manifest_sha256']!=base['manifest_sha256'] or lineage['records']!=expected or spec['summary']!=summary:
        raise ValueError('Reconciled lineage does not reproduce its source proof')


def validate_group_split(splits, quarantine, groups, parent_test, size):
    if set(splits) != {'train', 'validation', 'test'}:
        raise ValueError('Unexpected modelling partitions')
    if len(groups) != size or any(type(g) not in (int, str) or g == '' for g in groups):
        raise ValueError('Invalid group IDs')
    rows = [splits[k] for k in ('train', 'validation', 'test')] + [quarantine]
    if any(type(i) is not int or not 0 <= i < size for values in rows for i in values):
        raise ValueError('Invalid row IDs')
    sets = [set(values) for values in rows]
    if any(len(s) != len(values) for s, values in zip(sets, rows)):
        raise ValueError('Repeated rows')
    if any(a & b for i, a in enumerate(sets) for b in sets[i+1:]):
        raise ValueError('Overlapping rows')
    if set.union(*sets) != set(range(size)):
        raise ValueError('Incomplete row accounting')
    if splits['test'] != parent_test:
        raise ValueError('Reserved test changed')
    gs = {k: {groups[i] for i in splits[k]} for k in ('train', 'validation', 'test')}
    if gs['train'] & gs['validation'] or gs['train'] & gs['test'] or gs['validation'] & gs['test']:
        raise ValueError('Group crosses modelling partitions')
    if any(groups[row] not in gs['test'] for row in quarantine):
        raise ValueError('Unjustified quarantine')


def validate_identity_links(records, groups, lineage):
    """Check the actual identity edges, rather than trusting arbitrary group names."""
    if len(lineage['records']) != len(records) or not lineage.get('lineage_valid'):
        raise ValueError('Invalid lineage record coverage')
    if lineage.get('decode_errors') or lineage.get('class_conflicts'):
        raise ValueError('Unresolved source-reading errors')
    validate_namespace_proof(lineage)
    linked = {}
    resolved = []
    for row, (record, identity) in enumerate(zip(records, lineage['records'])):
        if identity['row'] != row or identity['label'] != record['label']:
            raise ValueError('Lineage row/label mismatch')
        ids = identity['author_leaf_ids']
        if identity['status'] in AUTHOR_ID_STATUSES:
            if len(ids) != 1:
                raise ValueError('Ambiguous author identity marked resolved')
            resolved.append(row)
        keys = [('pixel', record['pixel_sha256'])] + [('author', leaf) for leaf in ids]
        for source in identity['sources']:
            frame = source['camera_key']
            keys.append(('frame', record['label'], frame))
            token = re.search(r'\bleaf\s*([0-9]+(?:\.[0-9]+)?)', frame)
            if token:
                keys.append(('named_leaf', record['label'], frame[:token.start()].strip(), token.group(1)))
        for key in keys:
            if key in linked and linked[key] != groups[row]:
                raise ValueError('Known identity link was split into different groups')
            linked[key] = groups[row]
    return resolved


def canonical_class(name: str) -> str:
    aliases={'Apple_Frogeye Spot':'Apple___Black_rot'}
    return aliases.get(name,name).replace('Cherry_(including_sour)','Cherry').replace('Corn_(maize)','Corn').rstrip('_')


def camera_key(filename: str) -> str:
    name=PurePosixPath(filename).name
    name=re.sub(r'\.(jpg|jpeg|png)$','',name,flags=re.I)
    name=name.replace('_final_masked','').split('___')[-1]
    name=re.split(r'\bcopy\b',name,flags=re.I)[0]
    return ' '.join(name.lower().strip(' _').split())


def author_ids(filename: str, class_name: str, mapping: dict) -> list[str]:
    result=set()
    for suggestion in mapping.get(camera_key(filename),[]):
        source,leaf=suggestion.rsplit(':::',1)
        if canonical_class(source)==class_name and leaf.strip().lower() not in ('','nan','none','unknown'):
            result.add(canonical_class(source)+':::'+leaf.strip())
    return sorted(result)


class Components:
    def __init__(self,size):self.parent=list(range(size))

    def find(self,row):
        while self.parent[row]!=row:
            self.parent[row]=self.parent[self.parent[row]];row=self.parent[row]
        return row

    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.parent[max(a,b)]=min(a,b)


def check_training_protocol(metadata: dict, digest: str, audit: dict | None,
                            allow_historical_leaf_overlap: bool = False) -> None:
    if 'native_resolution_view' in metadata:
        from .native import validate_native_metadata
        validate_native_metadata(metadata)
        return
    if metadata.get('schema') == RESEARCH_MANIFEST_SCHEMA:
        # This is a separate, source-validated acceptance contract. It never
        # promotes the older draft or certifies missing physical identities.
        from .protocols import validate_research_acceptance
        validate_research_acceptance(metadata)
        return
    if metadata.get('training_ready') is False:
        raise ValueError('Grouped split is an incomplete draft and is not training-ready')
    requires_group_proof = (metadata.get('dataset_revision') == COURSEWORK_DATASET_REVISION
                            and metadata.get('schema') != GROUPED_MANIFEST_SCHEMA)
    if (audit and (audit.get('parent_manifest_sha256')==digest or requires_group_proof)
            and audit.get('historical_validation_rows_with_leaf_in_training',0)>0
            and not allow_historical_leaf_overlap):
        raise ValueError('Known author-leaf leakage: training on this historical image split is blocked. '
                         'Use a validated repaired split; an explicit historical-control override is required to reproduce the old protocol.')
