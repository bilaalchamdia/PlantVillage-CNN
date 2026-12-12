"""Explicit acceptance of qualified research, separate from leaf certification."""

from collections import Counter
import hashlib
import json
from pathlib import Path

from .independence import RESEARCH_MANIFEST_SCHEMA, validate_group_split

PROTOCOL_ID = 'phase5-A-group-aware-qualified-v1'
EXPLORATORY_E_ID = 'phase6-E-exploratory-v1'
CHERRY_CV_IDS = tuple(f'phase6-cherry-cv-v1-fold{i}' for i in range(3))
LIMITATIONS = [
    'Unresolved physical identities can conceal unobserved relationships across partitions',
    'Author-derived identity is source evidence, not independent acquisition verification',
    'Perceptual candidate edges are conservative grouping, not identity certification',
    'The sealed test is reserved and unscored; preservation does not validate historical models',
    'An author-identified evaluation cohort does not resolve unknown training relatives',
]


def fingerprint(metadata):
    keys = ('splits', 'quarantined_row_ids', 'group_ids', 'author_resolved_row_ids',
            'labels', 'class_names', 'dataset_revision', 'preprocessing')
    raw = json.dumps({k: metadata[k] for k in keys}, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(raw.encode()).hexdigest()


def describe(metadata, splits=None):
    splits = metadata['splits'] if splits is None else splits
    known = set(metadata['author_resolved_row_ids'])
    groups = metadata['group_ids']
    gs = {s: {groups[i] for i in rows} for s, rows in splits.items()}
    counts = {s: Counter(metadata['labels'][i] for i in rows) for s, rows in splits.items()}
    return {
        'split_counts': {s: len(rows) for s, rows in splits.items()},
        'quarantined': len(metadata['quarantined_row_ids']),
        'class_counts': {s: {name: counts[s][y] for y, name in enumerate(metadata['class_names'])}
                         for s in splits},
        'minimum_support': {s: min(c.get(y, 0) for y in range(39)) for s, c in counts.items()},
        'classes_present': {s: len(c) for s, c in counts.items()},
        'unresolved_counts': {s: len(set(rows)-known) for s, rows in splits.items()},
        'unresolved_quarantined': len(set(metadata['quarantined_row_ids'])-known),
        'cross_partition_component_overlaps': {
            a+'__'+b: len(gs[a] & gs[b]) for a, b in
            [('train', 'validation'), ('train', 'test'), ('validation', 'test')]},
        'known_duplicate_source_edges': 'Included in the same audited components; no component may cross partitions',
    }


def read_hashed(spec):
    content = Path(spec['path']).read_bytes()
    if hashlib.sha256(content).hexdigest() != spec['sha256']:
        raise ValueError('Research acceptance source hash mismatch')
    return json.loads(content)


def validate_research_acceptance(metadata):
    if metadata.get('schema') != RESEARCH_MANIFEST_SCHEMA:
        raise ValueError('Missing qualified research schema')
    protocol = metadata['research_protocol']
    source = read_hashed(protocol['source_grouped_view'])
    acceptance = read_hashed(protocol['acceptance'])
    comparison = read_hashed(acceptance['comparison'])
    decision = read_hashed(acceptance['decision_rule'])
    identifier=protocol['identifier']
    selected = 'A' if identifier==PROTOCOL_ID else 'E' if identifier==EXPLORATORY_E_ID else (
        f'fold{CHERRY_CV_IDS.index(identifier)}' if identifier in CHERRY_CV_IDS else None)
    if (selected is None or comparison['selected'] != selected or comparison['candidates'][selected]['summary'] != acceptance['selected_summary']
            or comparison['decision_rule'] != decision or decision.get('performance_used') is not False):
        raise ValueError('Research split selection evidence differs')
    # The repaired draft remains immutable and incomplete. Research acceptance
    # is additive and requires its own evidence, not a boolean bypass.
    for key, value in source.items():
        if key != 'schema' and metadata.get(key) != value:
            raise ValueError('Research protocol changed its audited source view')
    if metadata.get('training_ready') is not False or metadata.get('complete_physical_leaf_independence_certified') is not False:
        raise ValueError('Research acceptance must not promote full certification')
    for key in ('structurally_valid', 'research_training_ready', 'known_identity_disjoint'):
        if metadata.get(key) is not True:
            raise ValueError('Research acceptance conditions are not explicit')
    if (acceptance['selected_protocol'] != identifier
            or protocol['limitations'] != LIMITATIONS):
        raise ValueError('Unknown research protocol or missing limitations')
    if acceptance['source_grouped_manifest_sha256'] != protocol['source_grouped_view']['sha256']:
        raise ValueError('Research acceptance refers to a different source view')
    if acceptance['split_fingerprint_sha256'] != fingerprint(metadata):
        raise ValueError('Research split differs from its pretraining freeze')
    validate_group_split(metadata['splits'], metadata['quarantined_row_ids'], metadata['group_ids'],
                         source['splits']['test'], len(metadata['labels']))
    summary = describe(metadata)
    if summary != acceptance['selected_summary']:
        raise ValueError('Research acceptance support/coverage differs')
    if (summary['classes_present']['train'] != 39 or summary['classes_present']['validation'] != 39
            or summary['minimum_support']['train'] < 20 or summary['minimum_support']['validation'] < 10
            or any(summary['cross_partition_component_overlaps'].values())):
        raise ValueError('Research structural/support safeguards failed')
    if acceptance.get('performance_used_for_split_selection') is not False:
        raise ValueError('Split selection must precede performance evaluation')
    if identifier!=PROTOCOL_ID:
        _validate_cherry_exploratory(metadata,acceptance,identifier)


def _validate_cherry_exploratory(metadata,acceptance,identifier):
    """Only the preregistered Cherry components may move; A/test remain intact."""
    if acceptance.get('post_hoc_exploratory') is not True or metadata['research_protocol'].get('post_hoc_exploratory') is not True:
        raise ValueError('Phase 6 must remain explicitly post-hoc exploratory')
    read_hashed(acceptance['preregistration'])
    anchor=read_hashed(acceptance['phase5_reference'])
    if anchor['research_protocol']['identifier']!=PROTOCOL_ID:
        raise ValueError('Phase 6 requires the preserved A reference')
    validate_research_acceptance(anchor)
    for key in ('labels','records','class_names','group_ids','author_resolved_row_ids','dataset_revision','preprocessing','quarantined_row_ids'):
        if metadata[key]!=anchor[key]:raise ValueError('Exploratory protocol changed source/group/quarantine evidence')
    if metadata['splits']['test']!=anchor['splits']['test']:
        raise ValueError('Exploratory protocol changed the reserved test')
    label=metadata['class_names'].index('Cherry___Powdery_mildew')
    for split in ('train','validation'):
        non_cherry=lambda m:[i for i in m['splits'][split] if m['labels'][i]!=label]
        if non_cherry(metadata)!=non_cherry(anchor):raise ValueError('Non-Cherry allocation must remain fixed')
    available={anchor['group_ids'][i] for split in ('train','validation') for i in anchor['splits'][split]
               if anchor['labels'][i]==label}
    actual={s:{metadata['group_ids'][i] for i in metadata['splits'][s] if metadata['labels'][i]==label}
            for s in ('train','validation')}
    if actual['train']|actual['validation']!=available or actual['train']&actual['validation']:
        raise ValueError('Incomplete Cherry group allocation')
    if identifier==EXPLORATORY_E_ID:
        evidence=read_hashed(acceptance['allocation_evidence'])
        if evidence['source_manifest_sha256']!=acceptance['phase5_reference']['sha256']:
            raise ValueError('E allocation refers to a different A manifest')
        e=evidence['candidates']['train_diversity_E']
        if actual['train']!=set(e['training_group_ids']) or actual['validation']!=set(e['validation_group_ids']):
            raise ValueError('E group allocation differs from its fixed evidence')
        if len(actual['train'])<5 or len(actual['validation'])<3:
            raise ValueError('Insufficient exploratory group support')
    else:
        plan=read_hashed(acceptance['cv_plan'])
        folds=[set(ids) for ids in plan['validation_group_sets']]
        if (plan['source_manifest_sha256']!=acceptance['phase5_reference']['sha256'] or len(folds)!=3
                or any(len(set(ids))!=len(ids) for ids in plan['validation_group_sets'])
                or set.union(*folds)!=available or any(a&b for i,a in enumerate(folds) for b in folds[i+1:])):
            raise ValueError('Invalid out-of-group CV coverage')
        fold=CHERRY_CV_IDS.index(identifier)
        if actual['validation']!=folds[fold] or len(actual['train'])<5 or len(actual['validation'])<3:
            raise ValueError('CV manifest differs from its registered fold')
