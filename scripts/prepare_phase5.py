"""Compare provenance-only protocols, then freeze a separately accepted research view."""

from collections import Counter, defaultdict
import copy
import hashlib
import json
import os
from pathlib import Path
import random

from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.independence import RESEARCH_MANIFEST_SCHEMA, check_training_protocol
from plant_disease_cnn.research.protocols import PROTOCOL_ID, LIMITATIONS, fingerprint, describe


def spec(path):
    return {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def alternative(metadata):
    """Same available components and test quarantine, target 10% validation."""
    members = defaultdict(list)
    for row in metadata['splits']['train'] + metadata['splits']['validation']:
        members[metadata['group_ids'][row]].append(row)
    totals = Counter(metadata['labels'][i] for rows in members.values() for i in rows)
    target = {y: round(totals[y]*.10) for y in range(39)}
    groups = sorted(members)
    random.Random(20261102).shuffle(groups)
    selected = set(); counts = Counter()
    for group in groups:
        c = Counter(metadata['labels'][i] for i in members[group])
        before = sum(abs(counts[y]-target[y])/max(1,target[y]) for y in c)
        after = sum(abs(counts[y]+n-target[y])/max(1,target[y]) for y,n in c.items())
        if after < before and all(totals[y]-counts[y]-n >= 20 for y,n in c.items()):
            selected.add(group); counts.update(c)
    return {'train': sorted(i for g, rows in members.items() if g not in selected for i in rows),
            'validation': sorted(i for g, rows in members.items() if g in selected for i in rows),
            'test': metadata['splits']['test']}


def main():
    root = Path('artifacts/phase5')
    root.mkdir(exist_ok=False)
    source_path = Path('artifacts/independence_v3/cache/manifest.json')
    metadata, digest = inspect_manifest(source_path.parent)
    # Written before allocating C or inspecting any model performance.
    rule = {
        'hard_conditions': ['39 classes in train and validation', 'minimum train support 20',
                            'minimum validation support 10', 'zero known component overlaps',
                            'original sealed test and its component quarantine unchanged'],
        'ranking': ['largest minimum validation class support', 'largest validation size',
                    'largest training size', 'existing conservative allocation on exact ties'],
        'performance_used': False,
        'rationale': 'Prioritise known-leakage control and rare-class evaluation precision before modest retention gains',
    }
    (root/'split_decision_rule.json').write_text(json.dumps(rule,indent=2)+'\n')
    summary_a = describe(metadata)
    splits_c = alternative(metadata)
    summary_c = describe(metadata,splits_c)
    known = set(metadata['author_resolved_row_ids'])
    splits_b = {s: [i for i in ids if i in known] if s != 'test' else ids
                for s,ids in metadata['splits'].items()}
    summary_b = describe(metadata,splits_b)
    candidates = {
        'A': {'summary': summary_a, 'role': 'Full 39-class qualified research; unknown identities explicitly retained'},
        'B': {'summary': summary_b, 'role': 'Supplementary author-only modelling concept, incomplete class space',
              'additional_non_test_exclusions': len(metadata['splits']['train'])+len(metadata['splits']['validation'])
                                                -len(splits_b['train'])-len(splits_b['validation']),
              'evaluation_cohort_only_on_A': 'Retains the possibility of unknown training relatives; not an independent 39-class benchmark'},
        'C': {'summary': summary_c, 'role': 'Fresh allocation, target 10% validation, identical sealed-test quarantine',
              'training_retention_gain_vs_A': len(splits_c['train'])-len(metadata['splits']['train'])},
    }
    feasible = []
    for name, candidate in candidates.items():
        s = candidate['summary']
        candidate['eligible_primary'] = (s['classes_present']['train'] == s['classes_present']['validation'] == 39
            and s['minimum_support']['train'] >= 20 and s['minimum_support']['validation'] >= 10
            and not any(s['cross_partition_component_overlaps'].values()))
        if candidate['eligible_primary']:
            feasible.append((s['minimum_support']['validation'],s['split_counts']['validation'],
                             s['split_counts']['train'],name == 'A',name))
    if not feasible or max(feasible)[-1] != 'A':
        raise ValueError('Unexpected decision; inspect comparison rather than silently accept another allocation')
    comparison = {'decision_rule':rule,'candidates':candidates,'selected':'A',
                  'maximum_available_non_test_non_quarantined': len(metadata['splits']['train'])+len(metadata['splits']['validation']),
                  'limitation':'Reallocation cannot recover the 20,166 known relatives of sealed-test components without breaking safeguards'}
    (root/'protocol_comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    (root/'alternative_C_splits.json').write_text(json.dumps(splits_c)+'\n')
    acceptance = {'selected_protocol': PROTOCOL_ID, 'source_grouped_manifest_sha256': digest,
                  'split_fingerprint_sha256': fingerprint(metadata), 'selected_summary': summary_a,
                  'performance_used_for_split_selection':False,
                  'comparison':spec(root/'protocol_comparison.json'), 'decision_rule':spec(root/'split_decision_rule.json'),
                  'metadata_search': 'Bounded audit of pinned Hugging Face and author maps completed; no extra physical IDs supplied by the HF loader; no further speculative joins',
                  'unresolved_identity_policy': 'Retain unresolved records in available audited components; link exact pixels, source frames, named-leaf tokens and flagged perceptual candidates; never treat a singleton as certified',
                  'full_independence_certified':False}
    acceptance_path = root/'research_acceptance.json'
    acceptance_path.write_text(json.dumps(acceptance,indent=2)+'\n')
    output = root/'cache';output.mkdir()
    research = copy.deepcopy(metadata)
    research.update(schema=RESEARCH_MANIFEST_SCHEMA, structurally_valid=True,
                    research_training_ready=True, known_identity_disjoint=True,
                    research_protocol={'identifier':PROTOCOL_ID,'source_grouped_view':spec(source_path),
                                       'acceptance':spec(acceptance_path),'limitations':LIMITATIONS})
    (output/'manifest.json').write_text(json.dumps(research,indent=2)+'\n')
    (output/'pixels.uint8').symlink_to(os.path.relpath((source_path.parent/'pixels.uint8').resolve(),output.resolve()))
    checked, frozen_digest = inspect_manifest(output)
    check_training_protocol(checked,frozen_digest,None)
    freeze = {'protocol_identifier':PROTOCOL_ID,'manifest':spec(output/'manifest.json'),
              'split_fingerprint_sha256':fingerprint(checked),'structurally_valid':True,
              'research_training_ready':True,'known_identity_disjoint':True,
              'fully_independent_leaf_certified':False,'test_evaluated':False,
              'fresh_weights_required':True,'selection_policy':'macro-F1, lower validation CE, higher accuracy, earlier epoch',
              'initial_epoch_budget':15,'extension_rule':'After 15 epochs, extend matched baseline and V1 to 30 if either has not early-stopped and its validation CE is still improving in the final five epochs; preserve initial run directory and resume last.pt into a new directory',
              'repeat_seeds':[42,7,2026],
              'noise_development_severities':[0.0,0.01,0.03,0.05],
              'reserved_noise_severity':0.065,
              'reserved_noise_policy':'Do not score 0.065 until architecture/training/candidate choices are frozen; one final stress pass; no subsequent tuning',
              'augmentation_followup':'After initial pair, compare the same V1 profile with the existing mixed geometric/lighting/blur/noise augmentation, max noise 0.05; one predeclared bounded robustness experiment, no parameter sweep'}
    (root/'freeze.json').write_text(json.dumps(freeze,indent=2)+'\n')
    profiles = root/'profiles';profiles.mkdir()
    for kind in ('baseline','v1'):
        for seed in freeze['repeat_seeds']:
            profile = {'model_type':kind,'epochs':15,'batch_size':64,'lr':.001,'optimizer':'AdamW',
                       'weight_decay':.01,'scheduler':'plateau','patience':6,'augmentation':False,
                       'seed':seed,'device':'mps','workers':0,'threads':8}
            (profiles/f'{kind}_seed{seed}.json').write_text(json.dumps(profile,indent=2)+'\n')
    print(json.dumps({'manifest_sha256':frozen_digest,'protocol':PROTOCOL_ID,
                      'comparison':{k:{'counts':v['summary']['split_counts'],'minimum_support':v['summary']['minimum_support'],
                                       'eligible':v['eligible_primary']} for k,v in candidates.items()}},indent=2))


if __name__ == '__main__':
    main()
