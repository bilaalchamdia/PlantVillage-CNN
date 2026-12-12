"""Freeze the one approved Phase 7 experiment; never read test pixels."""

from dataclasses import asdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

import torch

from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.protocols import validate_research_acceptance
from plant_disease_cnn.research.sampling import cherry_cap3_weights
from plant_disease_cnn.research.training import TrainingConfig,atomic_save,make_model

ROOT=Path('artifacts/phase7')
CACHE=Path('artifacts/phase6/E/cache')


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def main():
    ROOT.mkdir(exist_ok=True)
    if (ROOT/'preregistration.json').exists():raise FileExistsError('Preserve the approved Phase7 registration')
    finished=json.loads(Path('artifacts/phase6/finalization_status.json').read_text())
    if not finished.get('completed'):raise ValueError('Finish Phase6 first')
    control=Path('artifacts/phase6/E_sqrt_class42')
    profile=json.loads(Path('artifacts/phase6/profiles/E_sqrt_class42.json').read_text())
    proposed={**profile,'sampling_policy':'sqrt_class_cherry_cap3'}
    old,new=asdict(TrainingConfig(**profile)),asdict(TrainingConfig(**proposed))
    if [k for k in old if old[k]!=new[k]]!=['sampling_policy']:raise ValueError('More than one training factor changed')
    m,digest=inspect_manifest(CACHE);validate_research_acceptance(m)
    if digest!='b862a2c623ed5965b4ab23bfa160d438471d90953deb882be510ad37bfa04fde':raise ValueError('Protocol E changed')
    _,expected=cherry_cap3_weights(m)
    prior=json.loads(Path('artifacts/phase6/sampler_feasibility/exposure.json').read_text())
    planned={r['group_id']:r for r in prior['Cherry_groups'] if r['policy']=='uniform_leaf_expected_cap3x'}
    if len(expected['cherry_groups'])!=7:raise ValueError('Expected seven available Cherry training groups')
    for row in expected['cherry_groups']:
        if abs(row['expected_epoch_draws']-planned[row['group_id']]['expected_group_draws'])>1e-10:
            raise ValueError('Weights differ from the pre-analysed policy')
    # Check fresh RNG initialisation against the saved initial hash, never load
    # a fitted control checkpoint into the new model.
    torch.manual_seed(42);model=make_model('v1');initial=hashlib.sha256()
    for key,tensor in sorted(model.state_dict().items()):
        initial.update(key.encode());initial.update(tensor.detach().cpu().numpy().tobytes())
    configuration=json.loads((control/'configuration.json').read_text())
    if initial.hexdigest()!=configuration['initial_state_sha256']:raise ValueError('Initial architecture/weights differ')
    # Hash results and source snapshots, excluding raw pixel mappings, so no
    # sealed-test pixel content is read even for preservation checks.
    paths=[p for p in Path('artifacts/phase6').rglob('*') if p.is_file() and p.name!='pixels.uint8']
    paths += [Path('docs/phase6_results.md'),Path('docs/phase6_protocol.md')]
    protected={str(p):sha(p) for p in sorted(paths)}
    atomic_save(protected,ROOT/'preserved_phase6_hashes.json')
    atomic_save(proposed,ROOT/'profile.json');atomic_save(expected,ROOT/'theoretical_sampling.json')
    record={'recorded_utc':datetime.now(timezone.utc).isoformat(),
        'authorization':'User approved exactly one fresh seed42 controlled capped3x Cherry group sampler experiment; report before any follow-up',
        'post_hoc_exploratory':True,'manifest_sha256':digest,'cache':str(CACHE.resolve()),
        'profile':proposed,'control_run':str(control.resolve()),'control_checkpoint_sha256':sha(control/'best.pt'),
        'control_evaluation':'artifacts/phase6/E_development_evaluation/metrics.json',
        'expected_initial_state_sha256':initial.hexdigest(),'changed_factors':['sampling_policy'],
        'checkpoint_policy':configuration['selection_policy'],'scheduler_details':configuration['scheduler_details'],
        'cap':{'multiplier':3,'scope':'Expectation relative to existing sqrt_class per-photo exposure; not a hard draw quota',
               'inputs':'Frozen E training labels and resolved author/source groups only'},
        'success_review':{'Cherry':'Image recall and equal-group mean improve, with all four groups reported and no loss on the other groups',
            'macro_f1_maximum_material_decline':.005,
            'note':'Prospectively chosen .005 absolute margin, roughly twice the Phase6 three-seed SD; report every metric/class regression regardless. One fit is exploratory, not significance or generalisation proof.'},
        'replication':'If promising, propose fresh-seed and independent grouped evaluation; never execute automatically',
        'failure':'If no meaningful repair, assess new independent Cherry acquisitions; no optimisation grid',
        'budget':'One fresh fit, maximum30epochs, existing CE early-stop6/Plateau2x.5; no extensions or additional seeds',
        'preserved_phase6_files':len(protected),'pixel_storage':{'path':str((CACHE/'pixels.uint8').resolve()),
            'size':(CACHE/'pixels.uint8').stat().st_size,'read_for_snapshot':False},
        'test_evaluated':False,'full_leaf_independence_certified':False}
    atomic_save(record,ROOT/'preregistration.json')
    print(json.dumps({'expected_Cherry_draws':expected['expected_epoch_class_draws'][expected['cherry_class_index']],
        'groups':expected['cherry_groups'],'protected_files':len(protected),'only_change':'sampling_policy'},indent=2))


if __name__=='__main__':main()
