"""User-requested full training augmentation, after fixed controls and before stress scoring."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from plant_disease_cnn.research.training import atomic_save

ROOT=Path('artifacts/phase5')


def run(label,module,args):
    log=ROOT/(label+'.log')
    if log.exists():raise FileExistsError('Preserve augmented experiment outputs')
    atomic_save({'stage':label,'completed':False},ROOT/'augmentation_addon_status.json')
    print('START',label,flush=True)
    with log.open('w') as stream:
        result=subprocess.run([sys.executable,'-u','-m',module,*args],stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        atomic_save({'stage':label,'completed':False,'failed':True},ROOT/'augmentation_addon_status.json')
        raise RuntimeError('Inspect '+str(log))
    print('COMPLETE',label,flush=True)


def main():
    if (ROOT/'final_selection_freeze.json').exists():raise RuntimeError('Cannot add candidates after final selection')
    print('Waiting for the original serial controls/noise experiment',flush=True)
    start=time.monotonic()
    while True:
        state=json.loads((ROOT/'pipeline_status.json').read_text())
        if state.get('returncode',0):raise RuntimeError('Original experiment failed')
        if state['stage']=='development_complete' and state['completed']:break
        if time.monotonic()-start>3*3600:raise TimeoutError('Inspect original experiment progress')
        time.sleep(5)
    profile=json.loads((ROOT/'profiles/v1_noise_only_seed42.json').read_text())
    profile.update(augmentation=True,augmentation_policy='mixed')
    profile_path=ROOT/'profiles/v1_mixed_seed42.json';atomic_save(profile,profile_path)
    output=ROOT/'v1_mixed_seed42'
    run('mixed_augmentation_training','scripts.train_v1',['--cache',str(ROOT/'cache'),
        '--profile',str(profile_path),'--output',str(output)])
    cma=ROOT/'v1_mixed_seed42_cma'
    run('mixed_augmentation_bn_refresh','scripts.calibrate_v1',['--cache',str(ROOT/'cache'),
        '--checkpoint',str(output/'best.pt'),'--output',str(cma),'--device','mps'])
    all_candidates=json.loads((ROOT/'completed_candidates.json').read_text())
    all_candidates.update(mixed_seed42=str((output/'best.pt').resolve()),mixed_seed42_cma=str((cma/'best.pt').resolve()))
    amendment=json.loads((ROOT/'candidate_selection_amendment.json').read_text())
    comparison={n:all_candidates[n] for n in amendment['candidate_order']}
    args=['--cache',str(ROOT/'cache'),'--output',str(ROOT/'augmented_development_evaluation'),
          '--suite','development','--device','mps']
    for name,path in comparison.items():args+=['--checkpoint',name+'='+path]
    run('augmented_development_evaluation_execution','scripts.evaluate_phase5',args)
    atomic_save(all_candidates,ROOT/'combined_completed_candidates.json')
    metrics=ROOT/'augmented_development_evaluation/metrics.json'
    atomic_save({'directory':str(metrics.parent.resolve()),'metrics_sha256':hashlib.sha256(metrics.read_bytes()).hexdigest()},
                ROOT/'evaluation_pointer.json')
    atomic_save({'stage':'augmentation_addon_complete','completed':True,'test_evaluated':False},ROOT/'augmentation_addon_status.json')
    print('FULL TRAINING AUGMENTATION COMPARISON COMPLETE; RESERVED STRESS STILL UNSCORED',flush=True)


if __name__=='__main__':main()
