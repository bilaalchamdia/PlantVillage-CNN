"""Wait for bounded development, freeze selection, then final stress/report checks."""

import hashlib
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import torch
from PIL import Image

from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.training import atomic_save

ROOT=Path('artifacts/phase5')


def run(label,module,args):
    log=ROOT/(label+'.log')
    if log.exists():raise FileExistsError('Preserve finalisation logs')
    atomic_save({'stage':label,'completed':False},ROOT/'finalization_status.json')
    print('START',label,flush=True)
    with log.open('w') as stream:
        result=subprocess.run([sys.executable,'-u','-m',module,*args],stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        atomic_save({'stage':label,'completed':False,'failed':True,'log':str(log)},ROOT/'finalization_status.json')
        raise RuntimeError('Inspect '+str(log))
    print('COMPLETE',label,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-for-augmentation-addon',action='store_true')
    args=parser.parse_args()
    started=time.monotonic()
    print('Waiting for the serial development pipeline; no concurrent GPU work',flush=True)
    while True:
        state=json.loads((ROOT/'pipeline_status.json').read_text())
        if state.get('returncode',0):raise RuntimeError('Development stage failed')
        ready=state['stage']=='development_complete' and state['completed']
        if ready and args.wait_for_augmentation_addon:
            addon_path=ROOT/'augmentation_addon_status.json'
            addon=json.loads(addon_path.read_text()) if addon_path.exists() else {}
            if addon.get('failed'):raise RuntimeError('Full augmentation experiment failed')
            ready=addon.get('stage')=='augmentation_addon_complete' and addon.get('completed')
        if ready:break
        if time.monotonic()-started>4*3600:raise TimeoutError('Inspect development progress')
        time.sleep(5)
    run('selection_freeze','scripts.freeze_phase5_selection',[])
    selected=json.loads((ROOT/'final_selection_freeze.json').read_text())
    paths=selected['candidate_paths']
    development=Path(selected.get('development_evaluation_directory',ROOT/'development_evaluation'))
    args=['--output',str(ROOT/'bn_noise_diagnostic'),'--device','mps']
    for name,path in paths.items():args+=['--checkpoint',name+'='+path]
    run('bn_noise_diagnostic_execution','scripts.phase5_bn_diagnostic',args)
    run('final_inference_consistency_execution','scripts.check_inference_consistency',[
        '--cache',str(ROOT/'cache'),'--checkpoint',paths[selected['primary']],
        '--output',str(ROOT/'final_inference_consistency.json'),'--device','mps','--report-only'])
    args=['--output',str(ROOT/'reserved_stress'),'--suite','reserved','--device','mps']
    for name,path in paths.items():args+=['--checkpoint',name+'='+path]
    run('reserved_stress_execution','scripts.evaluate_phase5',args)
    for label,name in [('primary_errors',selected['primary']),('robustness_alternative_errors',selected['robustness_alternative'])]:
        run(label+'_execution','scripts.phase4_errors',['--cache',str(ROOT/'cache'),
            '--predictions',str(development/f'{name}_clean_predictions.pt'),'--output',str(ROOT/label)])
    run('comparative_report_execution','scripts.report_phase5',[])
    # A working one-image CLI example, explicitly a training sentinel, not a metric.
    metadata,digest=inspect_manifest(ROOT/'cache');row=metadata['splits']['train'][0]
    pixels=torch.from_file(str(ROOT/'cache/pixels.uint8'),shared=False,
        size=len(metadata['labels'])*3*128*128,dtype=torch.uint8).reshape(-1,3,128,128)
    image_path=ROOT/'example_training_image.png'
    Image.fromarray(pixels[row].permute(1,2,0).numpy()).save(image_path)
    run('single_image_prediction','scripts.predict',['--checkpoint',paths[selected['primary']],'--image',str(image_path)])
    atomic_save({'row':row,'split':'train','class':metadata['class_names'][metadata['labels'][row]],
        'scope':'CLI functionality example only; uncalibrated softmax probabilities, not a held-out performance claim'},ROOT/'prediction_example.json')
    tests=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-q'],text=True,capture_output=True)
    (ROOT/'final_tests.log').write_text(tests.stdout+'\n'+tests.stderr)
    if tests.returncode:raise RuntimeError('Final regression checks failed')
    protected=json.loads((ROOT/'previous_artifact_hashes.json').read_text())
    checks={path:hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha for path,sha in protected.items()}
    if not all(checks.values()):raise RuntimeError('Historical artifact changed')
    freeze=json.loads((ROOT/'freeze.json').read_text())
    if digest!=freeze['manifest']['sha256']:raise RuntimeError('Frozen split changed')
    input_audit=json.loads((ROOT/'cached_input_hash_audit.json').read_text())
    if input_audit['manifest_sha256']!=digest or input_audit['cross_split_pairs']:
        raise RuntimeError('Cached-input equality audit does not support this protocol')
    old,_=inspect_manifest(Path('artifacts/official_cache_v1'))
    if metadata['splits']['test']!=old['splits']['test']:raise RuntimeError('Reserved test changed')
    prediction_files=[]
    for path in ROOT.rglob('*predictions.pt'):
        saved=torch.load(path,weights_only=True)
        if saved['row_ids']!=metadata['splits']['validation']:raise RuntimeError('Unexpected prediction partition')
        prediction_files.append(str(path))
    fresh={}
    for directory in ROOT.iterdir():
        if directory.is_dir() and (directory/'configuration.json').exists():
            config=json.loads((directory/'configuration.json').read_text())
            if config['manifest_sha256']!=digest:raise RuntimeError('Training used a different partition')
            if config['fresh_initialisation']:fresh[directory.name]=config['initial_state_sha256']
            elif not Path(config['resume_source']).is_relative_to(ROOT.resolve()):
                raise RuntimeError('Resume source is outside new Phase 5 runs')
    if fresh['v1_noise_only_seed42']!=fresh['v1_seed42_initial']:
        raise RuntimeError('Noise control did not match V1 initial weights')
    if 'v1_mixed_seed42' in fresh and fresh['v1_mixed_seed42']!=fresh['v1_seed42_initial']:
        raise RuntimeError('Mixed augmentation did not match V1 initial weights')
    sources=[*Path('plant_disease_cnn').rglob('*.py'),*Path('scripts').glob('*.py'),*Path('tests').glob('*.py')]
    atomic_save({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)},ROOT/'delivery_source_hashes.json')
    atomic_save({'tests_passed':True,'protected_artifacts_unchanged':checks,'manifest_sha256':digest,
        'validation_prediction_files_checked':prediction_files,'fresh_initialisations':fresh,
        'noise_and_control_initial_weights_identical':True,'test_ids_and_order_preserved':True,
        'test_evaluated':False,'full_leaf_independence_certified':False,
        'inference_diagnostic':json.loads((ROOT/'final_inference_consistency.json').read_text())},ROOT/'verification.json')
    atomic_save({'stage':'phase5_complete','completed':True,'test_evaluated':False,
                 'report':str(ROOT/'final_report/report.md'),'selection':selected['primary']},ROOT/'finalization_status.json')
    print('PHASE5 EXPERIMENTS, STRESS CHECK AND REPORT COMPLETE',flush=True)


if __name__=='__main__':main()
