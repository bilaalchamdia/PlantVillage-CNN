"""Wait for the serial Phase 6 experiments, report, and verify preserved evidence.

This process never trains, benchmarks, or scores a model. It consumes saved
validation predictions after the GPU queue has completed.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.protocols import validate_research_acceptance
from plant_disease_cnn.research.training import atomic_save

ROOT=Path('artifacts/phase6')
A=Path('artifacts/phase5')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(label,module,args):
    log=ROOT/(label+'.log')
    if log.exists():raise FileExistsError('Preserve finalisation logs: '+str(log))
    atomic_save({'stage':label,'completed':False},ROOT/'finalization_status.json')
    with log.open('w') as stream:
        result=subprocess.run([sys.executable,'-u','-m',module,*args],stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Inspect '+str(log))
    print('COMPLETE',label,flush=True)


def verify():
    protected={}
    for name in (ROOT/'preserved_phase5_artifact_hashes.json',A/'previous_artifact_hashes.json',
                 Path('artifacts/phase4_integrity/prior_hashes.json')):
        expected=json.loads(name.read_text())
        checks={p:sha(p)==digest for p,digest in expected.items()}
        if not all(checks.values()):raise ValueError('Preserved evidence changed: '+str([p for p,v in checks.items() if not v]))
        protected[str(name)]={'files':len(checks),'all_unchanged':True}
    anchor,a_hash=inspect_manifest(A/'cache');original,original_hash=inspect_manifest(Path('artifacts/official_cache_v1'))
    if a_hash!='745296db186031a24db77bf4a3a840d797a90f89f248f0a8fd7bf055570c5794':
        raise ValueError('Original Protocol A manifest changed')
    if original_hash!='ff7d6cdc4b7fc522be5b75722d13b86870a28f9fb52e6da25d240b1fb3ccd914':
        raise ValueError('Original official manifest changed')
    freezes=json.loads((ROOT/'protocol_freezes.json').read_text())
    protocols={'E':freezes['E'],**freezes['cv']};manifests={};hashes={};audits={}
    for name,frozen in protocols.items():
        cache=Path(frozen['manifest']['path']).parent;m,digest=inspect_manifest(cache)
        validate_research_acceptance(m)
        if digest!=frozen['manifest']['sha256']:raise ValueError('Frozen protocol changed')
        if m['splits']['test']!=original['splits']['test']:raise ValueError('Original sealed test order changed')
        if m['quarantined_row_ids']!=anchor['quarantined_row_ids']:raise ValueError('Quarantine changed')
        if not (cache/'pixels.uint8').samefile(A/'cache/pixels.uint8'):raise ValueError('Source pixel file changed')
        audit=json.loads((cache.parent/'cached_input_hash_audit.json').read_text())
        if audit['manifest_sha256']!=digest or audit['cross_split_pairs'] or audit['test_pixel_rows_read']!=0:
            raise ValueError('Input equality audit does not match this modelling split')
        manifests[name]=m;hashes[name]=digest;audits[name]=audit
    predictions=[]
    for directory in ROOT.glob('*evaluation'):
        if not directory.is_dir() or not (directory/'metrics.json').exists():continue
        payload=json.loads((directory/'metrics.json').read_text())
        protocol=next((n for n,h in hashes.items() if h==payload['manifest_sha256']),None)
        if protocol is None or payload['test_evaluated']:raise ValueError('Unexpected evaluation protocol')
        m=manifests[protocol]
        for path in directory.glob('*_predictions.pt'):
            saved=torch.load(path,weights_only=True)
            if saved['manifest_sha256']!=hashes[protocol] or saved['row_ids']!=m['splits']['validation']:
                raise ValueError('Predictions contain unexpected partition rows')
            if saved['targets'].tolist()!=[m['labels'][i] for i in saved['row_ids']]:raise ValueError('Prediction labels changed')
            predictions.append(str(path))
    fresh={};resumes={}
    expected_initial={}
    for seed,name in ((42,'v1_seed42_initial'),(7,'v1_seed7'),(2026,'v1_seed2026')):
        expected_initial[seed]=json.loads((A/name/'configuration.json').read_text())['initial_state_sha256']
    for directory in ROOT.iterdir():
        if not directory.is_dir() or not (directory/'configuration.json').exists():continue
        config=json.loads((directory/'configuration.json').read_text())
        report=json.loads((directory/'report.json').read_text())
        if not report['completed'] or config['manifest_sha256'] not in hashes.values():raise ValueError('Incomplete or unexpected fit')
        if config['fresh_initialisation']:
            if config['initial_state_sha256']!=expected_initial[config['training']['seed']]:
                raise ValueError('Fresh initial weights differ from expected same-architecture seed')
            fresh[directory.name]=config['initial_state_sha256']
        else:
            # The sole allowed resume is an extension of the fresh same-E fit.
            source=Path(config['resume_source'])
            if source!=(ROOT/'E_baseline42_initial/last.pt').resolve() or directory.name!='E_baseline42_extended':
                raise ValueError('Historical or cross-protocol warm start')
            resumes[directory.name]=str(source)
        count=next(len(m['splits']['train']) for n,m in manifests.items() if hashes[n]==config['manifest_sha256'])
        for epoch in report['history']:
            sampling=epoch['training_sampling']
            if sampling['draws']!=count or sum(sampling['class_draw_counts'])!=count:
                raise ValueError('Epoch exposure accounting differs')
        # Best and final files have distinct purposes; complete state is saved.
        final=torch.load(directory/'last.pt',weights_only=True,map_location='cpu')
        if final['checkpoint_kind']!='last' or final['manifest_sha256']!=config['manifest_sha256']:
            raise ValueError('Final checkpoint metadata differs')
        for required in ('optimizer_state_dict','scheduler_state_dict','model_state_dict'):
            if required not in final:raise ValueError('Missing resumable state '+required)
        if not (directory/'best.pt').exists():raise ValueError('Missing selected checkpoint')
    cv=json.loads((ROOT/'final_report/cherry_oof.json').read_text())
    if cv['images']!=60 or cv['author_source_groups']!=11 or cv['test_evaluated']:raise ValueError('Unexpected OOF coverage')
    return {'protected_evidence':protected,'A_manifest_sha256':a_hash,'original_manifest_sha256':original_hash,
        'new_manifest_sha256':hashes,'input_equality_audits':audits,'validation_prediction_files_checked':predictions,
        'fresh_initialisations':fresh,'permitted_same_protocol_resumes':resumes,
        'test_ids_and_order_preserved':True,'quarantine_preserved':True,'original_pixel_file_preserved':True,
        'all39_classes_preserved':True,'test_evaluated':False,'full_leaf_independence_certified':False}


def main():
    started=time.monotonic()
    print('Waiting for serial E repeats and three CV fits; no duplicate GPU work',flush=True)
    while True:
        state=json.loads((ROOT/'pipeline_status.json').read_text())
        if state.get('failed'):raise RuntimeError('GPU pipeline failed; inspect '+str(state))
        if state.get('stage')=='phase6_experiments_complete' and state.get('completed'):break
        if time.monotonic()-started>6*3600:raise TimeoutError('Inspect Phase 6 experiments')
        time.sleep(5)
    selected=json.loads((ROOT/'selected_configuration.json').read_text())['candidate']
    run('selected_error_review_execution','scripts.phase4_errors',[
        '--cache',str(ROOT/'E/cache'),'--predictions',str(ROOT/'E_development_evaluation'/f'{selected}_clean_predictions.pt'),
        '--output',str(ROOT/'selected_errors')])
    run('decision_report_execution','scripts.report_phase6',[])
    tests=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-q'],text=True,capture_output=True)
    (ROOT/'final_tests.log').write_text(tests.stdout+'\n'+tests.stderr)
    if tests.returncode:raise RuntimeError('Final regression checks failed')
    result=verify();result['tests_passed']=True
    atomic_save(result,ROOT/'verification.json')
    sources=[*Path('plant_disease_cnn').rglob('*.py'),*Path('scripts').glob('*.py'),*Path('tests').glob('*.py')]
    atomic_save({str(p):sha(p) for p in sorted(sources)},ROOT/'delivery_source_hashes.json')
    atomic_save({'stage':'phase6_complete','completed':True,'selected':selected,'test_evaluated':False,
        'report':str(ROOT/'final_report/report.md'),'visual_review_pending':True},ROOT/'finalization_status.json')
    print('PHASE6 EXPERIMENTS, REPORT AND INTEGRITY CHECKS COMPLETE; VISUAL REVIEW PENDING',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        atomic_save({'completed':False,'failed':True,'error':repr(error)},ROOT/'finalization_status.json')
        raise
