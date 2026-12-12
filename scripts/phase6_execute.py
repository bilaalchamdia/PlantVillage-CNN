"""Bounded E controls/interventions, fixed-seed repeats and Cherry-only grouped CV."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from plant_disease_cnn.research.training import atomic_save

ROOT=Path('artifacts/phase6')
CACHE=ROOT/'E/cache'


def run(label,module,args):
    log=ROOT/(label+'.log')
    if log.exists():raise FileExistsError('Preserve completed/interrupted stages: '+str(log))
    atomic_save({'stage':label,'completed':False,'started_unix':time.time(),'arguments':args},ROOT/'pipeline_status.json')
    print('START',label,flush=True)
    with log.open('w') as stream:
        result=subprocess.run([sys.executable,'-u','-m',module,*args],stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        atomic_save({'stage':label,'completed':False,'failed':True,'log':str(log)},ROOT/'pipeline_status.json')
        raise RuntimeError('Inspect '+str(log))
    print('COMPLETE',label,flush=True)


def evaluate(label,candidates,cache=CACHE,suite='clean'):
    args=['--cache',str(cache),'--output',str(ROOT/label),'--suite',suite,'--device','mps']
    for name,path in candidates.items():args+=['--checkpoint',name+'='+str(path)]
    run(label+'_execution','scripts.evaluate_phase5',args)
    return json.loads((ROOT/label/'metrics.json').read_text())['models']


def weak(record):
    c=record['cherry_conditions']['clean']
    return c['mean_group_recall']<.8 or c['f1']<.8


def admissible(record,reference):
    a=record['conditions']['clean'];b=reference['conditions']['clean']
    harms=[r['name'] for r,s in zip(a['per_class'],b['per_class'])
           if r['name']!='Cherry___Powdery_mildew' and r['support']>=20 and r['recall']<s['recall']-.20]
    allowed=(a['macro_f1']>=b['macro_f1']-.01 and a['disease_status']['false_healthy_rate']<=b['disease_status']['false_healthy_rate']+.005 and not harms)
    return allowed,harms


def choose(records,reference):
    eligible=[name for name,r in records.items() if admissible(r,reference)[0]]
    def score(name):
        r=records[name];c=r['cherry_conditions']['clean'];m=r['conditions']['clean']
        return c['mean_group_recall'],m['macro_f1'],-m['loss'],m['accuracy'],-list(records).index(name)
    return max(eligible,key=score)


def main():
    initial=ROOT/'E_baseline42_initial'
    print('Waiting for the already-running fresh E initial fit; no duplicate GPU job',flush=True)
    start=time.monotonic()
    while True:
        p=initial/'report.json'
        if p.exists():
            report=json.loads(p.read_text())
            if report.get('completed'):break
        if time.monotonic()-start>2*3600:raise TimeoutError('Inspect E initial training')
        time.sleep(5)
    evaluate('E_initial_evaluation',{'E_initial':initial/'best.pt'})
    h=report['history'];recent=h[-5:];earlier=h[:-5]
    extend=(not report['early_stopped'] and earlier and min(e['validation']['loss'] for e in recent)<min(e['validation']['loss'] for e in earlier))
    budget=30 if extend else 15
    atomic_save({'budget':budget,'recent_losses':[e['validation']['loss'] for e in recent],
        'rule':'Predeclared new CE minimum in final five, no early stop','justified':bool(extend)},ROOT/'extension_decision.json')
    profile=json.loads((ROOT/'profiles/E_baseline42_initial.json').read_text());profile['epochs']=budget
    baseline_profile=ROOT/'profiles/E_baseline42_final.json';atomic_save(profile,baseline_profile)
    baseline=initial
    if extend:
        baseline=ROOT/'E_baseline42_extended'
        run('E_baseline_extension','scripts.train_v1',['--cache',str(CACHE),'--profile',str(baseline_profile),
            '--resume',str(initial/'last.pt'),'--output',str(baseline)])
    models=evaluate('E_baseline_evaluation',{'E_baseline42':baseline/'best.pt'})
    reference=models['E_baseline42'];paths={'E_baseline42':baseline/'best.pt'}
    profiles={'E_baseline42':profile};decisions=[]
    if weak(reference):
        sampled={**profile,'sampling_policy':'sqrt_class'}
        path=ROOT/'profiles/E_sqrt_class42.json';atomic_save(sampled,path);out=ROOT/'E_sqrt_class42'
        run('E_sqrt_class_training','scripts.train_v1',['--cache',str(CACHE),'--profile',str(path),'--output',str(out)])
        models.update(evaluate('E_sqrt_class_evaluation',{'E_sqrt_class42':out/'best.pt'}))
        paths['E_sqrt_class42']=out/'best.pt';profiles['E_sqrt_class42']=sampled
        decisions.append({'factor':'sampling','executed':True,'reason':'E baseline below predeclared .8 mean-group recall or full-class F1'})
    else:decisions.append({'factor':'sampling','executed':False,'reason':'Baseline meets observed class criterion; avoid unnecessary full training'})
    selected=choose(models,reference)
    if weak(models[selected]):
        augmented={**profiles[selected],'augmentation':True,'augmentation_policy':'geometry_colour'}
        path=ROOT/'profiles/E_geometry_colour42.json';atomic_save(augmented,path);out=ROOT/'E_geometry_colour42'
        run('E_geometry_colour_training','scripts.train_v1',['--cache',str(CACHE),'--profile',str(path),'--output',str(out)])
        models.update(evaluate('E_geometry_colour_evaluation',{'E_geometry_colour42':out/'best.pt'}))
        paths['E_geometry_colour42']=out/'best.pt';profiles['E_geometry_colour42']=augmented
        decisions.append({'factor':'geometry_colour augmentation','executed':True,'compared_with':selected,
                          'reason':'Current admissible candidate remains weak; mild geometry/colour without blur/noise protects texture'})
    else:decisions.append({'factor':'geometry_colour augmentation','executed':False,'reason':'Current candidate meets observed criterion; further generalisation assessed with repeats and CV'})
    selected=choose(models,reference)
    selection={'candidate':selected,'checkpoint':str(paths[selected].resolve()),'seed42_primary':True,
        'profile':profiles[selected],'decisions':decisions,
        'admissibility':{n:{'admissible':admissible(r,reference)[0],'large_recall_harms':admissible(r,reference)[1]} for n,r in models.items()},
        'limitations':'Class-repair tradeoff on four E validation groups, not a population guarantee; no best-seed switching',
        'candidate_checkpoint_sha256':{n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in paths.items()}}
    atomic_save(selection,ROOT/'selected_configuration.json')
    for seed in (7,2026):
        repeated={**profiles[selected],'seed':seed};profile_path=ROOT/'profiles'/f'E_selected_seed{seed}.json'
        atomic_save(repeated,profile_path);out=ROOT/f'E_selected_seed{seed}'
        run(f'E_repeat_seed{seed}','scripts.train_v1',['--cache',str(CACHE),'--profile',str(profile_path),'--output',str(out)])
        paths[f'E_selected_seed{seed}']=out/'best.pt'
    evaluate('E_development_evaluation',paths,suite='development')
    cv_paths={}
    for i in range(3):
        cache=ROOT/'cv'/f'fold{i}'/'cache'
        run(f'cv{i}_input_audit','scripts.phase4_input_hashes',['--cache',str(cache),
            '--output',str(ROOT/'cv'/f'fold{i}'/'cached_input_hash_audit.json')])
        out=ROOT/f'cv_fold{i}_run'
        run(f'cv{i}_fresh_training','scripts.train_v1',['--cache',str(cache),'--profile',str(ROOT/'profiles/cv_fixed15.json'),
            '--output',str(out)])
        # Fixed final epoch, no held-fold-driven checkpoint choice for OOF.
        evaluate(f'cv_fold{i}_evaluation',{f'cv_fold{i}':out/'last.pt'},cache=cache,suite='development')
        cv_paths[f'fold{i}']=str((out/'last.pt').resolve())
    atomic_save({'E_candidates':{n:str(p.resolve()) for n,p in paths.items()},'cv_final_checkpoints':cv_paths},ROOT/'completed_candidates.json')
    atomic_save({'stage':'phase6_experiments_complete','completed':True,'test_evaluated':False,
                 'next':'Compile group-level OOF, E/A common-unseen diagnostics and decision report'},ROOT/'pipeline_status.json')
    print('PHASE6 CONTROLLED EXPERIMENTS COMPLETE; TEST NEVER SCORED',flush=True)


if __name__=='__main__':main()
