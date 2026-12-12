"""Bounded serial experiments after the initial matched pair has completed."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from plant_disease_cnn.research.training import atomic_save

ROOT=Path('artifacts/phase5')
CACHE=str(ROOT/'cache')


def run(label,module,arguments):
    state={'stage':label,'module':module,'arguments':arguments,'started_unix':time.time(),'completed':False}
    atomic_save(state,ROOT/'pipeline_status.json')
    log=ROOT/(label+'.log')
    if log.exists():raise FileExistsError('Preserve stage logs: '+str(log))
    print('START',label,flush=True)
    with log.open('w') as stream:
        result=subprocess.run([sys.executable,'-u','-m',module,*arguments],stdout=stream,stderr=subprocess.STDOUT)
    state.update(returncode=result.returncode,finished_unix=time.time(),completed=result.returncode==0)
    atomic_save(state,ROOT/'pipeline_status.json')
    if result.returncode:raise RuntimeError('Stage failed; inspect '+str(log))
    print('COMPLETE',label,flush=True)


def evaluate(label,candidates,suite='development'):
    args=['--cache',CACHE,'--output',str(ROOT/label),'--suite',suite,'--device','mps']
    for name,path in candidates.items():args+=['--checkpoint',name+'='+str(path)]
    run(label,'scripts.evaluate_phase5',args)


def main():
    frozen=json.loads((ROOT/'freeze.json').read_text())
    if hashlib.sha256(Path(frozen['manifest']['path']).read_bytes()).hexdigest()!=frozen['manifest']['sha256']:
        raise ValueError('Frozen manifest changed')
    initial={kind:ROOT/f'{kind}_seed42_initial' for kind in ('baseline','v1')}
    reports={kind:json.loads((path/'report.json').read_text()) for kind,path in initial.items()}
    if not all(r['completed'] for r in reports.values()):raise ValueError('Wait for the initial matched pair')
    evaluate('initial_evaluation',{k+'_initial':v/'best.pt' for k,v in initial.items()})
    evidence={}
    for kind,report in reports.items():
        history=report['history'];recent=history[-5:]
        earlier=[r['validation']['loss'] for r in history[:-5]]
        evidence[kind]={'early_stopped':report['early_stopped'],
                        'recent_losses':[r['validation']['loss'] for r in recent],
                        'earlier_minimum_loss':min(earlier),
                        'justifies_extension':not report['early_stopped'] and min(r['validation']['loss'] for r in recent)<min(earlier)}
    budget=30 if any(r['justifies_extension'] for r in evidence.values()) else 15
    atomic_save({'epoch_budget':budget,'predeclared_rule':frozen['extension_rule'],'evidence':evidence},ROOT/'extension_decision.json')
    final={}
    for kind,path in initial.items():
        profile=json.loads((ROOT/'profiles'/f'{kind}_seed42.json').read_text());profile['epochs']=budget
        profile_path=ROOT/'profiles'/f'{kind}_seed42_final.json';atomic_save(profile,profile_path)
        if budget>15 and not reports[kind]['early_stopped']:
            output=ROOT/f'{kind}_seed42_extended'
            run(kind+'_extension','scripts.train_v1',['--cache',CACHE,'--profile',str(profile_path),
                '--resume',str(path/'last.pt'),'--output',str(output)])
            path=output
        final[kind+'_seed42']=path/'best.pt'
    evaluate('extended_evaluation',final)
    # The raw matched comparison exists before any BN or augmentation follow-up.
    v1_cma=ROOT/'v1_seed42_cma'
    run('v1_seed42_bn_refresh','scripts.calibrate_v1',['--cache',CACHE,'--checkpoint',str(final['v1_seed42']),
        '--output',str(v1_cma),'--device','mps'])
    final['v1_seed42_cma']=v1_cma/'best.pt'
    # Repeat both model families under the same fixed budget and stopping rule.
    for seed in (7,2026):
        for kind in ('baseline','v1'):
            profile=json.loads((ROOT/'profiles'/f'{kind}_seed{seed}.json').read_text());profile['epochs']=budget
            profile_path=ROOT/'profiles'/f'{kind}_seed{seed}_final.json';atomic_save(profile,profile_path)
            output=ROOT/f'{kind}_seed{seed}'
            run(kind+f'_repeat_seed{seed}','scripts.train_v1',['--cache',CACHE,'--profile',str(profile_path),'--output',str(output)])
            final[kind+f'_seed{seed}']=output/'best.pt'
            if kind=='v1':
                cma=ROOT/f'v1_seed{seed}_cma'
                run(f'v1_seed{seed}_bn_refresh','scripts.calibrate_v1',['--cache',CACHE,'--checkpoint',str(output/'best.pt'),
                    '--output',str(cma),'--device','mps'])
                final[f'v1_seed{seed}_cma']=cma/'best.pt'
    evaluate('repeat_evaluation',{k:v for k,v in final.items() if k!='v1_seed42_cma'},suite='clean')
    profile=json.loads((ROOT/'profiles/v1_seed42_final.json').read_text())
    profile.update(augmentation=True,augmentation_policy='noise_only',noise_std_max=.05)
    noise_profile=ROOT/'profiles/v1_noise_only_seed42.json';atomic_save(profile,noise_profile)
    noise=ROOT/'v1_noise_only_seed42'
    run('noise_only_training','scripts.train_v1',['--cache',CACHE,'--profile',str(noise_profile),'--output',str(noise)])
    final['noise_only_seed42']=noise/'best.pt'
    noise_cma=ROOT/'v1_noise_only_seed42_cma'
    run('noise_only_bn_refresh','scripts.calibrate_v1',['--cache',CACHE,'--checkpoint',str(noise/'best.pt'),
        '--output',str(noise_cma),'--device','mps'])
    final['noise_only_seed42_cma']=noise_cma/'best.pt'
    # Full development corruptions for three predeclared seed-42 procedures.
    compare={k:final[k] for k in ('baseline_seed42','v1_seed42','v1_seed42_cma','noise_only_seed42','noise_only_seed42_cma')}
    evaluate('development_evaluation',compare)
    atomic_save({name:str(path.resolve()) for name,path in final.items()},ROOT/'completed_candidates.json')
    atomic_save({'stage':'development_complete','completed':True,'test_evaluated':False,
                 'next':'Review measured evidence; freeze selection before reserved stress evaluation and final report'},ROOT/'pipeline_status.json')
    print('PHASE5 DEVELOPMENT EXPERIMENTS COMPLETE; RESERVED STRESS NOT YET SCORED',flush=True)


if __name__=='__main__':main()
