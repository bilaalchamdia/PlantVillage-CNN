"""Exactly one approved fresh capped3x fit, then its fixed validation suite."""

import json
from pathlib import Path
import subprocess
import sys
import time

from plant_disease_cnn.research.training import atomic_save

ROOT=Path('artifacts/phase11')


def run(stage,module,args):
    path=ROOT/(stage+'.log')
    atomic_save({'stage':stage,'completed':False,'started_unix':time.time()},ROOT/'pipeline_status.json')
    print('START',stage,flush=True)
    with path.open('x') as stream:
        result=subprocess.run([sys.executable,'-u','-m',module,*args],stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        atomic_save({'stage':stage,'completed':False,'failed':True,'log':str(path)},ROOT/'pipeline_status.json')
        raise RuntimeError('Inspect '+str(path))
    print('COMPLETE',stage,flush=True)


def main():
    if (ROOT/'pipeline_status.json').exists():raise FileExistsError('Inspect existing execution; do not duplicate the approved fit')
    registration=json.loads((ROOT/'preregistration.json').read_text())
    if json.loads((ROOT/'profile.json').read_text())!=registration['profile']:raise ValueError('Registered settings changed')
    run('training','scripts.train_v1',['--cache',registration['cache'],'--profile',str(ROOT/'profile.json'),
        '--output',str(ROOT/'crossleaf_seed42')])
    run('evaluation','scripts.evaluate_phase5',['--cache',registration['cache'],'--checkpoint',
        'crossleaf_seed42='+str(ROOT/'crossleaf_seed42/best.pt'),'--output',str(ROOT/'evaluation'),
        '--suite','development','--device','mps'])
    run('reporting','scripts.report_phase11',[])
    atomic_save({'stage':'single_experiment_complete','completed':True,'test_evaluated':False,
        'next':'CPU-only comparison and integrity report; no more training authorised'},ROOT/'pipeline_status.json')
    print('ONE APPROVED EXPERIMENT COMPLETE; NO FOLLOW-UP FITS',flush=True)


if __name__=='__main__':main()
