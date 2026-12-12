"""CPU-only waiting report worker; never initiates another training fit."""

import json
from pathlib import Path
import subprocess
import sys
import time

from plant_disease_cnn.research.training import atomic_save

ROOT=Path('artifacts/phase7')


def main():
    print('Waiting for the one approved fit/evaluation; CPU reporting only',flush=True)
    started=time.monotonic()
    while True:
        state=json.loads((ROOT/'pipeline_status.json').read_text())
        if state.get('failed'):raise RuntimeError('Inspect failed experiment; do not launch another fit')
        if state.get('completed') and state['stage']=='single_experiment_complete':break
        if time.monotonic()-started>2*3600:raise TimeoutError('Inspect existing fit')
        time.sleep(5)
    stages=[('error_review','scripts.phase4_errors',['--cache','artifacts/phase6/E/cache',
        '--predictions',str(ROOT/'evaluation/cap3_seed42_clean_predictions.pt'),'--output',str(ROOT/'errors')]),
        ('comparison','scripts.report_phase7',[])]
    for label,module,args in stages:
        with (ROOT/(label+'_execution.log')).open('x') as stream:
            result=subprocess.run([sys.executable,'-u','-m',module,*args],stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError('Inspect '+str(ROOT/(label+'_execution.log')))
        print('COMPLETE',label,flush=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        atomic_save({'stage':'phase7_finalization_failed','completed':False,'failed':True,'error':repr(error)},ROOT/'finalization_status.json')
        raise
