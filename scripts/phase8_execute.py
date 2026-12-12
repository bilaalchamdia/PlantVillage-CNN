"""Serial, exactly one native fit followed by evaluation and CPU reporting."""
import json
from pathlib import Path
import subprocess
import sys
import time
from plant_disease_cnn.research.training import atomic_save

ROOT=Path('artifacts/phase8')


def run(stage,module,args):
    atomic_save({'stage':stage,'completed':False,'started_unix':time.time()},ROOT/'pipeline_status.json')
    with (ROOT/(stage+'.log')).open('x') as log:
        p=subprocess.run([sys.executable,'-u','-m',module,*args],stdout=log,stderr=subprocess.STDOUT)
    if p.returncode:
        atomic_save({'stage':stage,'failed':True,'completed':False},ROOT/'pipeline_status.json')
        raise RuntimeError('Inspect '+stage+'.log; never automatically restart training')
    print('COMPLETE',stage,flush=True)


def main():
    if (ROOT/'pipeline_status.json').exists():raise FileExistsError('Do not duplicate the one authorised fit')
    assert (ROOT/'feasibility.json').exists()
    assert (ROOT/'resume_preflight_passed.json').exists()
    assert json.loads((ROOT/'profile.json').read_text())==json.loads((ROOT/'preregistration.json').read_text())['profile']
    run('training','scripts.train_phase8',['--cache',str(ROOT/'cache'),'--profile',str(ROOT/'profile.json'),'--output',str(ROOT/'native256_seed42')])
    run('evaluation','scripts.evaluate_phase8',['--cache',str(ROOT/'cache'),'--checkpoint',
        'native256_seed42='+str(ROOT/'native256_seed42/best.pt'),'--output',str(ROOT/'evaluation'),'--suite','development','--device','mps'])
    run('reporting','scripts.report_phase8',[])
    atomic_save({'stage':'phase8_complete','completed':True,'test_evaluated':False,'additional_training_authorised':False,
        'deployment_started':False},ROOT/'pipeline_status.json')
    print('PHASE8 COMPLETE; HARD STOP',flush=True)


if __name__=='__main__':main()
