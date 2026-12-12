"""Finish the predeclared replication, with serial GPU use and protected outputs."""

import json
from pathlib import Path
import subprocess
import sys
import time


def run(module,*arguments):
    print('START',module,*arguments,flush=True)
    subprocess.run([sys.executable,'-m',module,*arguments],check=True)


def main():
    report=Path('artifacts/phase4_plateau_seed7/report.json')
    while not json.loads(report.read_text()).get('completed'):
        time.sleep(5)
    run('scripts.calibrate_v1','--checkpoint',str(report.parent/'best.pt'),
        '--estimator','cumulative','--output','artifacts/phase4_seed7_cma','--device','mps')
    run('scripts.evaluate_v1','--device','mps','--v1',str(report.parent/'best.pt'),
        '--candidate-name','seed7_raw','--additional','seed7_cma=artifacts/phase4_seed7_cma/best.pt',
        '--extended-noise','--duplicate-audit','artifacts/phase4_union_duplicate_audit.json',
        '--output','artifacts/phase4_seed7_evaluation')
    run('scripts.phase4_benchmark')
    run('scripts.phase4_repeat_report')
    print('REPLICATION AND INTERLEAVED BENCHMARK COMPLETE; TEST SET NOT EVALUATED',flush=True)


if __name__=='__main__':main()
