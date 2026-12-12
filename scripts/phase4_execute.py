"""Bounded Phase-4 follow-ups, serial GPU use, protected experiment directories."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def run(module, *arguments):
    print('START', module, *arguments, flush=True)
    subprocess.run([sys.executable, '-m', module, *arguments], check=True)


def main():
    # The separately launched matched scheduler control owns the GPU first.
    report = Path('artifacts/phase4_adamw_plateau_run1/report.json')
    while not json.loads(report.read_text()).get('completed'):
        time.sleep(5)
    for estimator, suffix in [('cumulative', 'cma'), ('ema', 'ema')]:
        run('scripts.calibrate_v1', '--checkpoint', str(report.parent / 'best.pt'),
            '--estimator', estimator, '--device', 'mps', '--output',
            f'artifacts/phase4_plateau_{suffix}')
    for profile, name in [('configs/phase4_noise005.json', 'noise005'),
                          ('configs/phase4_avgpool.json', 'avgpool')]:
        run('scripts.train_v1', '--profile', profile, '--device', 'mps',
            '--output', f'artifacts/phase4_{name}_run1')
        run('scripts.calibrate_v1', '--checkpoint', f'artifacts/phase4_{name}_run1/best.pt',
            '--device', 'mps', '--output', f'artifacts/phase4_{name}_bn')
    candidates = {
        'v1_unaug': 'cnn_v1_run1', 'v1_aug_raw': 'cnn_v1_aug_run1',
        'previous_best': 'cnn_v1_aug_bn_refreshed',
        'adamw_raw': 'phase4_adamw25_run1', 'adamw_cma': 'phase4_adamw_best_cma',
        'adamw_ema': 'phase4_adamw_best_ema', 'adamw_last_cma': 'phase4_adamw_last_cma',
        'plateau_cma': 'phase4_plateau_cma', 'plateau_ema': 'phase4_plateau_ema',
        'noise005_raw': 'phase4_noise005_run1', 'noise005_cma': 'phase4_noise005_bn',
        'avgpool_raw': 'phase4_avgpool_run1', 'avgpool_cma': 'phase4_avgpool_bn',
    }
    arguments = ['--device', 'mps', '--v1', str(report.parent / 'best.pt'),
                 '--candidate-name', 'plateau_raw', '--extended-noise',
                 '--duplicate-audit', 'artifacts/phase4_union_duplicate_audit.json',
                 '--output', 'artifacts/phase4_evaluation']
    for name, directory in candidates.items():
        arguments += ['--additional', f'{name}=artifacts/{directory}/best.pt']
    # Latency benchmarks run only after all training/refresh work is complete.
    run('scripts.evaluate_v1', *arguments)
    files = [*Path('plant_disease_cnn').rglob('*.py'), *Path('scripts').glob('*.py'),
             *Path('configs').glob('*.json')]
    Path('artifacts/phase4_integrity/final_source_hashes.json').write_text(json.dumps(
        {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}, indent=2)+'\n')
    print('PHASE4 FOLLOW-UPS COMPLETE; TEST SET NOT EVALUATED', flush=True)


if __name__ == '__main__':
    main()
