"""Three bounded, training-only statistic comparisons; original states preserved."""

import subprocess
import sys


def main():
    cases=[('best.pt','cumulative','artifacts/phase4_adamw_best_cma'),
           ('best.pt','ema','artifacts/phase4_adamw_best_ema'),
           ('last.pt','cumulative','artifacts/phase4_adamw_last_cma')]
    for checkpoint,estimator,output in cases:
        subprocess.run([sys.executable,'-m','scripts.calibrate_v1',
            '--checkpoint','artifacts/phase4_adamw25_run1/'+checkpoint,
            '--estimator',estimator,'--output',output,'--device','mps'],check=True)


if __name__=='__main__':main()
