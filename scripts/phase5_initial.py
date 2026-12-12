"""Serial fresh matched Phase-5 runs; source/cache checks precede GPU work."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    root=Path('artifacts/phase5')
    frozen=json.loads((root/'freeze.json').read_text())
    path=Path(frozen['manifest']['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=frozen['manifest']['sha256']:
        raise ValueError('Frozen Phase-5 manifest changed')
    for kind in ('baseline','v1'):
        output=root/f'{kind}_seed42_initial'
        print('START fresh',kind,'seed42',flush=True)
        subprocess.run([sys.executable,'-m','scripts.train_v1','--cache',str(root/'cache'),
                        '--profile',str(root/'profiles'/f'{kind}_seed42.json'),'--output',str(output)],check=True)
    print('PHASE5 INITIAL MATCHED PAIR COMPLETE',flush=True)


if __name__=='__main__': main()
