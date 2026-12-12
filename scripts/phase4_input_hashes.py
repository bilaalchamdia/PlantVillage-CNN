"""Check exact post-resize train/validation inputs without reading test rows."""

import hashlib
import argparse
import json
from pathlib import Path

import torch

from plant_disease_cnn.research.data import inspect_manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=Path('artifacts/official_cache_v1'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/phase4_input_hash_audit.json'))
    args=parser.parse_args();output=args.output
    if output.exists():raise FileExistsError('Preserve completed audit')
    root=args.cache;metadata,digest=inspect_manifest(root)
    pixels=torch.from_file(str(root/'pixels.uint8'),size=len(metadata['labels'])*3*128*128,
                           dtype=torch.uint8).reshape(-1,3,128,128)
    train={}
    for row in metadata['splits']['train']:
        key=hashlib.sha256(pixels[row].numpy().tobytes()).hexdigest()
        train.setdefault(key,[]).append(row)
    pairs=[]
    for row in metadata['splits']['validation']:
        key=hashlib.sha256(pixels[row].numpy().tobytes()).hexdigest()
        for other in train.get(key,[]):
            pairs.append({'train_row':other,'validation_row':row,
                          'labels_equal':metadata['labels'][other]==metadata['labels'][row]})
    result={'manifest_sha256':digest,'method':'SHA-256 of actual cached RGB CHW uint8 128x128 bytes',
            'train_rows':len(metadata['splits']['train']),
            'validation_rows':len(metadata['splits']['validation']),
            'test_pixel_rows_read':0,'cross_split_pairs':pairs,
            'flagged_validation_row_ids':sorted({p['validation_row'] for p in pairs}),
            'split_changed':False,'limitation':'Exact model-input identity only; not leaf independence'}
    output.write_text(json.dumps(result,indent=2)+'\n')
    print('Exact cached-input cross-split pairs:',len(pairs),flush=True)
    if pairs:raise RuntimeError('Exact model-input leakage detected; do not treat the split as accepted')


if __name__=='__main__':main()
