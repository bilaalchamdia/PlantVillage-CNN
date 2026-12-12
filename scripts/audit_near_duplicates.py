"""Flag train/validation dHash neighbours; this does not establish leaf identity."""

from collections import defaultdict
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from plant_disease_cnn.research.data import inspect_manifest


def main():
    root=Path('artifacts/official_cache_v1');metadata,digest=inspect_manifest(root)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('artifacts/v1_near_duplicate_audit.json'))
    output=parser.parse_args().output
    if output.exists():raise FileExistsError('Preserve previous audit')
    cache=torch.from_file(str(root/'pixels.uint8'),shared=False,size=len(metadata['labels'])*3*128*128,dtype=torch.uint8).reshape(-1,3,128,128)
    def dhash(row):
        image=Image.fromarray(cache[row].numpy().transpose(1,2,0)).convert('L').resize((9,8),Image.Resampling.BILINEAR)
        pixels=np.asarray(image);return int.from_bytes(np.packbits(pixels[:,1:]>pixels[:,:-1]).tobytes(),'big')
    buckets=[defaultdict(list) for _ in range(3)];hashes={}
    masks=[(0,22),(22,21),(43,21)]
    for row in metadata['splits']['train']:
        value=dhash(row);hashes[row]=value
        for bucket,(shift,width) in zip(buckets,masks):bucket[(value>>shift)&((1<<width)-1)].append(row)
    pairs=[];truncated=0;flagged_validation=set();count=0
    for row in metadata['splits']['validation']:
        value=dhash(row);candidates=set()
        for bucket,(shift,width) in zip(buckets,masks):candidates.update(bucket.get((value>>shift)&((1<<width)-1),[]))
        if len(candidates)>2000:truncated+=1;candidates=set(sorted(candidates)[:2000])
        for other in sorted(candidates):
            distance=(value^hashes[other]).bit_count()
            if distance<=2:
                count+=1;flagged_validation.add(row)
                if len(pairs)<200:pairs.append({'train_row':other,'validation_row':row,'hamming_distance':distance,
                                              'train_class':metadata['labels'][other],'validation_class':metadata['labels'][row]})
    output.write_text(json.dumps({'manifest_sha256':digest,'method':'64-bit grayscale dHash on resized cache; Hamming <=2; three-band candidate lookup',
        'flagged_pairs':count,'flagged_validation_records':len(flagged_validation),
        'flagged_validation_row_ids':sorted(flagged_validation),'candidate_limit':2000,'truncated_queries':truncated,'examples':pairs,
        'interpretation':'Suspected visual similarities only. Coarse hash false positives and missed near-duplicates are possible. No leaf independence claim; original split unchanged.'},indent=2)+'\n')
    print('Near-duplicate flags:',count,'pairs,',len(flagged_validation),'validation records',flush=True)


if __name__=='__main__':main()
