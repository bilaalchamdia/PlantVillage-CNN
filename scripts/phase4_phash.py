"""Independent perceptual-hash screen of train/validation; no split changes."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from plant_disease_cnn.research.data import inspect_manifest


def main():
    output=Path('artifacts/phase4_phash_audit.json')
    if output.exists():raise FileExistsError('Preserve previous audit')
    metadata,digest=inspect_manifest(Path('artifacts/official_cache_v1'))
    cache=torch.from_file('artifacts/official_cache_v1/pixels.uint8',size=len(metadata['labels'])*3*128*128,dtype=torch.uint8).reshape(-1,3,128,128)
    # Orthonormal DCT-II; discard the DC term when computing the threshold.
    n=np.arange(32);k=n[:,None];dct=np.cos(np.pi*(n+.5)*k/32)*np.sqrt(2/32);dct[0]/=np.sqrt(2)
    def phash(row):
        im=Image.fromarray(cache[row].numpy().transpose(1,2,0)).convert('L').resize((32,32),Image.Resampling.BILINEAR)
        low=(dct@np.asarray(im,dtype=np.float64)@dct.T)[:8,:8].flatten()
        bits=low>np.median(low[1:]);bits[0]=False
        return int.from_bytes(np.packbits(bits).tobytes(),'big')
    bands=[(0,22),(22,21),(43,21)];buckets=[defaultdict(list) for _ in bands];values={}
    for row in metadata['splits']['train']:
        value=phash(row);values[row]=value
        for bucket,(shift,width) in zip(buckets,bands):bucket[(value>>shift)&((1<<width)-1)].append(row)
    pairs=[];flagged=set();count=0;truncated=0
    for row in metadata['splits']['validation']:
        value=phash(row);candidates=set()
        for bucket,(shift,width) in zip(buckets,bands):candidates.update(bucket.get((value>>shift)&((1<<width)-1),[]))
        if len(candidates)>2000:truncated+=1;candidates=set(sorted(candidates)[:2000])
        for other in sorted(candidates):
            distance=(value^values[other]).bit_count()
            if distance<=2:
                count+=1;flagged.add(row)
                if len(pairs)<200:pairs.append({'train_row':other,'validation_row':row,'hamming_distance':distance})
    old=json.loads(Path('artifacts/v1_near_duplicate_audit_complete.json').read_text())
    union=sorted(flagged|set(old['flagged_validation_row_ids']))
    result={'manifest_sha256':digest,'method':'32x32 grayscale DCT pHash, 8x8 coefficients, DC excluded from threshold; Hamming <=2',
            'flagged_pairs':count,'flagged_validation_records':len(flagged),'flagged_validation_row_ids':sorted(flagged),
            'examples':pairs,'truncated_queries':truncated,'interpretation':'Suspected visual similarity, not verified leaf identity; split unchanged'}
    output.write_text(json.dumps(result,indent=2)+'\n')
    Path('artifacts/phase4_union_duplicate_audit.json').write_text(json.dumps({'manifest_sha256':digest,
        'flagged_validation_records':len(union),'flagged_validation_row_ids':union,'examples':[],
        'interpretation':'Union of dHash and pHash flags; post-hoc sensitivity only; no split changes'},indent=2)+'\n')
    print('pHash flags',count,'pairs;',len(flagged),'validation IDs; union',len(union),flush=True)


if __name__=='__main__':main()
