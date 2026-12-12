"""Decode only frozen E development rows directly from pinned original pixels."""
from collections import Counter
from io import BytesIO
import hashlib
import json
from pathlib import Path
import shutil
import argparse

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch

from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.training import atomic_save,make_model
from plant_disease_cnn.research.sampling import cherry_cap3_weights
from scripts.prepare_phase7 import sha

ROOT=Path('artifacts/phase8');PARENT=Path('artifacts/phase6/E/cache')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directive", type=Path, required=True)
    args = parser.parse_args()

    if not args.directive.is_file():
        parser.error("Directive file not found")

    ROOT.mkdir(exist_ok=False)
    m,digest=inspect_manifest(PARENT)
    assert json.loads(Path('artifacts/phase7/finalization_status.json').read_text())['completed']
    paths=[p for base in ('artifacts/phase6','artifacts/phase7') for p in Path(base).rglob('*') if p.is_file() and p.name!='pixels.uint8']
    paths += [p for p in Path('docs').glob('phase[67]*.md')]
    atomic_save({str(p):sha(p) for p in sorted(paths)},ROOT/'historical_hashes.json')
    profile=json.loads(Path('artifacts/phase7/profile.json').read_text())
    atomic_save(profile,ROOT/'profile.json')
    torch.manual_seed(42);model=make_model('v1');initial=hashlib.sha256()
    for key,t in sorted(model.state_dict().items()):initial.update(key.encode());initial.update(t.numpy().tobytes())
    expected=json.loads(Path('artifacts/phase7/cap3_seed42/configuration.json').read_text())['initial_state_sha256']
    assert initial.hexdigest()==expected
    atomic_save({'changed_factor':'input resolution only','parent_manifest_sha256':digest,'profile':profile,
        'control':'artifacts/phase7/cap3_seed42','initial_state_sha256':expected,'fresh_weights':True,
        'budget':'one seed42 fit, max30, unchanged CE stop6 and Plateau2x.5',
        'selection':'macro_f1, lower_loss, accuracy, earlier_epoch','material_macro_f1_decline':.005,
        'interpretation':'Exploratory reused validation; resolution changes scale/context/compute too',
        'robustness':'blur sigma2/radius4 at256 equals sigma1/radius2 at128 in source coordinates; noise SD in /255 units is matched but independent per pixel; brightness/angle matched',
        'hard_stop':'No more training, test evaluation, commit/push or deployment after this run'},ROOT/'preregistration.json')
    cache=ROOT/'cache';cache.mkdir()
    n=len(m['labels']);width=3*256*256
    with (cache/'pixels.uint8').open('wb') as f:f.truncate(n*width)
    pixels=np.memmap(cache/'pixels.uint8',mode='r+',dtype=np.uint8,shape=(n,3,256,256))
    old=np.memmap(PARENT/'pixels.uint8',mode='r',dtype=np.uint8,shape=(n,3,128,128))
    allowed=sorted(m['splits']['train']+m['splits']['validation']);train=set(m['splits']['train'])
    by_file={};dimensions=Counter();hashes={};details=[]
    for row in allowed:
        record=m['records'][row];by_file.setdefault(record['file'],{})[record['row']]=row
    audit=json.loads(Path('artifacts/official_dataset/audit.json').read_text())
    for spec in audit['files']:
        path=Path('artifacts/official_dataset')/spec['name'];assert sha(path)==spec['sha256']
        selected=by_file[spec['name']];offset=0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128,columns=['image','label']):
            # Unselected JPEG payloads are never decoded, inspected or copied.
            for local in range(batch.num_rows):
                source_row=offset+local
                if source_row not in selected:continue
                row=selected[source_row];source=batch.slice(local,1).to_pylist()[0]
                with Image.open(BytesIO(source['image']['bytes'])) as im:rgb=im.convert('RGB')
                assert source['label']==m['labels'][row]
                if m['labels'][row]==6:assert rgb.size==(256,256)
                assert hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()==m['records'][row]['pixel_sha256']
                low=rgb.resize((128,128),Image.Resampling.BILINEAR)
                assert np.array_equal(np.asarray(low).transpose(2,0,1),old[row])
                arr=np.asarray(rgb.resize((256,256),Image.Resampling.BILINEAR)).transpose(2,0,1);pixels[row]=arr
                hashes[str(row)]=hashlib.sha256(arr.tobytes()).hexdigest();dimensions['%sx%s'%rgb.size]+=1
                if row in train:
                    up=np.asarray(low.resize((256,256),Image.Resampling.BILINEAR),dtype=np.float32)
                    mse=float(np.square(arr.transpose(1,2,0).astype(np.float32)-up).mean())
                    details.append({'row':row,'reconstruction_mse_byte_scale':mse})
            offset+=batch.num_rows
        pixels.flush();print('Native rows verified',len(hashes),flush=True)
    assert len(hashes)==len(allowed)
    atomic_save({'cached_row_ids':allowed,'pixel_sha256':hashes,'source_dimensions':dict(dimensions),
        'decoded_test_or_quarantine_rows':0,'source_files':audit['files'],
        'source_read_note':'Parquet row groups may contain excluded encoded payloads; only allowed rows decoded',
        'training_detail':{'rows':len(details),'mean_roundtrip_mse':float(np.mean([d['reconstruction_mse_byte_scale'] for d in details])),
            'nonzero_rows':sum(d['reconstruction_mse_byte_scale']>0 for d in details),
            'meaning':'128 down/up loses spatial information; this is not proof that lost detail discriminates disease'}},ROOT/'source_audit.json')
    view={**m,'preprocessing':{**m['preprocessing'],'resize':[256,256]},'native_resolution_view':{
        'parent_manifest':{'path':str((PARENT/'manifest.json').resolve()),'sha256':digest},
        'audit':{'path':str((ROOT/'source_audit.json').resolve()),'sha256':sha(ROOT/'source_audit.json')}}}
    atomic_save(view,cache/'manifest.json');inspect_manifest(cache)
    _,theory=cherry_cap3_weights(view)
    assert theory==json.loads(Path('artifacts/phase7/theoretical_sampling.json').read_text())
    atomic_save(theory,ROOT/'theoretical_sampling.json')
    shutil.copyfile(args.directive, ROOT / 'user_directive.md')
    print('PREPARED: genuine native development pixels; test/quarantine absent',flush=True)


if __name__=='__main__':main()
