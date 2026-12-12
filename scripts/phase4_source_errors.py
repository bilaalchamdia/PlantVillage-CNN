"""Reconcile selected validation failures with their original Parquet records."""

from io import BytesIO
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq
import torch

from plant_disease_cnn.research.data import inspect_manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=Path('artifacts/official_cache_v1'))
    parser.add_argument('--errors',type=Path,default=Path('artifacts/phase4_selected_errors/errors.json'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/phase4_source_error_audit'))
    parser.add_argument('--only-row',type=int,action='append')
    args=parser.parse_args()
    output=args.output;output.mkdir(exist_ok=False)
    metadata,digest=inspect_manifest(args.cache)
    errors=json.loads(args.errors.read_text())['errors']
    if args.only_row:
        errors=[e for e in errors if e['official_row_id'] in args.only_row]
        if {e['official_row_id'] for e in errors}!=set(args.only_row):raise ValueError('Requested row is not a saved validation error')
    pixels=torch.from_file(str(args.cache/'pixels.uint8'),
        size=len(metadata['labels'])*3*128*128,dtype=torch.uint8).reshape(-1,3,128,128)
    files={};results=[]
    for error in errors:
        row=error['official_row_id'];assert row in metadata['splits']['validation']
        source=metadata['records'][row];name=source['file'];local=source['row']
        if name not in files:files[name]=pq.ParquetFile(Path('artifacts/official_dataset')/name)
        parquet=files[name];offset=0;record=None
        for group in range(parquet.num_row_groups):
            count=parquet.metadata.row_group(group).num_rows
            if offset<=local<offset+count:
                record=parquet.read_row_group(group,columns=['image','label']).slice(local-offset,1).to_pylist()[0]
                break
            offset+=count
        if record is None:raise ValueError('Missing original row')
        with Image.open(BytesIO(record['image']['bytes'])) as image:
            rgb=image.convert('RGB')
            original_digest=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
            resized=rgb.resize((128,128),Image.Resampling.BILINEAR)
            fresh=torch.frombuffer(bytearray(resized.tobytes()),dtype=torch.uint8).reshape(128,128,3).permute(2,0,1)
            checks={'official_row_id':row,'source_file':name,'source_row':local,
                'source_label_matches':record['label']==metadata['labels'][row],
                'original_pixel_hash_matches':original_digest==source['pixel_sha256'],
                'cached_resized_pixels_match':torch.equal(fresh,pixels[row]),
                'original_dimensions':list(rgb.size)}
            if row in (args.only_row or (6870,25973,4506)):rgb.save(output/f'row_{row}_original.png')
        if not all(checks[k] for k in ('source_label_matches','original_pixel_hash_matches','cached_resized_pixels_match')):
            raise RuntimeError(f'Source/cache mismatch: {checks}')
        results.append(checks)
    report={'manifest_sha256':digest,'validation_records_checked':len(results),'records':results,
            'labels_changed':False,'test_evaluated':False,
            'interpretation':'Source/cache correspondence verified; annotation correctness requires independent expertise, not model agreement'}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Source, label and resized-cache correspondence verified for',len(results),'selected validation errors')


if __name__=='__main__':main()
