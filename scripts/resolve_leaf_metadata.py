"""Recover original filenames/author leaf IDs by exact RGB identity, not CNN guesses."""

from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
from threading import local,Lock

from PIL import Image

from plant_disease_cnn import COURSEWORK_CLASS_NAMES
from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.independence import author_ids,camera_key,canonical_class


def main():
    root=Path('artifacts/independence_v1')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=root/'lineage_verified.json')
    parser.add_argument('--archive',type=Path,required=True)
    args=parser.parse_args()
    output=args.output
    if output.exists():raise FileExistsError('Preserve completed lineage audit')
    metadata,digest=inspect_manifest(Path('artifacts/official_cache_v1'))
    mapping_path=root/'source_metadata/leaf-map.json';mapping=json.loads(mapping_path.read_text())
    archive_path=args.archive
    by_hash=defaultdict(list)
    for row,record in enumerate(metadata['records']):by_hash[record['pixel_sha256']].append(row)
    matches=defaultdict(list);errors=[];conflicts=[];count=0
    with ZipFile(archive_path) as archive:
        names=sorted(n for n in archive.namelist() if '/color/' in n and n.lower().endswith(('.jpg','.jpeg','.png')))
    state=local();handles=[];lock=Lock()
    def initialise():
        state.archive=ZipFile(archive_path)
        with lock:handles.append(state.archive)
    try:
        def decode(name):
            try:
                with state.archive.open(name) as stream,Image.open(stream) as image:
                    rgb=image.convert('RGB');sha=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
                return name,sha,None
            except Exception as error:return name,None,str(error)
        with ThreadPoolExecutor(max_workers=8,initializer=initialise) as pool:
            for name,sha,error in pool.map(decode,names):
                count+=1
                if error:errors.append({'name':name,'error':error});continue
                source_class=canonical_class(name.split('/')[-2])
                for row in by_hash.get(sha,[]):
                    target=COURSEWORK_CLASS_NAMES[metadata['labels'][row]]
                    if source_class!=target:
                        conflicts.append({'row':row,'filename':name,'source_class':source_class,'official_class':target});continue
                    matches[row].append({'archive_filename':name,'camera_key':camera_key(name),
                                         'author_leaf_ids':author_ids(name,target,mapping)})
                if count%10000==0:print('Hashed original color sources',count,'of',len(names),flush=True)
    finally:
        for handle in handles:handle.close()
    lineage=[];class_counts=defaultdict(Counter)
    for row in range(len(metadata['labels'])):
        names=matches.get(row,[]);ids=sorted({leaf for n in names for leaf in n['author_leaf_ids']})
        status='author_resolved' if len(ids)==1 else 'author_conflict' if len(ids)>1 else 'filename_only' if names else 'source_unmatched'
        label=metadata['labels'][row];class_counts[COURSEWORK_CLASS_NAMES[label]][status]+=1
        lineage.append({'row':row,'label':label,'status':status,'author_leaf_ids':ids,'sources':names})
    provenance={'repository':'spMohanty/PlantVillage-Dataset','commit':'7f7ecc7e1eaca78107e3affe7cb5abd9427e139a',
        'leaf_map_path':'leaf_grouping/leaf-map.json','leaf_map_sha256':hashlib.sha256(mapping_path.read_bytes()).hexdigest(),
        'archive_path':str(archive_path),'archive_size':archive_path.stat().st_size,
        'join':'SHA-256 of decoded original RGB size and pixel bytes; source class must match official class',
        'test_handling':'Reserved row IDs and pre-existing pixel hashes are used only for lineage audit; no test predictions, human test-image review or test reassignment',
        'original_official_pixels_read':False,'models_used_for_grouping':False}
    result={'manifest_sha256':digest,'provenance':provenance,'archive_color_images_hashed':count,
            'source_reading':'separate ZipFile handle per worker; reject the earlier shared-handle pass',
            'lineage_valid':not errors and not conflicts,
            'decode_errors':errors,'class_conflicts':conflicts,'class_counts':dict(class_counts),
            'status_counts':dict(Counter(r['status'] for r in lineage)),'records':lineage,
            'original_split_changed':False,'test_evaluated':False,
            'limitation':'Only uniquely resolved author IDs establish metadata-based leaf identity; filename-only and unmatched rows remain unresolved'}
    output.write_text(json.dumps(result,indent=2)+'\n')
    print('Lineage counts',result['status_counts'],'class conflicts',len(conflicts),'decode errors',len(errors),flush=True)


if __name__=='__main__':main()
