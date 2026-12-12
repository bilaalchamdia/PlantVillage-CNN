"""Reconcile an exact, class-wide camera-prefix rename against two author tables."""

from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path

from plant_disease_cnn import COURSEWORK_CLASS_NAMES
from plant_disease_cnn.research.independence import reconcile_namespace,validate_namespace_proof


def main():
    root=Path('artifacts/independence_v3');output=root/'lineage_reconciled.json'
    if output.exists():raise FileExistsError('Preserve completed identity reconciliation')
    base_path=Path('artifacts/independence_v1/lineage_verified.json')
    map_path=Path('artifacts/independence_v1/source_metadata/leaf-map.json')
    csv_path=Path('artifacts/independence_v2/source_metadata/Tomato___Target_Spot.csv')
    base=json.loads(base_path.read_text());mapping=json.loads(map_path.read_text())
    if not base.get('lineage_valid'):raise ValueError('Invalid base lineage')
    with csv_path.open(newline='') as f:table=list(csv.DictReader(f))
    rule={'class_name':'Tomato___Target_Spot','source_prefix':'com.g_tgs_fl ','author_prefix':'com.g_fl '}
    records,summary=reconcile_namespace(base['records'],mapping,table,rule)
    def spec(path):return {'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    result={**base,'records':records,'namespace_reconciliation':{
        'base_lineage':spec(base_path),'author_map':spec(map_path),'author_csv':spec(csv_path),
        'author_csv_repository':'spMohanty/PlantVillage-Dataset',
        'author_csv_commit':'7f7ecc7e1eaca78107e3affe7cb5abd9427e139a',
        'author_csv_git_blob_sha':'b2e3e54c1bb164fbc32632986646b3feb4022644',
        'author_csv_storage':'UTF-8 text with CRLF normalised to LF',
        'rule':rule,'summary':summary,
        'scope':'Exact reversible filename-prefix reconciliation, preserving all frame-number characters; no numeric proximity or image-similarity identity inference'},
        'status_counts':dict(Counter(r['status'] for r in records))}
    counts=defaultdict(Counter)
    for r in records:counts[COURSEWORK_CLASS_NAMES[r['label']]][r['status']]+=1
    result['class_counts']={k:dict(v) for k,v in counts.items()}
    validate_namespace_proof(result)
    root.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n')
    (root/'namespace_reconciliation.json').write_text(json.dumps(result['namespace_reconciliation'],indent=2)+'\n')
    print(json.dumps({'status_counts':result['status_counts'],'proof':summary},indent=2))


if __name__=='__main__':main()
