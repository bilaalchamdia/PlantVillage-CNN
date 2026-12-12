"""Check publisher metadata without downloading images or changing the 39-class data."""

import ast
import hashlib
import json
import ssl
from pathlib import Path
import urllib.request

import pyarrow.parquet as pq
import certifi


def main():
    root=Path('artifacts/independence_v2');root.mkdir(parents=True,exist_ok=True)
    output=root/'huggingface_source_audit.json'
    if output.exists():raise FileExistsError('Preserve completed source audit')
    revision='9e97599868962bd0079b8db4b7f1efa9185fa1e7'
    base=f'https://huggingface.co/datasets/mohanty/PlantVillage/resolve/{revision}'
    files={'leaf_grouping/leaf-map.json':'huggingface_leaf_map.json',
           'plant_village.py':'huggingface_loader.py','README.md':'huggingface_README.md'}
    fetched={}
    for path,name in files.items():
        destination=root/'source_metadata'/name
        if destination.exists():
            data=destination.read_bytes()  # Resume a metadata-only download, never replace it.
        else:
            context=ssl.create_default_context(cafile=certifi.where())
            with urllib.request.urlopen(base+'/'+path,timeout=45,context=context) as response:
                data=response.read(5_000_001)
            if len(data)>5_000_000:raise ValueError('Unexpected metadata size; image downloads are not allowed here')
            with destination.open('xb') as stream:stream.write(data)
        fetched[path]={'url':base+'/'+path,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
    hf=json.loads((root/'source_metadata/huggingface_leaf_map.json').read_text())
    previous=json.loads(Path('artifacts/independence_v1/source_metadata/leaf-map.json').read_text())
    loader=(root/'source_metadata/huggingface_loader.py').read_text();classes=None
    for node in ast.parse(loader).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_CLASS_NAMES' for t in node.targets):
            classes=ast.literal_eval(node.value)
    official=json.loads(Path('artifacts/official_dataset/audit.json').read_text())
    schemas={spec['name']:pq.ParquetFile(Path('artifacts/official_dataset')/spec['name']).schema_arrow.names
             for spec in official['files']}
    result={'coursework_dataset':'DScomp380/plant_village','coursework_revision':official['revision'],
        'coursework_fields_by_file':schemas,'coursework_classes':len(official['class_names']),
        'author_dataset':'mohanty/PlantVillage','author_revision':revision,'author_classes':len(classes),
        'author_leaf_map_keys':len(hf),'same_leaf_map_as_pinned_github':hf==previous,
        'extra_hf_leaf_keys':len(set(hf)-set(previous)),
        'hf_loader_generates_fallback_ids':'fallback_' in loader,
        'files':fetched,'new_image_dataset_downloaded':False,'test_evaluated':False,
        'dataset_swapped':False,'interpretation':'A fallback filename identifier is not a verified physical-leaf identity. The author distribution has 38 classes; the coursework label contract remains 39.'}
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2),flush=True)


if __name__=='__main__':main()
