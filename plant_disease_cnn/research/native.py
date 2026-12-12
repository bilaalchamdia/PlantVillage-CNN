"""Strict resolution-only view of an already accepted frozen Protocol E.

Source identities, splits, quarantine and research limitations inherit the
validated parent. Only train/validation rows have pixels; sealed rows stay holes.
"""
import hashlib
import json
from pathlib import Path


def validate_native_metadata(metadata):
    from .data import inspect_manifest
    spec=metadata['native_resolution_view']
    parent_path=Path(spec['parent_manifest']['path'])
    if hashlib.sha256(parent_path.read_bytes()).hexdigest()!=spec['parent_manifest']['sha256']:
        raise ValueError('Native parent hash mismatch')
    parent,_=inspect_manifest(parent_path.parent)
    if 'native_resolution_view' in parent:raise ValueError('Nested native views forbidden')
    if spec['parent_manifest']['sha256']!='b862a2c623ed5965b4ab23bfa160d438471d90953deb882be510ad37bfa04fde':
        raise ValueError('Native view requires frozen Protocol E')
    expected={**parent,'preprocessing':{**parent['preprocessing'],'resize':[256,256]},'native_resolution_view':spec}
    if metadata!=expected:raise ValueError('Native view changed more than resolution')
    audit_path=Path(spec['audit']['path'])
    raw=audit_path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=spec['audit']['sha256']:raise ValueError('Native audit hash mismatch')
    audit=json.loads(raw)
    allowed=sorted(parent['splits']['train']+parent['splits']['validation'])
    if audit['cached_row_ids']!=allowed or audit['decoded_test_or_quarantine_rows']!=0:
        raise ValueError('Native pixel membership mismatch')
    if len(audit['pixel_sha256'])!=len(allowed) or sum(audit['source_dimensions'].values())!=len(allowed):
        raise ValueError('Incomplete native source audit')
    return parent,audit


def inspect_native(root, metadata):
    _,audit=validate_native_metadata(metadata)
    if (root/'pixels.uint8').stat().st_size!=len(metadata['labels'])*3*256*256:
        raise ValueError('Native cache byte size mismatch')
