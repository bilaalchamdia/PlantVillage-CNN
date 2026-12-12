"""Validated access to the existing split; never silently generate partitions."""

import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from ..coursework import COURSEWORK_CLASS_NAMES, COURSEWORK_DATASET_REVISION
from .independence import GROUPED_MANIFEST_SCHEMA, RESEARCH_MANIFEST_SCHEMA, validate_group_split, validate_identity_links


def flagged_validation_ids(audit: dict) -> set[int]:
    """Use complete IDs; legacy examples are accepted only if provably complete."""
    if 'flagged_validation_row_ids' in audit:
        rows=audit['flagged_validation_row_ids'];result=set(rows)
        if len(result)!=len(rows):raise ValueError('Duplicate flagged validation IDs')
    else:
        result={p['validation_row'] for p in audit['examples']}
    if len(result)!=audit['flagged_validation_records']:
        raise ValueError('Audit examples are capped/incomplete: regenerate flagged_validation_row_ids')
    return result


def inspect_manifest(root: Path) -> tuple[dict, str]:
    path = root / "manifest.json"
    raw = path.read_bytes()
    metadata = json.loads(raw)
    if 'native_resolution_view' in metadata:
        from .native import inspect_native
        inspect_native(root, metadata)
        return metadata, hashlib.sha256(raw).hexdigest()
    if tuple(metadata["class_names"]) != COURSEWORK_CLASS_NAMES:
        raise ValueError("Official label order mismatch")
    if metadata["dataset_revision"] != COURSEWORK_DATASET_REVISION:
        raise ValueError("Dataset revision mismatch")
    preprocessing=metadata['preprocessing']
    expected={'mode':'RGB','resize':[128,128],'interpolation':'Pillow bilinear','scale':'/255'}
    if any(preprocessing.get(key)!=value for key,value in expected.items()) or preprocessing.get('augmentation') is not None:
        raise ValueError('Cache preprocessing contract mismatch')
    if len(metadata['records'])!=len(metadata['labels']) or any(type(y) is not int or not 0<=y<39 for y in metadata['labels']):
        raise ValueError('Invalid record count or class index')
    if set(metadata['splits']) != {'train', 'validation', 'test'}:
        raise ValueError('Unexpected modelling partitions')
    size = len(metadata['labels'])
    if any(type(i) is not int or not 0 <= i < size for ids in metadata['splits'].values() for i in ids):
        raise ValueError('Invalid row IDs')
    grouped = metadata.get('schema') in (GROUPED_MANIFEST_SCHEMA, RESEARCH_MANIFEST_SCHEMA)
    if not grouped and any(k in metadata for k in ('group_ids', 'quarantined_row_ids', 'cohorts')):
        raise ValueError('Grouped metadata requires the versioned grouped schema')
    if grouped:
        _inspect_grouped_protocol(root, metadata)
    if metadata.get('schema') == RESEARCH_MANIFEST_SCHEMA:
        from .protocols import validate_research_acceptance
        validate_research_acceptance(metadata)
    sets = {name: set(ids) for name, ids in metadata["splits"].items()}
    if any(len(sets[name]) != len(ids) for name, ids in metadata["splits"].items()):
        raise ValueError("Repeated row IDs in a split")
    if sets["train"] & sets["validation"] or sets["train"] & sets["test"] or sets["validation"] & sets["test"]:
        raise ValueError("Overlapping split rows")
    quarantined = set(metadata.get('quarantined_row_ids', []))
    if set.union(*sets.values()) | quarantined != set(range(len(metadata["labels"]))):
        raise ValueError("Partitions do not cover the dataset")
    hashes = {}
    if any(record['label'] != label for record, label in zip(metadata['records'], metadata['labels'])):
        raise ValueError('Record/label disagreement')
    for split, ids in sets.items():
        labels = {metadata["labels"][i] for i in ids}
        if labels != set(range(39)):
            raise ValueError(f"Missing classes in {split}")
        hashes[split] = {metadata["records"][i]["pixel_sha256"] for i in ids}
        if any(metadata["records"][i]["label"] != metadata["labels"][i] for i in ids):
            raise ValueError("Record/label disagreement")
    if hashes["train"] & hashes["validation"] or hashes["train"] & hashes["test"] or hashes["validation"] & hashes["test"]:
        raise ValueError("Exact decoded-pixel leakage")
    expected = len(metadata["labels"]) * 3 * 128 * 128
    if (root / "pixels.uint8").stat().st_size != expected:
        raise ValueError("Cache size mismatch")
    return metadata, hashlib.sha256(raw).hexdigest()


def _read_provenance(spec: dict) -> tuple[Path, dict]:
    source = Path(spec['path'])
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != spec['sha256']:
        raise ValueError('Provenance content hash mismatch')
    return source, json.loads(content)


def _inspect_grouped_protocol(root: Path, metadata: dict) -> None:
    parent_path, parent = _read_provenance(metadata['provenance']['parent'])
    _, draft = _read_provenance(metadata['provenance']['draft'])
    _, lineage = _read_provenance(metadata['provenance']['lineage'])
    parent_sha = metadata['provenance']['parent']['sha256']
    if draft['parent_manifest_sha256'] != parent_sha or lineage['manifest_sha256'] != parent_sha:
        raise ValueError('Grouped protocol source mismatch')
    for key in ('records', 'labels', 'class_names', 'dataset_revision', 'preprocessing'):
        if metadata[key] != parent[key]:
            raise ValueError('Grouped protocol changed source records or transforms')
    for key in ('splits', 'quarantined_row_ids', 'group_ids', 'author_resolved_row_ids'):
        if metadata[key] != draft[key]:
            raise ValueError('Grouped protocol differs from its audited draft')
    if not (root/'pixels.uint8').samefile(parent_path.parent/'pixels.uint8'):
        raise ValueError('Grouped cache must reuse the unchanged parent pixel file')
    validate_group_split(metadata['splits'], metadata['quarantined_row_ids'], metadata['group_ids'],
                         parent['splits']['test'], len(metadata['labels']))
    resolved = validate_identity_links(metadata['records'], metadata['group_ids'], lineage)
    if metadata['author_resolved_row_ids'] != resolved:
        raise ValueError('Author identity coverage is not supported by lineage')
    known = set(resolved)
    validation = metadata['splits']['validation']
    expected = {'author_resolved_validation': [i for i in validation if i in known],
                'unresolved_validation': [i for i in validation if i not in known]}
    if metadata['cohorts'] != expected:
        raise ValueError('Incorrect identity-cohort membership')
    unknown = set().union(*map(set, metadata['splits'].values())) - known
    if type(metadata['training_ready']) is not bool or type(metadata['complete_physical_leaf_independence_certified']) is not bool:
        raise ValueError('Protocol readiness/certification must be explicit booleans')
    if unknown and (metadata['training_ready'] or metadata['complete_physical_leaf_independence_certified']):
        raise ValueError('Unresolved identities cannot be certified or marked training-ready')


class CachedImages(Dataset):
    """Lazy per-process memory mapping; DataLoader stacks uint8 before transfer."""

    def __init__(self, root: Path, metadata: dict, split: str) -> None:
        self.path = str(root / "pixels.uint8")
        self.ids = metadata["splits"][split]
        self.labels = metadata["labels"]
        self.resolution = metadata['preprocessing']['resize'][0]
        if 'native_resolution_view' in metadata and split not in ('train', 'validation'):
            raise ValueError('Native research cache excludes sealed test and quarantine pixels')
        self._pixels = None

    def __len__(self) -> int:
        return len(self.ids)

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_pixels": None}

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if self._pixels is None:
            self._pixels = torch.from_file(self.path, shared=False,
                size=len(self.labels)*3*self.resolution*self.resolution, dtype=torch.uint8).reshape(-1,3,self.resolution,self.resolution)
        row = self.ids[index]
        return self._pixels[row], self.labels[row]


def augment(images: torch.Tensor, noise_std_max: float = .03, noise_blur: bool = True) -> torch.Tensor:
    """Optional train-only flips, ±15° rotation and mild colour variation.

    No validation/test caller invokes this function. Random draws are CPU-side
    to permit captured CPU RNG state across supported devices.
    """
    count = len(images)
    result = images.clone()
    horizontal = torch.rand(count) < .5
    vertical = torch.rand(count) < .5
    result[horizontal] = result[horizontal].flip(-1)
    result[vertical] = result[vertical].flip(-2)
    angles = (torch.rand(count)*2-1) * (15*torch.pi/180)
    theta = torch.zeros(count,2,3)
    theta[:,0,0] = theta[:,1,1] = angles.cos()
    theta[:,0,1] = -angles.sin()
    theta[:,1,0] = angles.sin()
    grid = F.affine_grid(theta.to(images.device), images.shape, align_corners=False)
    result = F.grid_sample(result, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    brightness = (0.9+0.2*torch.rand(count,1,1,1)).to(images.device)
    saturation = (0.9+0.2*torch.rand(count,1,1,1)).to(images.device)
    gray = (result * result.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
    result=((gray+saturation*(result-gray))*brightness).clamp(0,1)
    # Added for the separately named augmentation experiment after measuring
    # the unaugmented V1's noise/blur failure. Disabled in the initial run.
    if noise_blur and torch.rand(()).item()<.5:
        sigma=.5+.5*torch.rand(()).item()
        x=torch.arange(-2,3,dtype=result.dtype,device=result.device)
        kernel=(-x.square()/(2*sigma*sigma)).exp();kernel/=kernel.sum()
        weights=(kernel[:,None]*kernel[None,:])[None,None].expand(3,1,5,5)
        result=F.conv2d(F.pad(result,(2,2,2,2),mode='reflect'),weights,groups=3)
    if noise_blur and torch.rand(()).item()<.5:
        std=noise_std_max*torch.rand(()).item()
        result=(result+torch.randn(result.shape).to(result.device)*std).clamp(0,1)
    return result
