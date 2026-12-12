"""Read-only inference diagnostic on training-only sentinel images."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import torch

from plant_disease_cnn import CNNConfig
from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.training import make_model, choose_device


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=Path('artifacts/independence_v3/cache'))
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--output',type=Path,default=Path('artifacts/independence_v3/inference_consistency.json'))
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--report-only',action='store_true',help='Keep failed tolerance observations in the report without a nonzero exit')
    args=parser.parse_args();output=args.output;device=choose_device(args.device)
    if output.exists():
        raise FileExistsError('Preserve completed inference diagnostics')
    metadata, digest = inspect_manifest(args.cache)
    parent, _ = inspect_manifest(Path('artifacts/official_cache_v1'))
    eligible = set(parent['splits']['train']) & set(metadata['splits']['train'])
    rows = []
    for label in range(39):
        candidates = sorted(i for i in eligible if metadata['labels'][i] == label)
        if len(candidates) < 4:
            raise ValueError('Insufficient training-only sentinels for a class')
        rows.extend(candidates[:4])
    if args.checkpoint:
        selected={'checkpoint_path':str(args.checkpoint.resolve()),
                  'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()}
    else:
        freeze = json.loads(Path('artifacts/phase4_integrity/optimisation_freeze.json').read_text())
        selected = freeze['frozen_candidate']
    checkpoint = Path(selected['checkpoint_path'])
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != selected['checkpoint_sha256']:
        raise ValueError('Frozen checkpoint changed')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if args.checkpoint and saved['manifest_sha256']!=digest:raise ValueError('Diagnostic checkpoint protocol differs')
    model = make_model(saved['model_type'], CNNConfig.from_dict(saved['model_config']),
                       allow_custom_architecture=saved.get('allow_custom_architecture', False))
    model.load_state_dict(saved['model_state_dict'], strict=True)
    model.to(device).eval()
    torch.set_num_threads(8)
    before = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    pixels = torch.from_file(str(args.cache / 'pixels.uint8'), shared=False,
                             size=len(metadata['labels'])*3*128*128, dtype=torch.uint8)
    images = pixels.reshape(-1, 3, 128, 128)[rows].float().div_(255)
    order = torch.arange(len(rows))
    with torch.inference_mode():
        def predict(indices, batch):
            logits = torch.cat([model(images[index].to(device)).cpu() for index in indices.split(batch)])
            return logits[indices.argsort()]
        reference = predict(order, 1)
        results = {}
        for name, indices, batch in [('repeat_batch1', order, 1), ('batch16', order, 16),
                                      ('batch64', order, 64), ('reversed_batch64', order.flip(0), 64)]:
            logits = predict(indices, batch)
            results[name] = {
                'batch_size': batch, 'finite_logits': bool(torch.isfinite(logits).all()),
                'max_absolute_logit_difference': float((logits-reference).abs().max()),
                'max_absolute_probability_difference': float((logits.softmax(1)-reference.softmax(1)).abs().max()),
                'changed_predictions': int((logits.argmax(1) != reference.argmax(1)).sum()),
                'logits_within_tolerance': torch.allclose(logits, reference, atol=1e-5, rtol=1e-5)}
    unchanged = all(torch.equal(value.detach().cpu(), before[key]) for key, value in model.state_dict().items())
    result = {
        'checkpoint': selected, 'manifest_sha256': digest,
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'device': str(device), 'dtype': 'float32', 'threads': 8, 'hardware': platform.machine(),
        'torch_version': str(torch.__version__), 'row_ids': rows, 'samples': len(rows),
        'sampling': 'First four rows per class in the intersection of historical and repaired training partitions',
        'all_modules_in_eval_mode': all(not module.training for module in model.modules()),
        'all_state_and_bn_buffers_unchanged': unchanged,
        'finite_reference_logits': bool(torch.isfinite(reference).all()),
        'tolerance': {'atol': 1e-5, 'rtol': 1e-5}, 'comparisons': results,
        'test_evaluated': False, 'validation_evaluated': False,
        'scope': 'Software inference consistency on these sentinels/device only; no accuracy, calibration, independence or general stability claim'}
    result['prediction_consistency_passed']=(unchanged and result['all_modules_in_eval_mode'] and result['finite_reference_logits']
        and all(v['finite_logits'] and v['changed_predictions']==0 for v in results.values()))
    result['numeric_tolerance_passed']=all(v['logits_within_tolerance'] for v in results.values())
    result['passed'] = (result['all_modules_in_eval_mode'] and unchanged and result['finite_reference_logits']
                        and all(v['finite_logits'] and v['changed_predictions'] == 0
                                and v['logits_within_tolerance'] for v in results.values()))
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('row_ids', 'checkpoint')}, indent=2))
    if not result['passed'] and not args.report_only:
        raise RuntimeError('Inference consistency diagnostic failed; inspect saved results')


if __name__ == '__main__':
    main()
