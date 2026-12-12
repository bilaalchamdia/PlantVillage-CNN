"""Interleaved finalist timings after observed within-session speed variation."""

import json
import hashlib
from pathlib import Path
import random
import statistics
import time

import torch

from plant_disease_cnn import CNNConfig
from plant_disease_cnn.research.training import choose_device, make_model


def main():
    root=Path('artifacts/phase4_interleaved_benchmark');root.mkdir(exist_ok=False)
    files={'baseline':'official_baseline_run1','previous_best':'cnn_v1_aug_bn_refreshed',
           'seed42_raw':'phase4_adamw_plateau_run1','seed42_cma':'phase4_plateau_cma',
           'noise005_cma':'phase4_noise005_bn','avgpool_cma':'phase4_avgpool_bn',
           'seed7_raw':'phase4_plateau_seed7','seed7_cma':'phase4_seed7_cma'}
    device=choose_device('mps');torch.set_num_threads(8)
    metadata=json.loads(Path('artifacts/phase4_evaluation/metrics.json').read_text())
    models={};result={'device':str(device),'method':'forward only, float32 128 RGB zeros; no loading/transforms/transfers; 5 interleaved rounds, 20 warmups then 30 synchronised timed repetitions per model/batch/round',
                     'order_seed':20261101,'batch_sizes':[1,64],'models':{},'round_order':[],
                     'hardware':metadata['hardware'],'torch_version':str(torch.__version__),
                     'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     'limitation':'No concurrent project training; other OS activity, power state and thermal variation are not controlled'}
    for name,directory in files.items():
        path=Path('artifacts')/directory/'best.pt'
        saved=torch.load(path,map_location='cpu',weights_only=True)
        model=make_model(saved.get('model_type','baseline'),CNNConfig.from_dict(saved['model_config']),
                         allow_custom_architecture=saved.get('allow_custom_architecture',False)).to(device).eval()
        model.load_state_dict(saved['model_state_dict'],strict=True);models[name]=model
        result['models'][name]={'checkpoint_path':str(path.resolve()),
            'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'parameters':sum(p.numel() for p in model.parameters()),'rounds':{'1':[],'64':[]}}
    inputs={batch:torch.zeros(batch,3,128,128,device=device) for batch in (1,64)}
    rng=random.Random(20261101)
    with torch.inference_mode():
        for round_index in range(5):
            order=list(models);rng.shuffle(order);result['round_order'].append(order)
            for name in order:
                for batch,x in inputs.items():
                    model=models[name]
                    for _ in range(20):model(x)
                    torch.mps.synchronize();samples=[]
                    for _ in range(30):
                        start=time.perf_counter();model(x);torch.mps.synchronize()
                        samples.append(1000*(time.perf_counter()-start))
                    result['models'][name]['rounds'][str(batch)].append(samples)
            print('Benchmark round',round_index+1,'of 5 complete',flush=True)
    for name,record in result['models'].items():
        record['summary']={}
        for batch,rounds in record['rounds'].items():
            samples=sorted(t for timings in rounds for t in timings)
            medians=[statistics.median(t) for t in rounds];median=statistics.median(samples)
            record['summary'][batch]={'median_ms':median,'p95_ms':samples[142],
                'images_per_second':int(batch)*1000/median,'round_median_min_ms':min(medians),
                'round_median_max_ms':max(medians),'timed_repetitions':len(samples)}
        print(name,record['summary'],flush=True)
    (root/'timings.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
