"""Actual hooked shapes and theoretical conv/linear MACs; no training."""

import csv
import json
from pathlib import Path

import torch
from torch import nn

from plant_disease_cnn import PlantDiseaseCNN, PlantDiseaseCNNV1


def main():
    root=Path('artifacts/cnn_v1_analysis');root.mkdir(exist_ok=False)
    torch.set_num_threads(2);report={}
    for name,model in [('baseline',PlantDiseaseCNN()),('v1',PlantDiseaseCNNV1())]:
        model.eval();runs={}
        for size in (128,256):
            rows=[];handles=[]
            def hook(name):
                def capture(module,inputs,output):
                    macs=0
                    if isinstance(module,nn.Conv2d):
                        macs=output.numel()*module.in_channels//module.groups*module.kernel_size[0]*module.kernel_size[1]
                    elif isinstance(module,nn.Linear):macs=output.numel()*module.in_features
                    rows.append({'layer':name,'type':type(module).__name__,'input':str(list(inputs[0].shape)),
                        'output':str(list(output.shape)),'parameters':sum(p.numel() for p in module.parameters()),'conv_linear_macs':macs})
                return capture
            for layer,module in model.named_modules():
                if layer and not list(module.children()):handles.append(module.register_forward_hook(hook(layer)))
            with torch.inference_mode():model(torch.zeros(1,3,size,size))
            for handle in handles:handle.remove()
            with (root/f'{name}_{size}_layers.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            runs[size]={'layers':rows,'conv_linear_macs':sum(r['conv_linear_macs'] for r in rows)}
        count=sum(p.numel() for p in model.parameters())
        report[name]={'parameters':count,'fp32_parameter_bytes':count*4,'raw_weight_MiB':count*4/2**20,'resolutions':runs}
    (root/'architecture.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:{a:b for a,b in v.items() if a!='resolutions'} for k,v in report.items()},flush=True)


if __name__=='__main__':main()
