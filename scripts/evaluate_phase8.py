"""Existing full evaluation at native resolution with source-scaled blur/timing."""
import functools
import sys
import time
import statistics
import torch
from torch.nn import functional as F
from scripts import evaluate_phase5 as evaluation


def benchmark(model,device):
    results={};model.eval()
    with torch.inference_mode():
        for batch in (1,64):
            x=torch.zeros(batch,3,256,256,device=device)
            for _ in range(10):model(x)
            torch.mps.synchronize();times=[]
            for _ in range(30):
                start=time.perf_counter();model(x);torch.mps.synchronize();times.append(time.perf_counter()-start)
            med=statistics.median(times)
            results[batch]={'median_ms':1000*med,'p95_ms':1000*sorted(times)[28],
                'images_per_second':batch/med,'warmup':10,'repeats':30,'resolution':[256,256]}
    return results


def main():
    original=evaluation.perturb
    def native_perturb(images,kind,generator):
        if kind!='blur_sigma1':return original(images,kind,generator)
        x=torch.arange(-4,5,dtype=images.dtype,device=images.device);k=(-x.square()/8).exp();k/=k.sum()
        kernel=(k[:,None]*k[None,:])[None,None].expand(3,1,9,9)
        return F.conv2d(F.pad(images,(4,4,4,4),mode='reflect'),kernel,groups=3)
    evaluation.perturb=native_perturb;evaluation.benchmark=benchmark
    evaluation.main()


if __name__=='__main__':main()
