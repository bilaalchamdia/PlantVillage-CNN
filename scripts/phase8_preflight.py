"""Metal feasibility and checkpoint/CPU inference checks; synthetic data only."""
import hashlib
import json
from pathlib import Path
import tempfile
import time
import torch
from plant_disease_cnn.research.training import make_model,atomic_save

ROOT=Path('artifacts/phase8')


def main():
    torch.set_num_threads(8);torch.manual_seed(42);model=make_model('v1')
    h=hashlib.sha256()
    for k,t in sorted(model.state_dict().items()):h.update(k.encode());h.update(t.numpy().tobytes())
    assert h.hexdigest()==json.loads((ROOT/'preregistration.json').read_text())['initial_state_sha256']
    assert sum(p.numel() for p in model.parameters())==1183239
    model=model.to('mps');x=torch.rand(64,3,256,256,device='mps');y=torch.arange(64,device='mps')%39
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    timings=[];mem=[]
    for _ in range(3):
        start=time.perf_counter();model.train();opt.zero_grad(set_to_none=True)
        out=model(x);assert out.shape==(64,39)
        loss=torch.nn.functional.cross_entropy(out,y);loss.backward();opt.step();torch.mps.synchronize()
        timings.append(time.perf_counter()-start)
        mem.append({'active_bytes':torch.mps.current_allocated_memory(),'driver_bytes':torch.mps.driver_allocated_memory()})
    model.eval();sample=x[:2].detach();metal=model(sample).detach().cpu()
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'fixture.pt';torch.save(model.cpu().state_dict(),p)
        restored=make_model('v1');restored.load_state_dict(torch.load(p,weights_only=True));restored.eval()
        with torch.inference_mode():cpu=restored(sample.cpu())
    torch.testing.assert_close(cpu,metal,rtol=1e-3,atol=1e-4)
    atomic_save({'synthetic_only':True,'parameters':1183239,'output_shape':[64,39],
        'batch64_training_step_seconds':timings,'memory_samples':mem,
        'memory_scope':'Post-step active/driver observations, not instrumented transient peak',
        'cpu_metal_max_logit_difference':(cpu-metal).abs().max().item(),
        'cpu_metal_predictions_equal':torch.equal(cpu.argmax(1),metal.argmax(1)),
        'checkpoint_reload_passed':True,'fresh_real_run_required':True},ROOT/'feasibility.json')
    print('Batch64 native Metal forward/backward and checkpoint/CPU inference passed',flush=True)


if __name__=='__main__':main()
