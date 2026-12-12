"""Unmodified trainer with observational Metal allocation sampling after epochs."""
import time
from pathlib import Path
import torch
from plant_disease_cnn.research import training
from scripts.train_v1 import main


if __name__=='__main__':
    original=training.run_epoch;samples=[]
    def observed_epoch(*args,**kwargs):
        result=original(*args,**kwargs)
        samples.append({'unix':time.time(),'active_bytes':torch.mps.current_allocated_memory(),
            'driver_bytes':torch.mps.driver_allocated_memory()})
        training.atomic_save({'samples':samples,'scope':'After update/train-eval/validation calls; maximum observed allocation, not guaranteed transient peak'},Path('artifacts/phase8/training_memory.json'))
        return result
    training.run_epoch=observed_epoch
    main()
