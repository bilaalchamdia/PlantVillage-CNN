"""Reusable, checkpointed research runner. Does not evaluate the test partition."""

from dataclasses import asdict, dataclass
import hashlib
import json
import os
import platform
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from .. import CNNConfig, COURSEWORK_CLASS_NAMES, PlantDiseaseCNN, PlantDiseaseCNNV1, V1_CONFIG
from .data import CachedImages, augment, inspect_manifest
from .metrics import classification_metrics
from .independence import check_training_protocol
from .sampling import sqrt_class_weights, cherry_cap3_weights, AuditedWeightedSampler, sampling_summary


@dataclass(frozen=True)
class TrainingConfig:
    model_type: str = "v1"
    epochs: int = 5
    batch_size: int = 64
    lr: float = .001
    optimizer: str = "Adam"
    weight_decay: float = 0.
    scheduler: str = "none"
    patience: int | None = None
    augmentation: bool = False
    augmentation_policy: str = 'mixed'
    sampling_policy: str = 'image'
    seed: int = 42
    device: str = "auto"
    workers: int = 0
    threads: int = 8
    architecture: CNNConfig | None = None
    allow_custom_architecture: bool = False
    noise_std_max: float = .03
    allow_historical_leaf_overlap: bool = False

    def __post_init__(self):
        if self.sampling_policy not in ('image','sqrt_class','sqrt_class_cherry_cap3'):
            raise ValueError('Unsupported sampling policy')
        if self.augmentation_policy not in ('mixed','noise_only','geometry_colour'):
            raise ValueError('Unsupported augmentation policy')
        if type(self.allow_historical_leaf_overlap) is not bool:
            raise ValueError('allow_historical_leaf_overlap must be a boolean')
        if min(self.epochs,self.batch_size,self.lr,self.threads)<=0 or self.workers<0 or self.weight_decay<0:
            raise ValueError("Invalid training settings")
        if self.optimizer not in ("Adam","AdamW") or self.scheduler not in ("none","plateau","step"):
            raise ValueError("Unsupported optimiser/scheduler")
        if self.model_type not in ("baseline","v1","species_v1","crossleaf_v1") or (self.patience is not None and self.patience<1):
            raise ValueError("Invalid model or patience")
        if self.architecture is not None and self.architecture.num_classes!=39:
            raise ValueError("Official training requires 39 outputs")
        if not 0<=self.noise_std_max<=.2:
            raise ValueError('noise_std_max must be in [0, 0.2]')


def choose_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS requested but unavailable; run with Metal access or select CPU")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if device.type not in ("cuda","mps","cpu"):
        raise ValueError("Unsupported device")
    return device


def make_model(kind: str, config: CNNConfig | None = None, *, allow_custom_architecture: bool = False) -> nn.Module:
    if kind == "crossleaf_v1":
        from ..crossleaf import CrossLeafCNN
        return CrossLeafCNN(config,allow_custom_architecture=allow_custom_architecture)
    if kind == "species_v1":
        from ..species import SpeciesCNN
        return SpeciesCNN(config,allow_custom_architecture=allow_custom_architecture)
    if kind == "v1":
        return PlantDiseaseCNNV1(config, allow_custom_architecture=allow_custom_architecture)
    if kind == "baseline":
        return PlantDiseaseCNN(config)
    raise ValueError("Unknown model type")


def atomic_save(value, path: Path, tensor: bool = False) -> None:
    temporary = path.with_suffix(path.suffix+".tmp")
    if tensor:
        torch.save(value,temporary)
    else:
        temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    os.replace(temporary,path)


def seed_worker(worker_id: int) -> None:
    random.seed(torch.initial_seed() % 2**32)


def run_epoch(model, loader, device, optimizer=None, augmentation=False, noise_std_max=.03, augmentation_policy='mixed') -> dict:
    training = optimizer is not None
    model.train(training)
    confusion = torch.zeros(39,39,dtype=torch.long)
    total_loss = 0.
    species_correct=species_total=cherry_species_correct=cherry_species_total=0
    species_loss_sum=0.
    contrastive_sum=0.;contrastive_batches=0;contrastive_anchors=0;contrastive_pairs=0
    probabilities, all_targets = [], []
    with torch.set_grad_enabled(training):
        for step,batch in enumerate(loader,1):
            pixels,targets=batch[:2]
            groups=batch[2].to(device) if len(batch)==3 else None
            images = pixels.to(device,dtype=torch.float32)/255
            targets = targets.to(device)
            if training and augmentation:
                if augmentation_policy == 'noise_only':
                    # One controlled factor: p=.5 per batch, std~U(0,max), clip [0,1].
                    if torch.rand((),device=device).item()<.5:
                        std=torch.rand((),device=device)*noise_std_max
                        images=(images+torch.randn_like(images)*std).clamp(0,1)
                else:
                    images = augment(images,noise_std_max=noise_std_max,noise_blur=augmentation_policy!='geometry_colour')
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss_weight=.25
            if hasattr(model,'forward_features') and training:
                from ..crossleaf import crossleaf_loss,WEIGHT
                logits,features=model.forward_features(images)
                auxiliary,audit=crossleaf_loss(features,targets,groups)
                loss_weight=WEIGHT
                contrastive_sum+=auxiliary.detach().item();contrastive_batches+=int(audit['anchors']>0)
                contrastive_anchors+=audit['anchors'];contrastive_pairs+=audit['pairs']
            elif hasattr(model,'forward_both'):
                from ..species import CLASS_TO_SPECIES
                logits,species_logits=model.forward_both(images)
                species_targets=torch.tensor(CLASS_TO_SPECIES,device=device)[targets]
                auxiliary=nn.functional.cross_entropy(species_logits,species_targets)
                correct=species_logits.argmax(1)==species_targets
                cherry=(targets==6)|(targets==7)
                species_correct+=correct.sum().item();species_total+=len(targets)
                cherry_species_correct+=(correct&cherry).sum().item();cherry_species_total+=cherry.sum().item()
                species_loss_sum+=auxiliary.detach().item()*len(targets)
            else:
                logits = model(images)
                auxiliary=0.
            class_loss = nn.functional.cross_entropy(logits,targets)
            loss=class_loss+loss_weight*auxiliary
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss")
            if training:
                loss.backward()
                # Check a combined norm without synchronising once per parameter.
                norm = nn.utils.clip_grad_norm_(model.parameters(),float("inf"),error_if_nonfinite=True)
                optimizer.step()
            probabilities.append(logits.detach().softmax(1).cpu())
            predicted = logits.detach().argmax(1).cpu()
            actual = targets.cpu()
            all_targets.append(actual)
            confusion += torch.bincount(actual*39+predicted,minlength=1521).reshape(39,39)
            total_loss += class_loss.detach().item()*len(actual)
            if training and step%100==0:
                print(f"batch {step}/{len(loader)} loss={total_loss/confusion.sum().item():.4f}",flush=True)
    total = confusion.sum().item()
    if total != len(loader.dataset):
        raise RuntimeError("Not all examples were scored")
    result=classification_metrics(torch.cat(probabilities),torch.cat(all_targets))
    result['loss']=total_loss/total
    if hasattr(model,'forward_features') and training:
        result['crossleaf']={'valid_anchors':contrastive_anchors,'unordered_pairs':contrastive_pairs,'active_batches':contrastive_batches,'mean_active_batch_loss':contrastive_sum/contrastive_batches if contrastive_batches else None}
    if species_total:
        result['species']={'correct':species_correct,'total':species_total,'accuracy':species_correct/species_total,
            'cherry_correct':cherry_species_correct,'cherry_total':cherry_species_total,
            'cherry_accuracy':cherry_species_correct/cherry_species_total if cherry_species_total else None,
            'loss':species_loss_sum/species_total}
        result['total_objective']=result['loss']+0.25*result['species']['loss']
    return result


def train(config: TrainingConfig, cache: Path, output: Path, resume: Path | None = None) -> dict:
    if output.exists():
        raise FileExistsError("Choose a new run directory; existing results are protected")
    metadata, manifest_hash = inspect_manifest(cache)
    independence_audit=Path(__file__).resolve().parents[2]/'artifacts/independence_v1/independence_audit.json'
    check_training_protocol(metadata,manifest_hash,
        json.loads(independence_audit.read_text()) if independence_audit.exists() else None,
        config.allow_historical_leaf_overlap)
    device = choose_device(config.device)
    torch.set_num_threads(config.threads)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    generator = torch.Generator().manual_seed(config.seed)
    dataset_class=CachedImages
    if config.model_type=="crossleaf_v1":
        from ..crossleaf import GroupedImages
        dataset_class=GroupedImages
    datasets = {s:dataset_class(cache,metadata,s) for s in ("train","validation")}
    weighted_sampler=None;sampling_record={'policy':'image','replacement':False,'epoch_draws':len(datasets['train'])}
    if config.sampling_policy in ('sqrt_class','sqrt_class_cherry_cap3'):
        labels=[metadata['labels'][i] for i in datasets['train'].ids]
        weights,sampling_record=(sqrt_class_weights(labels) if config.sampling_policy=='sqrt_class'
                                 else cherry_cap3_weights(metadata))
        weighted_sampler=AuditedWeightedSampler(weights,len(labels),replacement=True,generator=generator)
    def loader(split, shuffle=False):
        sampler=weighted_sampler if shuffle else None
        return DataLoader(datasets[split],batch_size=config.batch_size,shuffle=shuffle and sampler is None,sampler=sampler,
                          generator=generator if shuffle else torch.Generator().manual_seed(123),
                          num_workers=config.workers,worker_init_fn=seed_worker,
                          # Recreate iterators/workers consistently across a resume;
                          # no stochastic transforms execute inside workers.
                          persistent_workers=False,pin_memory=device.type=="cuda")
    train_loader, train_eval_loader, val_loader = loader("train",True),loader("train"),loader("validation")
    saved = None
    architecture = config.architecture
    allow_custom = config.allow_custom_architecture
    if resume is not None:
        saved = torch.load(resume,map_location="cpu",weights_only=True)
        if saved.get('checkpoint_kind') != 'last':
            raise ValueError('Resume requires last.pt, not inference-only best.pt')
        if saved['model_type'] != config.model_type:
            raise ValueError('Resume model type mismatch')
        recorded = CNNConfig.from_dict(saved['model_config'])
        if architecture is not None and architecture != recorded:
            raise ValueError('Resume architecture mismatch')
        architecture = recorded
        allow_custom = saved.get('allow_custom_architecture',False)
    model = make_model(config.model_type,architecture,allow_custom_architecture=allow_custom).to(device)
    initial_hash = hashlib.sha256()
    if resume is None:
        for key, tensor in sorted(model.state_dict().items()):
            initial_hash.update(key.encode());initial_hash.update(tensor.detach().cpu().numpy().tobytes())
    protocol_id=metadata.get('research_protocol',{}).get('identifier','historical-image-level')
    optimizer = getattr(torch.optim,config.optimizer)(model.parameters(),lr=config.lr,weight_decay=config.weight_decay)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,patience=2,factor=.5) if config.scheduler=="plateau"
                 else torch.optim.lr_scheduler.StepLR(optimizer,step_size=10,gamma=.5) if config.scheduler=='step' else None)
    history=[]; best_loss=None; best_epoch=None; stale=0; start_epoch=1; best_state=None; best_score=None
    if resume is not None:
        expected=asdict(config);previous=saved["training_config"]
        for key in expected:
            if key=='allow_historical_leaf_overlap':continue  # Acknowledgement only; data guard enforced above.
            if key=='noise_std_max' and previous.get(key,.03)==expected[key]:continue
            if key=='augmentation_policy' and previous.get(key,'mixed')==expected[key]:continue
            if key=='sampling_policy' and previous.get(key,'image')==expected[key]:continue
            if key == 'architecture':continue  # Validated semantically against saved model_config above.
            if key == 'allow_custom_architecture':continue  # Restored from the explicit checkpoint contract.
            if key not in ("epochs","device","workers","threads") and expected[key]!=previous.get(key):
                raise ValueError(f"Resume configuration mismatch: {key}")
        if saved['manifest_sha256']!=manifest_hash or tuple(saved['class_names'])!=COURSEWORK_CLASS_NAMES:
            raise ValueError("Resume data contract mismatch")
        model.load_state_dict(saved['model_state_dict'],strict=True)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        if scheduler:scheduler.load_state_dict(saved['scheduler_state_dict'])
        history=saved['history'];start_epoch=saved['epoch']+1
        if start_epoch>config.epochs:raise ValueError("Resume epochs must extend the saved run")
        best_loss=saved['best_loss'];best_epoch=saved['best_epoch'];stale=saved['stale']
        best_state=saved['best_model_state_dict'];best_score=tuple(saved['best_score'])
        random.setstate(saved['python_rng']);torch.set_rng_state(saved['torch_rng'])
        generator.set_state(saved['loader_rng'])
        if device.type=='mps' and saved.get('mps_rng') is not None:torch.mps.set_rng_state(saved['mps_rng'])
        if device.type=='cuda' and saved.get('cuda_rng') is not None:torch.cuda.set_rng_state_all(saved['cuda_rng'])
    output.mkdir(parents=True)
    atomic_save({"training":asdict(config),"model":model.config.to_dict(),"manifest_sha256":manifest_hash,
                 "provenance_protocol_identifier":protocol_id,"fresh_initialisation":resume is None,
                 "initial_state_sha256":initial_hash.hexdigest() if resume is None else None,
                 "resume_source":str(resume.resolve()) if resume is not None else None,
                 "selection_policy":"macro_f1, lower_loss, accuracy, earlier_epoch",
                 "scheduler_details":({'loss_plateau_patience':2,'factor':.5,'threshold':1e-4,'threshold_mode':'rel'} if config.scheduler=='plateau'
                                      else {'kind':'StepLR','step_size':10,'factor':.5,'uses_validation':False} if config.scheduler=='step' else None),
                 "device":str(device),"torch_version":str(torch.__version__),"preprocessing":metadata['preprocessing'],
                 "split_counts":{s:len(ids) for s,ids in metadata['splits'].items()}},output/'configuration.json')
    atomic_save(sampling_record,output/'sampling_policy.json')
    project = Path(__file__).resolve().parents[2]
    source_files = [*project.joinpath('plant_disease_cnn').rglob('*.py'),
                    *project.joinpath('scripts').glob('*.py')]
    hashes = {}
    for source in sorted(source_files):
        relative = source.relative_to(project)
        target = output/'source'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        content = source.read_bytes();target.write_bytes(content)
        hashes[str(relative)] = hashlib.sha256(content).hexdigest()
    atomic_save({'captured':'training-start source snapshot, not a git revision',
                 'sha256':hashes},output/'source_hashes.json')
    atomic_save({'python':platform.python_version(),'platform':platform.platform(),
                 'machine':platform.machine(),'torch':str(torch.__version__),
                 'device':str(device),'threads':config.threads},output/'environment.json')
    stopped=False
    for epoch in range(start_epoch,config.epochs+1):
        started=time.monotonic();lr=optimizer.param_groups[0]['lr']
        update=run_epoch(model,train_loader,device,optimizer,config.augmentation,config.noise_std_max,config.augmentation_policy)
        drawn=weighted_sampler.last_draws if weighted_sampler else range(len(datasets['train']))
        sampling=sampling_summary(datasets['train'],metadata,drawn,config.sampling_policy)
        if sampling['class_draw_counts']!=torch.tensor(update['confusion']).sum(1).tolist():
            raise RuntimeError('Sampler counts disagree with observed training labels')
        training=run_epoch(model,train_eval_loader,device)
        validation=run_epoch(model,val_loader,device)
        history.append({'epoch':epoch,'training_update':update,'training_sampling':sampling,'training_eval':training,
                        'validation':validation,'lr':lr,'duration_seconds':time.monotonic()-started})
        score=(validation['macro_f1'],-validation['loss'],validation['accuracy'])
        improved=best_score is None or score>best_score
        if improved:
            best_score=score;best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        loss_improved=best_loss is None or validation['loss']<best_loss
        if loss_improved:best_loss=validation['loss'];stale=0
        else:stale+=1
        if scheduler:
            if config.scheduler=='plateau':scheduler.step(validation['loss'])
            else:scheduler.step()
        payload={'checkpoint_kind':'last','allow_custom_architecture':allow_custom,'best_score':best_score,'model_type':config.model_type,'model_config':model.config.to_dict(),
                 'provenance_protocol_identifier':protocol_id,
                 'model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                 'optimizer_state_dict':optimizer.state_dict(),'scheduler_state_dict':scheduler.state_dict() if scheduler else None,
                 'epoch':epoch,'history':history,'training_config':asdict(config),'best_loss':best_loss,'best_epoch':best_epoch,
                 'best_model_state_dict':best_state,'stale':stale,'manifest_sha256':manifest_hash,
                 'class_names':list(COURSEWORK_CLASS_NAMES),'preprocessing':metadata['preprocessing'],
                 'dataset_revision':metadata['dataset_revision'],'torch_rng':torch.get_rng_state(),
                 'python_rng':random.getstate(),'loader_rng':generator.get_state(),
                 'mps_rng':torch.mps.get_rng_state().cpu() if device.type=='mps' else None,
                 'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None}
        atomic_save(payload,output/'last.pt',True)
        if improved or (resume is not None and not (output/'best.pt').exists()):
            atomic_save({'checkpoint_kind':'inference','allow_custom_architecture':allow_custom,'model_type':config.model_type,
                         'provenance_protocol_identifier':protocol_id,
                         'model_config':model.config.to_dict(),'model_state_dict':best_state,'epoch':best_epoch,
                         'class_names':list(COURSEWORK_CLASS_NAMES),'preprocessing':metadata['preprocessing'],
                         'dataset_revision':metadata['dataset_revision'],'manifest_sha256':manifest_hash,
                         'selection_policy':'macro_f1, lower_loss, accuracy, earlier_epoch'},output/'best.pt',True)
        stopped=config.patience is not None and stale>=config.patience
        atomic_save({'history':history,'best_epoch':best_epoch,'best_loss':best_loss,'completed':False,
                     'early_stopped':stopped,'test_evaluated':False},output/'report.json')
        print(f"EPOCH {epoch}: train={training['accuracy']:.4f} val={validation['accuracy']:.4f} loss={validation['loss']:.4f}",flush=True)
        if stopped:break
    model.load_state_dict(best_state,strict=True)
    best=run_epoch(model,val_loader,device)
    reference=next(row['validation'] for row in history if row['epoch']==best_epoch)
    if best['confusion']!=reference['confusion']:raise RuntimeError("Best state restoration mismatch")
    report={'history':history,'best_epoch':best_epoch,'best_validation':best,'completed':True,
            'early_stopped':stopped,'test_evaluated':False,'checkpoint_restoration_verified':True}
    atomic_save(report,output/'report.json')
    return report
