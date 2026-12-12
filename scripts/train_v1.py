"""Command-line entry point for the reusable V1 research runner."""

from dataclasses import asdict
import argparse
import json
import torch
from pathlib import Path

from plant_disease_cnn.research.training import TrainingConfig, train, make_model
from plant_disease_cnn import CNNConfig
from plant_disease_cnn.tracking.clearml_utils import ClearMLTracker


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=Path('artifacts/official_cache_v1'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/cnn_v1_run1'))
    parser.add_argument('--profile',type=Path,help='Explicit TrainingConfig JSON; CLI overrides only when supplied')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--allow-custom-architecture',action='store_true',default=None)
    parser.add_argument('--epochs',type=int,default=None)
    parser.add_argument('--batch-size',type=int,default=None)
    parser.add_argument('--lr',type=float,default=None)
    parser.add_argument('--optimizer',choices=('Adam','AdamW'),default=None)
    parser.add_argument('--weight-decay',type=float,default=None)
    parser.add_argument('--scheduler',choices=('none','plateau','step'),default=None)
    parser.add_argument('--patience',type=int)
    parser.add_argument('--augment',action='store_true',default=None)
    parser.add_argument('--device',default=None)
    parser.add_argument('--workers',type=int,default=None)
    parser.add_argument('--seed',type=int,default=None)
    parser.add_argument('--model-type',choices=('baseline','v1'),default=None)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--model-config',type=Path,help='Explicit CNNConfig JSON for controlled architecture experiments')
    parser.add_argument('--noise-std-max',type=float)
    parser.add_argument('--allow-historical-leaf-overlap',action='store_true',default=None,
                        help='Explicit historical-control reproduction only; does not establish independence')
    parser.add_argument('--no-clearml',action='store_true',help='Disable ClearML tracking',)
    args=parser.parse_args()
    values=json.loads(args.profile.read_text()) if args.profile else {}
    for key in ('epochs','batch_size','lr','optimizer','weight_decay','scheduler','patience','device','workers','seed','model_type','allow_custom_architecture','noise_std_max','allow_historical_leaf_overlap'):
        value=getattr(args,key)
        if value is not None:values[key]=value
    if args.augment is not None:values['augmentation']=args.augment
    if args.model_config:values['architecture']=json.loads(args.model_config.read_text())
    if values.get('architecture') is not None:
        values['architecture']=CNNConfig.from_dict(values['architecture'])
    config=TrainingConfig(**values)
    architecture=config.architecture;allow_custom=config.allow_custom_architecture
    if args.resume:
        saved=torch.load(args.resume,map_location='cpu',weights_only=True)
        if saved.get('checkpoint_kind')!='last':raise ValueError('Resume requires last.pt')
        recorded=CNNConfig.from_dict(saved['model_config'])
        if architecture is not None and architecture!=recorded:raise ValueError('Resume architecture mismatch')
        architecture=recorded;allow_custom=saved.get('allow_custom_architecture',False)
    model=make_model(config.model_type,architecture,allow_custom_architecture=allow_custom)
    print(json.dumps({'effective_training':asdict(config),'effective_architecture':model.config.to_dict()},indent=2),flush=True)
    if args.dry_run:return

    tracker = ClearMLTracker(
        project_name="PlantVillage-CNN",
        task_name="cnn-v1-training",
        enabled=not args.no_clearml,
    )

    tracker.connect(asdict(config))

    try:
        result=train(config,args.cache,args.output,args.resume)
        # Log metrics for each epoch
        for row in result["history"]:
            epoch = row["epoch"]

            tracker.report_scalar(
                "Loss", "Training (updates)",
                row["training_update"]["loss"], epoch
            )
            tracker.report_scalar(
                "Accuracy", "Training (updates)",
                row["training_update"]["accuracy"], epoch
            )

            tracker.report_scalar(
                "Loss", "Training (evaluation)",
                row["training_eval"]["loss"], epoch
            )
            tracker.report_scalar(
                "Accuracy", "Training (evaluation)",
                row["training_eval"]["accuracy"], epoch
            )
            tracker.report_scalar(
                "Macro F1", "Training (evaluation)",
                row["training_eval"]["macro_f1"], epoch
            )

            tracker.report_scalar(
                "Loss", "Validation",
                row["validation"]["loss"], epoch
            )
            tracker.report_scalar(
                "Accuracy", "Validation",
                row["validation"]["accuracy"], epoch
            )
            tracker.report_scalar(
                "Macro F1", "Validation",
                row["validation"]["macro_f1"], epoch
            )

        # Upload the best model checkpoint
        tracker.upload_artifact(
            name="best_checkpoint",
            artifact_object=args.output / "best.pt",
        )

    finally:
        tracker.close()
    print('COMPLETE',result['best_validation']['accuracy'],flush=True)


if __name__=='__main__':main()
