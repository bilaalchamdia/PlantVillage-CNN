"""Local-only class inference export; no fitting or test data access."""
import hashlib,json
from pathlib import Path
import torch
from plant_disease_cnn import CNNConfig,PlantDiseaseCNNV1
R=Path('artifacts/phase12');source=Path('artifacts/phase10/species_seed42/best.pt')
def main():
 R.mkdir(exist_ok=True);out=R/'selected_model.pt'
 if out.exists():raise FileExistsError('Preserve existing export')
 c=torch.load(source,map_location='cpu',weights_only=True);state={k:v for k,v in c['model_state_dict'].items() if not k.startswith('species_head.')};model=PlantDiseaseCNNV1(CNNConfig.from_dict(c['model_config']));model.load_state_dict(state,strict=True)
 payload={**{k:c[k] for k in ('model_config','class_names','preprocessing','manifest_sha256','dataset_revision','epoch')},'model_type':'v1','model_state_dict':state,'checkpoint_kind':'inference','source_phase':'phase10','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'limitations':['Research demo; Cherry generalisation unresolved','Probabilities are uncalibrated','Sealed test not evaluated']}
 torch.save(payload,out)
 metadata={k:v for k,v in payload.items() if k!='model_state_dict'};metadata['checkpoint_sha256']=hashlib.sha256(out.read_bytes()).hexdigest();metadata['local_checkpoint']='artifacts/phase12/selected_model.pt';metadata['selection_policy']='Highest validation macro-F1 among primary seed42 Protocol E completed controlled candidates; seed repetitions not promoted retrospectively';metadata['validation']={'accuracy':.9882746934890747,'macro_f1':.9768966436386108,'Cherry_recall':'5/11','leaf63_recall':'0/6'}
 Path('configs/selected_model.json').write_text(json.dumps(metadata,indent=2)+'\n');print('Exported',out)
if __name__=='__main__':main()
