"""CPU-only measured comparison after the one Phase10 fit and evaluation."""
import csv,json
from pathlib import Path
import torch
from plant_disease_cnn.species import CLASS_TO_SPECIES
R=Path('artifacts/phase10')
def main():
 new=json.loads((R/'evaluation/metrics.json').read_text());assert new['completed']
 a=json.loads(Path('artifacts/phase7/evaluation/metrics.json').read_text());a=next(iter(a['models'].values()));b=new['models']['species_seed42']
 history=json.loads((R/'species_seed42/report.json').read_text());selected=next(x for x in history['history'] if x['epoch']==history['best_epoch'])
 pred=torch.load(R/'evaluation/species_seed42_clean_predictions.pt',map_location='cpu',weights_only=True)
 mask=pred['targets']==6;targets=pred['targets'][mask];guesses=pred['probabilities'][mask].argmax(1);mapping=torch.tensor(CLASS_TO_SPECIES)
 errors=guesses!=targets
 result={'control':a['conditions']['clean'],'candidate':b['conditions']['clean'],'control_cherry':a['cherry_conditions']['clean'],'candidate_cherry':b['cherry_conditions']['clean'],'species':selected['validation']['species'],'cherry_error_species':{'correct':int((~errors).sum()),'within_cherry':int((errors&(mapping[guesses]==mapping[6])).sum()),'cross_species_or_background':int((errors&(mapping[guesses]!=mapping[6])).sum()),'predicted_class_ids':guesses.tolist()},'parameters':b['parameters'],'benchmark':b['benchmark'],'training_duration_seconds':b['training_duration_seconds'],'checkpoint_bytes':b['checkpoint_bytes'],'limitations':['Exploratory repeatedly inspected validation','Single run cannot separate added capacity from auxiliary supervision','No sealed test evaluation; no follow-up run authorised']}
 (R/'comparison.json').write_text(json.dumps(result,indent=2))
 rows=[]
 for x,y in zip(a['conditions']['clean']['per_class'],b['conditions']['clean']['per_class']):rows.append({'class':x['name'],'control_f1':x['f1'],'candidate_f1':y['f1'],'delta_f1':y['f1']-x['f1'],'control_recall':x['recall'],'candidate_recall':y['recall']})
 with (R/'per_class_comparison.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 lines=['# Phase 10 measured comparison','',f"Selected epoch: {history['best_epoch']}",'','| Metric | Phase7 | Phase10 |','|---|---:|---:|']
 for k in ['accuracy','macro_f1','loss']:lines.append(f"| {k} | {result['control'][k]:.6f} | {result['candidate'][k]:.6f} |")
 lines+=['','Cherry group results and species counts: see comparison.json.','No capacity-only control was run; no causal claim separating capacity from auxiliary supervision is warranted.','If Cherry remains unimproved, multiscale pooled features are a possible next hypothesis (local texture plus global leaf context), not an authorised next run.','No automatic follow-up experiment.']
 (R/'comparison.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
