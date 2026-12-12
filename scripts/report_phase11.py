"""CPU comparison, exposure verification and feature-collapse diagnostics."""
import json,csv
from pathlib import Path
import torch
from torch.nn import functional as F
from plant_disease_cnn import CNNConfig
from plant_disease_cnn.research.training import make_model
from plant_disease_cnn.research.data import CachedImages
R=Path('artifacts/phase11')
def main():
 torch.set_num_threads(2)
 old=next(iter(json.load(open('artifacts/phase7/evaluation/metrics.json'))['models'].values()));new=json.load(open(R/'evaluation/metrics.json'))['models']['crossleaf_seed42']
 h=json.load(open(R/'crossleaf_seed42/report.json'));a=json.load(open('artifacts/phase7/cap3_seed42/report.json'));feas=json.load(open(R/'feasibility.json'))
 for x,y,z in zip(h['history'],a['history'],feas['epochs']):
  assert x['training_sampling']==y['training_sampling']
  for k,j in [('valid_anchors','valid_anchor_appearances'),('unordered_pairs','unordered_pair_appearances'),('active_batches','active_batches')]:assert x['training_update']['crossleaf'][k]==z[j]
 cfg=json.load(open(R/'crossleaf_seed42/configuration.json'));assert cfg['initial_state_sha256']=='2fb43f6680c1f3b2d310e13216428326e77089e334e74a2b8fcb83d343d09831'
 m=json.load(open('artifacts/phase6/E/cache/manifest.json'));data=CachedImages(Path('artifacts/phase6/E/cache'),m,'train');positions=[i for i,r in enumerate(data.ids) if m['labels'][r] in (6,7)];groups=torch.tensor([m['group_ids'][data.ids[i]] for i in positions]);y=torch.tensor([m['labels'][data.ids[i]] for i in positions]);features={}
 for name,path in [('Phase7',Path('artifacts/phase7/cap3_seed42/best.pt')),('Phase11',R/'crossleaf_seed42/best.pt')]:
  ck=torch.load(path,map_location='cpu',weights_only=True);model=make_model(ck['model_type'],CNNConfig.from_dict(ck['model_config']));model.load_state_dict(ck['model_state_dict']);model.eval();zs=[]
  with torch.inference_mode():
   for start in range(0,len(positions),32):
    x=torch.stack([data[i][0] for i in positions[start:start+32]]).float()/255;zs.append(model.global_pool(model.features(x)).flatten(1))
  raw=torch.cat(zs);z=F.normalize(raw,dim=1);sim=z@z.T;cross=(y[:,None]==6)&(y[None,:]==6)&(groups[:,None]!=groups[None,:]);neg=(y[:,None]==6)&(y[None,:]==7);eig=torch.linalg.svdvals(z-z.mean(0));prob=eig.square()/eig.square().sum();entropy=-(prob*prob.clamp_min(1e-12).log()).sum()
  group_means={str(int(g)):F.normalize(z[(groups==g)&(y==6)].mean(0),dim=0) for g in groups[y==6].unique()};centres=torch.stack(list(group_means.values()));cm=centres@centres.T;off=~torch.eye(len(cm),dtype=torch.bool)
  features[name]={'train_cross_leaf_cosine_photo_weighted':sim[cross].mean().item(),'train_cross_leaf_centroid_cosine_equal_group':cm[off].mean().item(),'train_diseased_vs_healthy_cosine':sim[neg].mean().item(),'normalised_feature_mean_variance':z.var(0).mean().item(),'effective_rank_combined_Cherry':entropy.exp().item(),'sample_count':len(y),'interpretation':'Training-only descriptive geometry; high positive similarity alone is not generalisation; collapse also requires loss of negative separation/variance/rank and task accuracy.'}
 result={'control':old['conditions']['clean'],'candidate':new['conditions']['clean'],'control_cherry':old['cherry_conditions']['clean'],'candidate_cherry':new['cherry_conditions']['clean'],'features':features,'cost':{k:new[k] for k in ['parameters','benchmark','checkpoint_bytes','training_duration_seconds']},'sampling_summaries_identical':True,'pair_counts_match_replay':True,'initial_hash_matches':True,'completed_epochs':len(h['history']),'selected_epoch':h['best_epoch'],'test_evaluated':False}
 (R/'comparison.json').write_text(json.dumps(result,indent=2));rows=[]
 for x,y in zip(result['control']['per_class'],result['candidate']['per_class']):rows.append({'class':x['name'],'control_f1':x['f1'],'candidate_f1':y['f1'],'delta_f1':y['f1']-x['f1'],'control_recall':x['recall'],'candidate_recall':y['recall']})
 with (R/'per_class_comparison.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps({'accuracy':result['candidate']['accuracy'],'macro_f1':result['candidate']['macro_f1'],'Cherry':result['candidate_cherry'],'features':features},indent=2),flush=True)
if __name__=='__main__':main()
