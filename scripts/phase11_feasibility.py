"""Index-only exact Phase7 sampler/batch replay; no model or image access."""
import json,itertools
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import torch
from torch.utils.data import DataLoader
from plant_disease_cnn.research.sampling import cherry_cap3_weights,AuditedWeightedSampler,sampling_summary
R=Path('artifacts/phase11');m=json.load(open('artifacts/phase6/E/cache/manifest.json'));ids=m['splits']['train'];verified=set(m['author_resolved_row_ids']);ch=[r for r in ids if m['labels'][r]==6];assert len(ch)==49 and all(r in verified for r in ch)
w,expected=cherry_cap3_weights(m);g=torch.Generator().manual_seed(42);sampler=AuditedWeightedSampler(w,len(ids),True,g);loader=DataLoader(range(len(ids)),batch_size=64,sampler=sampler,generator=g,num_workers=0);old=json.load(open('artifacts/phase7/cap3_seed42/report.json'));epochs=[];edges=Counter();groups=Counter()
for e in old['history']:
 pairs=anchors=active=draws=0;hist=Counter();pergroup=Counter()
 for batch in loader:
  rows=[ids[i] for i in batch.tolist()];c=[r for r in rows if m['labels'][r]==6];hist[len(c)]+=1;draws+=len(c)
  valid=[(a,b) for a,b in itertools.combinations(c,2) if m['group_ids'][a]!=m['group_ids'][b]]
  n=sum(any(m['group_ids'][a]!=m['group_ids'][b] for b in c) for a in c);anchors+=n;pairs+=len(valid);active+=bool(n)
  for a,b in valid:edges[str(sorted([m['group_ids'][a],m['group_ids'][b]]))]+=1
  for a in c:
   if any(m['group_ids'][a]!=m['group_ids'][b] for b in c):pergroup[str(m['group_ids'][a])]+=1
 assert sampling_summary(SimpleNamespace(ids=ids),m,sampler.last_draws,'sqrt_class_cherry_cap3')==e['training_sampling']
 groups.update(pergroup);epochs.append(dict(epoch=e['epoch'],Cherry_draws=draws,valid_anchor_appearances=anchors,unordered_pair_appearances=pairs,active_batches=active,Cherry_batch_histogram=dict(hist),anchors_by_group=dict(pergroup)))
saved=torch.load('artifacts/phase7/cap3_seed42/last.pt',map_location='cpu',weights_only=True);assert torch.equal(g.get_state(),saved['loader_rng'])
result={'epochs':epochs,'total_valid_anchors':sum(e['valid_anchor_appearances'] for e in epochs),'total_unordered_pairs':sum(e['unordered_pair_appearances'] for e in epochs),'active_batches':sum(e['active_batches'] for e in epochs),'total_batches':len(loader)*len(epochs),'distinct_leaf_pair_types':len(edges),'pair_types':dict(edges),'anchors_by_group':dict(groups),'exact_sampler_replay':True,'scope':'Repeated sampled appearances, not independent observations; train rows only; no pixels accessed','expected_Cherry_per_epoch':expected['expected_epoch_class_draws'][6]}
(R/'feasibility.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ['epochs','pair_types']},indent=2))
