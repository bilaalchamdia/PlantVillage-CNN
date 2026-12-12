"""Apply the predeclared clean/robust policies, before scoring reserved noise."""

import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone


def main():
    root=Path('artifacts/phase5');output=root/'final_selection_freeze.json'
    if output.exists():raise FileExistsError('Do not revise selection after the reserved stress test')
    policy=json.loads((root/'candidate_selection_policy.json').read_text())
    directory=root/'development_evaluation'
    amendment_path=root/'candidate_selection_amendment.json'
    amendment=None
    if amendment_path.exists():
        amendment=json.loads(amendment_path.read_text())
        if amendment['base_policy_sha256']!=hashlib.sha256((root/'candidate_selection_policy.json').read_bytes()).hexdigest():
            raise ValueError('Selection amendment refers to a different base policy')
        if not json.loads((root/'augmentation_addon_status.json').read_text()).get('completed'):
            raise ValueError('Complete requested training augmentation before selection')
        pointer=json.loads((root/'evaluation_pointer.json').read_text());directory=Path(pointer['directory'])
        if hashlib.sha256((directory/'metrics.json').read_bytes()).hexdigest()!=pointer['metrics_sha256']:
            raise ValueError('Augmented comparison changed')
        policy['candidate_order']=amendment['candidate_order']
    data=json.loads((directory/'metrics.json').read_text())
    if not data.get('completed'):raise ValueError('Complete development evaluation first')
    order=policy['candidate_order'];models=data['models']
    def clean_score(name):
        r=models[name];m=r['conditions']['clean']
        return m['macro_f1'],-m['loss'],m['accuracy'],-r['parameters'],-order.index(name)
    primary=max(order,key=clean_score);p=models[primary]['conditions']['clean']
    eligible=[n for n in order if models[n]['conditions']['clean']['macro_f1']>=p['macro_f1']-.01
              and models[n]['conditions']['clean']['disease_status']['false_healthy_rate']
                  <=p['disease_status']['false_healthy_rate']+.005]
    robust=max(eligible,key=lambda n:(models[n]['conditions']['noise_std0.05']['macro_f1'],
                                      models[n]['conditions']['clean']['macro_f1'],
                                      -models[n]['conditions']['clean']['loss'],-order.index(n)))
    result={'recorded_utc':datetime.now(timezone.utc).isoformat(),'primary':primary,'robustness_alternative':robust,
        'policy_sha256':hashlib.sha256((root/'candidate_selection_policy.json').read_bytes()).hexdigest(),
        'development_metrics_sha256':hashlib.sha256((directory/'metrics.json').read_bytes()).hexdigest(),
        'development_evaluation_directory':str(directory.resolve()),
        'candidate_amendment_sha256':hashlib.sha256(amendment_path.read_bytes()).hexdigest() if amendment else None,
        'manifest_sha256':data['manifest_sha256'],'no_best_seed_switching':True,
        'stress_candidates':{n:models[n]['checkpoint_sha256'] for n in order},
        'candidate_paths':{n:models[n]['checkpoint_path'] for n in order},
        'robust_eligible':eligible,'reserved_noise_std':.065,'no_further_tuning':True,
        'test_evaluated':False,'complete_physical_leaf_independence_certified':False}
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
