"""Training-only sampler exposure calculations. No training or evaluation."""

from collections import Counter
from datetime import datetime,timezone
import csv
import hashlib
import json
import math
from pathlib import Path

from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.sampling import sqrt_class_weights


def capped_uniform(counts,multiplier):
    """Uniform group allocation subject to an expected per-photo relative cap."""
    if multiplier<1:raise ValueError('Cannot preserve class exposure with a cap below the current mean')
    total=sum(counts);caps=[multiplier*n/total for n in counts]
    low,high=0.,1.
    for _ in range(100):
        middle=(low+high)/2
        if sum(min(middle,cap) for cap in caps)<1:low=middle
        else:high=middle
    q=[min(high,cap) for cap in caps]
    if not math.isclose(sum(q),1,abs_tol=1e-12):raise ValueError('Infeasible expected cap')
    return q


def binomial_tail(n,p,threshold):
    term=math.exp(n*math.log1p(-p));cdf=term
    for k in range(1,threshold+1):
        term*=((n-k+1)/k)*(p/(1-p));cdf+=term
    return min(1.,max(0.,1-cdf))


def main():
    root=Path('artifacts/phase6');cache=root/'E/cache';m,digest=inspect_manifest(cache)
    label=m['class_names'].index('Cherry___Powdery_mildew');ids=m['splits']['train']
    labels=[m['labels'][row] for row in ids]
    _,reference=sqrt_class_weights(labels)
    p_class=reference['expected_class_probabilities'][label];draws=len(ids);expected=draws*p_class
    members=Counter(m['group_ids'][row] for row in ids if m['labels'][row]==label)
    groups=sorted(members);counts=[members[g] for g in groups];total=sum(counts)
    lineage=json.loads(Path(m['provenance']['lineage']['path']).read_text())['records']
    identities={}
    for group in groups:
        rows=[row for row in ids if m['labels'][row]==label and m['group_ids'][row]==group]
        leaves={leaf for row in rows for leaf in lineage[row]['author_leaf_ids']}
        if len(leaves)!=1 or any(row not in set(m['author_resolved_row_ids']) for row in rows):
            raise ValueError('Cherry group lacks complete single-author identity evidence')
        identities[group]=next(iter(leaves))
    if len(set(identities.values()))!=len(groups):raise ValueError('An author leaf is split across groups')
    policies={
        'current_sqrt_class_image_within_class':[n/total for n in counts],
        'tempered_group_sqrt':[math.sqrt(n)/sum(math.sqrt(k) for k in counts) for n in counts],
        'uniform_leaf_uncapped':[1/len(groups)]*len(groups),
        'uniform_leaf_expected_cap2x':capped_uniform(counts,2),
        'uniform_leaf_expected_cap3x':capped_uniform(counts,3),
    }
    detail=[];summary=[]
    for name,q in policies.items():
        if not math.isclose(sum(q),1,abs_tol=1e-12):raise ValueError('Conditional mass differs')
        unique_photos=unique_groups=0.
        for group,n,fraction in zip(groups,counts,q):
            per_image=p_class*fraction/n;group_probability=p_class*fraction
            unique_photos+=n*(-math.expm1(draws*math.log1p(-per_image)))
            unique_groups+=-math.expm1(draws*math.log1p(-group_probability))
            detail.append({'policy':name,'group_id':group,'author_leaf_id':identities[group],
                'training_photos':n,'conditional_group_probability':fraction,
                'expected_group_draws':expected*fraction,'expected_draws_per_photo':draws*per_image,
                'per_photo_expected_multiplier_vs_current':fraction*total/n,
                'per_photo_draw_standard_deviation':math.sqrt(draws*per_image*(1-per_image)),
                'per_photo_probability_more_than16_draws':binomial_tail(draws,per_image,16),
                'single_image_group':n==1})
        summary.append({'policy':name,'expected_Cherry_class_draws':expected,
            'expected_draws_each_single_image_group':next(expected*f for f,n in zip(q,counts) if n==1),
            'expected_draws_each_22_image_group':next(expected*f for f,n in zip(q,counts) if n==22),
            'fraction_from_two_22_image_groups':sum(f for f,n in zip(q,counts) if n==22),
            'maximum_expected_per_photo_multiplier':max(f*total/n for f,n in zip(q,counts)),
            'inverse_group_frequency_concentration':1/sum(f*f for f in q),
            'expected_unique_Cherry_photos_per_epoch':unique_photos,
            'expected_unique_Cherry_groups_per_epoch':unique_groups})
    out=root/'sampler_feasibility';out.mkdir(exist_ok=False)
    class_rows=[{'class_index':c,'class_name':name,'training_images':reference['class_counts'][c],
        'expected_probability_all_policies':reference['expected_class_probabilities'][c],
        'expected_epoch_draws_all_policies':draws*reference['expected_class_probabilities'][c]} for c,name in enumerate(m['class_names'])]
    for filename,rows in [('policies.csv',summary),('Cherry_groups.csv',detail),('all_class_exposure.csv',class_rows)]:
        with (out/filename).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result={'recorded_utc':datetime.now(timezone.utc).isoformat(),'training_manifest_sha256':digest,
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'training_images':draws,'Cherry_training_images':total,'Cherry_training_author_groups':len(groups),
        'inputs_used':'E training labels/counts and training author/source-group identities only; no model predictions, CV metrics, validation images or test/quarantine rows',
        'scope':'Keep sqrt-class probabilities and epoch size unchanged across all39 classes; redistribute only within Cherry, where author identities are complete. Other within-class image probabilities stay unchanged.',
        'weight_formula':'For Cherry image i in group g, unnormalised weight sqrt(n_class)*q_g/n_group. Other images retain1/sqrt(n_class). Each class total remains sqrt(n_class).',
        'cap_formula':'q_g=min(tau,K*n_group/n_class), tau chosen so sum(q)=1. K bounds expected per-photo repetition relative to current class sampler; not a hard realised-draw ceiling.',
        'policies':summary,'Cherry_groups':detail,'class_exposure':class_rows,
        'limitations':['Expected counts are not actual training draws or evidence of better accuracy.',
            'Replacement draws may exceed their expectation; tail probabilities refer to one specified photograph in one epoch, not a family-wise guarantee.',
            'Single-image groups still repeat one photograph; resampling cannot add disease/scene/leaf diversity.',
            'Inverse concentration describes draw allocation, not independent biological sample size.',
            'Author identities do not certify all physical independence; broader all-class group balancing would need an explicit unresolved-identity policy.',
            'No sampler is wired into the trainer and no new experiment is launched. Final recommendation awaits the fixed CV queue.'],
        'test_evaluated':False,'training_experiment_executed':False}
    (out/'exposure.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Training-only class and leaf-group sampler feasibility','',
        f'Frozen E training only: {total} Cherry photos / {len(groups)} author groups. Expected Cherry draws stay {expected:.2f} per {draws:,}-draw epoch for every policy. All 39 expected class masses remain identical.',
        '', '| Within-Cherry policy | Each singleton draws | Each 22-photo leaf draws | Two dominant leaves share | Inverse group concentration | Expected unique photos |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in summary:
        lines.append(f"| {row['policy']} | {row['expected_draws_each_single_image_group']:.2f} | {row['expected_draws_each_22_image_group']:.2f} | {100*row['fraction_from_two_22_image_groups']:.1f}% | {row['inverse_group_frequency_concentration']:.2f} | {row['expected_unique_Cherry_photos_per_epoch']:.2f} |")
    lines+=['','Class mass: P(c)=sqrt(n_c)/Σsqrt(n). Within Cherry, image-level gives q(g)=n_g/49; tempered uses q(g)∝sqrt(n_g); uniform gives1/7. Capped uniform uses q(g)=min(τ,K*n_g/49), with τ normalising the total. The per-image Cherry weight is sqrt(49)*q(g)/n_g, preserving the current class mass exactly.',
        '', 'Expected caps bound a mean, not a maximum number of realised draws. Cherry_groups.csv records per-photo standard deviations and exact binomial probabilities of more than16 draws for a specified photo. Hard quotas or rejection caps would change the sampling law and require separately specified class-preserving allocation; they are not silently included.',
        '', 'Uniform group sampling would repeat each singleton about26 times per epoch while sampling fewer distinct views of the large leaves. A capped alternative moderates both effects, but still adds no biological diversity. These are analytic expectations, not model-performance results.',
        '', 'The smallest possible future controlled test changes only within-Cherry group allocation, retaining the current class-aware masses, seed, architecture, loss, optimiser, augmentation and stopping budget. The cap and success criteria must be declared before fitting. Await the predeclared CV findings and Vivaan’s review before choosing or running that one trial. No extra grid has been initiated.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
