"""Moderate class-aware sampling, computed exclusively from training labels."""

from collections import Counter
import hashlib
import math
import torch
from torch.utils.data import WeightedRandomSampler


def sqrt_class_weights(labels, classes=39):
    labels=torch.as_tensor(labels,dtype=torch.long)
    counts=torch.bincount(labels,minlength=classes)
    if len(counts)!=classes or (counts<=0).any():raise ValueError('Every training class needs support')
    class_weights=counts.double().rsqrt()
    weights=class_weights[labels]
    probability=class_weights*counts/weights.sum()
    return weights,{'class_counts':counts.tolist(),'per_image_class_weights':class_weights.tolist(),
                    'expected_class_probabilities':probability.tolist(),
                    'policy':'Replacement sampling, weight 1/sqrt(training class count), epoch draws equal training size'}


def cherry_cap3_weights(metadata, classes=39):
    """Keep sqrt-class mass; cap expected within-Cherry repetition at 3x.

    Only the supplied training rows determine weights. The cap is on an
    expectation, not a maximum number of realised replacement draws.
    """
    ids=metadata['splits']['train'];labels=[metadata['labels'][i] for i in ids]
    baseline,reference=sqrt_class_weights(labels,classes)
    cherry=metadata['class_names'].index('Cherry___Powdery_mildew')
    positions=[i for i,y in enumerate(labels) if y==cherry]
    resolved=set(metadata['author_resolved_row_ids'])
    if any(ids[i] not in resolved for i in positions):
        raise ValueError('Cherry cap requires author-resolved training identities')
    counts=Counter(metadata['group_ids'][ids[i]] for i in positions)
    groups=sorted(counts);total=len(positions)
    caps={g:3*counts[g]/total for g in groups}
    low,high=0.,1.
    for _ in range(100):
        middle=(low+high)/2
        if sum(min(middle,caps[g]) for g in groups)<1:low=middle
        else:high=middle
    conditional={g:min(high,caps[g]) for g in groups}
    if not math.isclose(sum(conditional.values()),1,abs_tol=1e-12):
        raise ValueError('Cherry conditional probabilities do not sum to one')
    weights=baseline.clone();mass=baseline[positions].sum()
    for i in positions:
        group=metadata['group_ids'][ids[i]]
        weights[i]=mass*conditional[group]/counts[group]
    probability=torch.bincount(torch.tensor(labels),weights=weights,minlength=classes)/weights.sum()
    expected=torch.tensor(reference['expected_class_probabilities'],dtype=torch.float64)
    if not torch.allclose(probability,expected,rtol=0,atol=1e-12):
        raise ValueError('Cherry balancing changed expected class mass')
    record={**reference,'policy':'sqrt_class_cherry_cap3','expected_class_probabilities':probability.tolist(),
        'reference_expected_class_probabilities':reference['expected_class_probabilities'],
        'expected_epoch_class_draws':(probability*len(ids)).tolist(),
        'cherry_class_index':cherry,'expected_repetition_cap_multiplier':3,
        'cap_scope':'Expected per-photo draws relative to sqrt_class; no hard realised cap',
        'weight_formula':'sqrt(n_cherry)*q(group)/n_group; q=min(tau,3*n_group/n_cherry), sum(q)=1; other weights unchanged',
        'cherry_groups':[{'group_id':g,'training_photos':counts[g],'conditional_probability':conditional[g],
            'expected_epoch_draws':len(ids)*float(probability[cherry])*conditional[g],
            'expected_epoch_draws_per_photo':len(ids)*float(probability[cherry])*conditional[g]/counts[g],
            'expected_per_photo_multiplier_vs_reference':conditional[g]*total/counts[g]} for g in groups],
        'weights_sha256':hashlib.sha256(weights.numpy().tobytes()).hexdigest(),
        'uses_only_training_rows':True,'full_leaf_independence_certified':False}
    record['reference_per_image_class_weights']=record.pop('per_image_class_weights')
    return weights,record


class AuditedWeightedSampler(WeightedRandomSampler):
    def __iter__(self):
        self.last_draws=list(super().__iter__())
        return iter(self.last_draws)


def sampling_summary(dataset,metadata,indices,policy):
    rows=[dataset.ids[i] for i in indices]
    counts=Counter(metadata['labels'][i] for i in rows)
    groups=metadata.get('group_ids')
    cherry=metadata.get('class_names',[])
    label=cherry.index('Cherry___Powdery_mildew') if 'Cherry___Powdery_mildew' in cherry else None
    result={'policy':policy,'draws':len(rows),'unique_images':len(set(rows)),
            'class_draw_counts':[counts[y] for y in range(39)],
            'unique_audited_components':len({groups[i] for i in rows}) if groups else None,
            'cherry_component_draws':dict(Counter(str(groups[i]) for i in rows if metadata['labels'][i]==label)) if groups and label is not None else None,
            'unit_note':'Audited components are not certified independent biological samples'}
    if policy=='sqrt_class_cherry_cap3':
        result['cherry_image_draws']=dict(Counter(str(i) for i in rows if metadata['labels'][i]==label))
    return result
