"""Disease-specific metrics with photographs and audited leaf groups kept separate."""

from collections import Counter,defaultdict
import torch

from .metrics import classification_metrics


def cherry_metrics(probabilities,targets,nll,row_ids,metadata,overall=None):
    names=metadata['class_names'];label=names.index('Cherry___Powdery_mildew')
    if len(row_ids)!=len(targets):raise ValueError('Prediction row count differs')
    overall=overall or classification_metrics(probabilities,targets)
    positions=(targets==label).nonzero().flatten().tolist()
    if not positions:raise ValueError('No Cherry support in this evaluation')
    p=probabilities[positions];y=targets[positions];pred=p.argmax(1);correct=pred==label
    conditional=classification_metrics(p,y)
    groups=defaultdict(list)
    for local,position in enumerate(positions):groups[metadata['group_ids'][row_ids[position]]].append(local)
    group_results=[{'group_id':g,'images':len(ids),'correct':int(correct[ids].sum()),
                    'recall':float(correct[ids].float().mean())} for g,ids in sorted(groups.items())]
    row=overall['per_class'][label]
    return {**row,'cross_entropy':float(nll[positions].mean()),'groups':len(groups),
            'mean_group_recall':sum(g['recall'] for g in group_results)/len(group_results),
            'minimum_group_recall':min(g['recall'] for g in group_results),
            'group_results':group_results,'confusion_row':overall['confusion'][label],
            'top3_accuracy':conditional['top3_accuracy'],'top5_accuracy':conditional['top5_accuracy'],
            'conditional_toplabel_ece':conditional['ece'],
            'incorrect_mean_max_probability':float(p[~correct].max(1).values.mean()) if (~correct).any() else None,
            'high_probability_errors':int(((p.max(1).values>=.9)&~correct).sum()),
            'wrong_predictions':dict(Counter(names[i] for i in pred[~correct].tolist())),
            'scope':'Precision/F1 use the full scored class space; ECE is conditional on supplied true Cherry labels. Audited author/source groups are the uncertainty units, not photographs; complete physical independence remains uncertified.'}
