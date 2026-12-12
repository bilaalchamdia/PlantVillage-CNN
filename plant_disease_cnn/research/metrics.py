"""Classification, calibration and disease-status metrics without sklearn."""

import torch

from ..coursework import COURSEWORK_CLASS_NAMES


def classification_metrics(probabilities, targets, names=COURSEWORK_CLASS_NAMES, bins=15):
    probabilities=probabilities.detach().cpu();targets=targets.detach().cpu()
    classes=len(names);total=len(targets)
    if not total or probabilities.shape!=(total,classes) or bins<1:
        raise ValueError('Invalid metric inputs')
    if not torch.isfinite(probabilities).all() or (probabilities<0).any() or not torch.allclose(probabilities.sum(1),torch.ones(total),atol=1e-5):
        raise ValueError('Expected finite class probabilities summing to one')
    if targets.dtype!=torch.int64 or targets.min()<0 or targets.max()>=classes:
        raise ValueError('Invalid class indices')
    confidence,predictions=probabilities.max(1);correct=predictions==targets
    confusion=torch.bincount(targets*classes+predictions,minlength=classes**2).reshape(classes,classes)
    tp=confusion.diag().float();support=confusion.sum(1);predicted=confusion.sum(0)
    precision=tp/predicted.clamp_min(1);recall=tp/support.clamp_min(1)
    f1=2*tp/(support+predicted).clamp_min(1)
    per_class=[{'name':name,'precision':precision[i].item(),'recall':recall[i].item(),
                'f1':f1[i].item(),'support':support[i].item(),
                'precision_undefined':predicted[i].item()==0,'recall_undefined':support[i].item()==0,
                'f1_undefined':(support[i]+predicted[i]).item()==0} for i,name in enumerate(names)]
    assignments=(confidence*bins).long().clamp(max=bins-1)
    reliability=[];ece=0.
    for i in range(bins):
        mask=assignments==i;count=mask.sum().item()
        acc=correct[mask].float().mean().item() if count else None
        conf=confidence[mask].mean().item() if count else None
        if count:ece+=count/total*abs(acc-conf)
        reliability.append({'lower':i/bins,'upper':(i+1)/bins,'count':count,'accuracy':acc,'mean_probability':conf})
    histogram=lambda values:torch.histc(values,bins=20,min=0,max=1).long().tolist()
    statuses=torch.tensor([2 if n=='Background_without_leaves' else 0 if n.endswith('___healthy') else 1 for n in names])
    actual_status,pred_status=statuses[targets],statuses[predictions]
    status_matrix=torch.bincount(actual_status*3+pred_status,minlength=9).reshape(3,3)
    status_tp=status_matrix.diag().float();status_support=status_matrix.sum(1);status_predicted=status_matrix.sum(0)
    status_names=('healthy','diseased','background')
    status_per_class=[{'name':name,'precision':(status_tp[i]/status_predicted[i].clamp_min(1)).item(),
        'recall':(status_tp[i]/status_support[i].clamp_min(1)).item(),
        'f1':(2*status_tp[i]/(status_support[i]+status_predicted[i]).clamp_min(1)).item(),
        'support':status_support[i].item(),'precision_undefined':status_predicted[i].item()==0,
        'recall_undefined':status_support[i].item()==0,
        'f1_undefined':(status_support[i]+status_predicted[i]).item()==0}
        for i,name in enumerate(status_names)]
    diseased=actual_status==1;leaves=actual_status!=2
    healthy_errors=(diseased & (pred_status==0)).sum().item()
    return {'accuracy':correct.float().mean().item(),'macro_f1':f1.mean().item(),
            'macro_precision':precision.mean().item(),'macro_recall':recall.mean().item(),
            'balanced_accuracy':recall.mean().item(),'per_class':per_class,
            'undefined_policy':'zero contribution, included in macro averages; flags per class; empty reliability bins are null',
            'correct':correct.sum().item(),'total':total,'confusion':confusion.tolist(),
            'top3_accuracy':(probabilities.topk(min(3,classes),1).indices==targets[:,None]).any(1).float().mean().item(),
            'top5_accuracy':(probabilities.topk(min(5,classes),1).indices==targets[:,None]).any(1).float().mean().item(),
            'ece':ece,'ece_bins':bins,'reliability':reliability,
            'confidence_histogram':{'edges':[i/20 for i in range(21)],'correct':histogram(confidence[correct]),'incorrect':histogram(confidence[~correct])},
            'disease_status':{'order':['healthy','diseased','background'],'confusion':status_matrix.tolist(),
                'per_class':status_per_class,
                'false_healthy_count':healthy_errors,'diseased_support':diseased.sum().item(),
                'false_healthy_rate':healthy_errors/diseased.sum().item() if diseased.any() else None,
                'leaf_status_accuracy':(actual_status[leaves]==pred_status[leaves]).float().mean().item() if leaves.any() else None,
                'leaf_predicted_background':(leaves & (pred_status==2)).sum().item(),
                'note':'Background predictions on true leaves count as errors; disease identity/species are ignored only in this auxiliary status metric.'}}
