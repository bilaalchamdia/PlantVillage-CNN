"""Parameter-free, training-only cross-leaf objective for Phase11."""
import torch
from torch.nn import functional as F
from .v1 import PlantDiseaseCNNV1
from .research.data import CachedImages
WEIGHT=.1
TEMPERATURE=.1
class CrossLeafCNN(PlantDiseaseCNNV1):
    def forward_features(self,x):
        pooled=self.global_pool(self.features(x)).flatten(1)
        return self.classifier(pooled),pooled
    def forward(self,x):return self.forward_features(x)[0]
class GroupedImages(CachedImages):
    """Attach verified physical-leaf IDs to Cherry mildew training rows only."""
    def __init__(self,root,metadata,split):
        super().__init__(root,metadata,split)
        self.groups=[-1]*len(self.ids)
        if split=='train':
            allowed=set(metadata['splits']['train']);resolved=set(metadata['author_resolved_row_ids'])
            forbidden=set(metadata['splits']['validation'])|set(metadata['splits']['test'])|set(metadata.get('quarantined_row_ids',[]))
            for i,row in enumerate(self.ids):
                if self.labels[row]==6:
                    if row not in allowed or row not in resolved or row in forbidden:raise ValueError('Invalid training identity')
                    self.groups[i]=metadata['group_ids'][row]
    def __getitem__(self,index):
        x,y=super().__getitem__(index);return x,y,self.groups[index]
def positive_mask(targets,groups):
    """Pair Cherry mildew examples only when they show different physical leaves."""
    if ((targets==6)&(groups<0)).any():raise ValueError('Cherry anchor lacks verified training identity')
    return (targets[:,None]==6)&(targets[None,:]==6)&(groups[:,None]!=groups[None,:])
def crossleaf_loss(features,targets,groups):
    """Average contrastive loss over anchors that have a valid cross-leaf positive."""
    positive=positive_mask(targets,groups);valid=positive.any(1)
    if not valid.any():return features.sum()*0,{'anchors':0,'pairs':0}
    # Other-class examples are negatives. Same-leaf Cherry views are excluded.
    eligible=positive|(targets[None,:]!=targets[:,None])
    z=F.normalize(features,dim=1,eps=1e-8);scores=z[valid]@z.T/TEMPERATURE
    pos=positive[valid];denominator=scores.masked_fill(~eligible[valid],float('-inf')).logsumexp(1)
    loss=(denominator-(scores*pos).sum(1)/pos.sum(1)).mean()
    return loss,{'anchors':int(valid.sum()),'pairs':int(positive.sum())//2}
