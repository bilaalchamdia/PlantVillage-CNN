"""Phase 10: auxiliary crop-identity supervision; class inference is unchanged."""
import torch
from torch import nn
from .v1 import PlantDiseaseCNNV1
from .coursework import COURSEWORK_CLASS_NAMES
# Background gets a separate auxiliary target because it has no plant host.
SPECIES_NAMES=tuple(sorted({n.split('___')[0] for n in COURSEWORK_CLASS_NAMES if '___' in n}))+('__background__',)
CLASS_TO_SPECIES=tuple(SPECIES_NAMES.index(n.split('___')[0] if '___' in n else '__background__') for n in COURSEWORK_CLASS_NAMES)
class SpeciesCNN(PlantDiseaseCNNV1):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # Do not advance the training RNG stream beyond the original V1 init.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1042)
            self.species_head=nn.Linear(self.config.channels[-1],len(SPECIES_NAMES))
            nn.init.xavier_uniform_(self.species_head.weight);nn.init.zeros_(self.species_head.bias)
    def forward_both(self,images):
        """Return disease and species logits from the same pooled representation."""
        pooled=self.global_pool(self.features(images)).flatten(1)
        return self.classifier(pooled),self.species_head(pooled)
    def forward(self,images):
        """Keep the original 39-class prediction interface for inference."""
        return self.forward_both(images)[0]
