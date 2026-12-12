import hashlib
import unittest
import torch
from plant_disease_cnn.v1 import PlantDiseaseCNNV1
from plant_disease_cnn.species import SpeciesCNN,CLASS_TO_SPECIES,SPECIES_NAMES
class SpeciesTests(unittest.TestCase):
 def test_initialisation_and_gradients(self):
  torch.manual_seed(42);base=PlantDiseaseCNNV1();rng=torch.get_rng_state()
  torch.manual_seed(42);model=SpeciesCNN()
  self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  h=hashlib.sha256()
  for k,t in sorted(base.state_dict().items()):
   self.assertTrue(torch.equal(t,model.state_dict()[k]));h.update(k.encode());h.update(t.numpy().tobytes())
  self.assertEqual(h.hexdigest(),'2fb43f6680c1f3b2d310e13216428326e77089e334e74a2b8fcb83d343d09831')
  model.eval();base.eval();x=torch.rand(2,3,128,128)
  a,b=model.forward_both(x);self.assertTrue(torch.equal(a,base(x)))
  torch.nn.functional.cross_entropy(b,torch.tensor([0,1])).backward()
  self.assertGreater(model.features[0][0].weight.grad.abs().sum().item(),0)
  self.assertEqual(a.shape,(2,39));self.assertEqual(b.shape,(2,15))
 def test_mapping(self):
  self.assertEqual(len(CLASS_TO_SPECIES),39)
  self.assertEqual(CLASS_TO_SPECIES[6],CLASS_TO_SPECIES[7])
  self.assertEqual(SPECIES_NAMES[CLASS_TO_SPECIES[4]],'__background__')
