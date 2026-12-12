import unittest,torch
from unittest.mock import patch
from plant_disease_cnn.crossleaf import CrossLeafCNN,GroupedImages,positive_mask,crossleaf_loss
from plant_disease_cnn.v1 import PlantDiseaseCNNV1
from tests.test_cherry_cap3 import CherryCapTests,fixture
from plant_disease_cnn.research.training import TrainingConfig as OriginalConfig
class CrossLeafTests(unittest.TestCase):
 def test_pairs_and_gradients(self):
  y=torch.tensor([6,6,6,0]);g=torch.tensor([1,1,2,-1]);x=torch.randn(4,8,requires_grad=True)
  p=positive_mask(y,g);self.assertFalse(p[0,1]);self.assertTrue(p[0,2]);self.assertFalse(p[0,3]);loss,a=crossleaf_loss(x,y,g);self.assertTrue(torch.isfinite(loss));loss.backward();self.assertGreater(x.grad.abs().sum(),0);self.assertEqual(a,{'anchors':3,'pairs':2})
  z=torch.ones(4,8,requires_grad=True);l,_=crossleaf_loss(z,y,g);self.assertTrue(torch.isfinite(l));l.backward()
  loss,a=crossleaf_loss(x[:2],y[:2],g[:2]);self.assertEqual(loss.item(),0)
 def test_training_identity_guard(self):
  m=fixture();self.assertTrue(all(g==-1 for g in GroupedImages(__import__('pathlib').Path('.'),m,'validation').groups))
  m['author_resolved_row_ids'].remove(6)
  with self.assertRaises(ValueError):GroupedImages(__import__('pathlib').Path('.'),m,'train')
  with self.assertRaises(ValueError):positive_mask(torch.tensor([6]),torch.tensor([-1]))
 def test_original_weights_rng_and_logits(self):
  torch.manual_seed(42);a=PlantDiseaseCNNV1().eval();rng=torch.get_rng_state();torch.manual_seed(42);b=CrossLeafCNN().eval();self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  for k,v in a.state_dict().items():self.assertTrue(torch.equal(v,b.state_dict()[k]))
  x=torch.rand(2,3,128,128);self.assertTrue(torch.equal(a(x),b(x)));self.assertEqual(b(x).shape,(2,39))
 def test_exact_resume(self):
  def config(**kw):return OriginalConfig(**{**kw,'model_type':'crossleaf_v1'})
  with patch('tests.test_cherry_cap3.TrainingConfig',side_effect=config):CherryCapTests().resume_check('cpu')
