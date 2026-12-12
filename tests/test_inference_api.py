import hashlib,json,tempfile,unittest
from pathlib import Path
import torch
from PIL import Image
from plant_disease_cnn import PlantDiseaseCNNV1,COURSEWORK_CLASS_NAMES,COURSEWORK_DATASET_REVISION
from plant_disease_cnn.inference import Predictor
class InferenceTests(unittest.TestCase):
 def test_contract_and_preprocessing(self):
  with tempfile.TemporaryDirectory() as tmp:
   model=PlantDiseaseCNNV1();path=Path(tmp)/'model.pt';torch.save({'model_type':'v1','model_config':model.config.to_dict(),'model_state_dict':model.state_dict(),'class_names':list(COURSEWORK_CLASS_NAMES),'dataset_revision':COURSEWORK_DATASET_REVISION,'preprocessing':{'mode':'RGB','resize':[128,128],'interpolation':'Pillow bilinear','scale':'/255'}},path);sha=hashlib.sha256(path.read_bytes()).hexdigest();p=Predictor(path,expected_sha256=sha)
   im=Image.new('L',(256,192),128);x=p.preprocess(im);self.assertEqual(x.shape,(3,128,128));self.assertTrue(torch.allclose(x,torch.full_like(x,128/255)))
   a=p.predict(im);b=p.predict(im);self.assertEqual(a,b);self.assertEqual(len(a['predictions']),5);self.assertFalse(a['probabilities_calibrated']);self.assertFalse(p.model.training)
   with self.assertRaises(ValueError):p.predict(im,top_k=40)
   with self.assertRaises(TypeError):p.preprocess('image')
   with self.assertRaises(ValueError):Predictor(path,expected_sha256='0'*64)
   c=torch.load(path,weights_only=True);c['class_names'].reverse();torch.save(c,path)
   with self.assertRaises(ValueError):Predictor(path,expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
