"""Stable image inference API for teammates; probabilities are uncalibrated."""
import hashlib
from pathlib import Path
import torch
from PIL import Image
from . import CNNConfig,PlantDiseaseCNNV1,COURSEWORK_CLASS_NAMES,COURSEWORK_DATASET_REVISION
class Predictor:
    """Load the selected V1 checkpoint and classify one uploaded image."""

    def __init__(self,checkpoint,*,expected_sha256,device='cpu'):
        """Verify checkpoint identity, class order and preprocessing before loading weights."""
        path=Path(checkpoint)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected_sha256:raise ValueError('Checkpoint hash mismatch')
        c=torch.load(path,map_location='cpu',weights_only=True)
        if c['model_type']!='v1' or tuple(c['class_names'])!=COURSEWORK_CLASS_NAMES or c['dataset_revision']!=COURSEWORK_DATASET_REVISION:raise ValueError('Checkpoint label/model contract mismatch')
        p=c['preprocessing']
        if any(p.get(k)!=v for k,v in {'mode':'RGB','resize':[128,128],'interpolation':'Pillow bilinear','scale':'/255'}.items()):raise ValueError('Preprocessing contract mismatch')
        self.device=torch.device(device);self.model=PlantDiseaseCNNV1(CNNConfig.from_dict(c['model_config']));self.model.load_state_dict(c['model_state_dict'],strict=True);self.model.to(self.device).eval()
    @staticmethod
    def preprocess(image):
        """Match the training cache with a 128×128 RGB tensor in CHW order scaled to [0, 1]."""
        if not isinstance(image,Image.Image):raise TypeError('Expected PIL.Image.Image')
        im=image.convert('RGB').resize((128,128),Image.Resampling.BILINEAR)
        return torch.frombuffer(bytearray(im.tobytes()),dtype=torch.uint8).reshape(128,128,3).permute(2,0,1).float().div(255)
    def predict(self,image,*,top_k=5):
        """Return the top label and ranked, uncalibrated softmax scores for one image."""
        if type(top_k) is not int or not 1<=top_k<=39:raise ValueError('top_k must be an integer from 1 to 39')
        with torch.inference_mode():
            logits=self.model(self.preprocess(image).unsqueeze(0).to(self.device))[0]
            if not torch.isfinite(logits).all():raise RuntimeError('Non-finite output')
            probs=logits.softmax(0).cpu();values,indices=probs.topk(top_k)
        return {'predicted_class':COURSEWORK_CLASS_NAMES[int(indices[0])],'predictions':[{'class_id':int(i),'label':COURSEWORK_CLASS_NAMES[int(i)],'probability':float(v)} for i,v in zip(indices,values)],'probabilities_calibrated':False,'scope':'Research demo; Cherry generalisation unresolved; not a verified field diagnosis'}
