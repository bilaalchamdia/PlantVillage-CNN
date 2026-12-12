"""Run the local handoff model on one user-provided image."""
import argparse,json
from PIL import Image
from plant_disease_cnn.inference import Predictor
def main():
 p=argparse.ArgumentParser();p.add_argument('--image',required=True);p.add_argument('--checkpoint',default='artifacts/phase12/selected_model.pt');p.add_argument('--metadata',default='configs/selected_model.json');args=p.parse_args();m=json.load(open(args.metadata));model=Predictor(args.checkpoint,expected_sha256=m['checkpoint_sha256'])
 with Image.open(args.image) as image:print(json.dumps(model.predict(image),indent=2))
if __name__=='__main__':main()
