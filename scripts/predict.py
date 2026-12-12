"""Classify one image using the verified official label order and saved transform."""

import argparse
import json
from pathlib import Path

from PIL import Image
import torch

from plant_disease_cnn import CNNConfig, COURSEWORK_CLASS_NAMES, PlantDiseaseCNN, PlantDiseaseCNNV1


def predict(checkpoint_path: Path, image_path: Path, top_k: int = 5) -> list[dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = CNNConfig.from_dict(checkpoint["model_config"])
    names = checkpoint["class_names"]
    if tuple(names) != COURSEWORK_CLASS_NAMES or config.num_classes != len(names):
        raise ValueError("This command requires the verified official 39-class label contract")
    if not 1 <= top_k <= len(names):
        raise ValueError("top_k must be between 1 and 39")
    preprocessing = checkpoint["preprocessing"]
    if preprocessing["mode"] != "RGB" or preprocessing["scale"] != "/255":
        raise ValueError("Unsupported checkpoint preprocessing")
    if preprocessing["interpolation"] != "Pillow bilinear":
        raise ValueError("Unsupported resize interpolation")
    height, width = preprocessing["resize"]
    with Image.open(image_path) as source:
        image = source.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        pixels = pixels.reshape(height, width, 3).permute(2, 0, 1).float().div_(255).unsqueeze(0)
    kind = checkpoint.get("model_type", "baseline")
    if kind not in ("baseline", "v1"):
        raise ValueError("Unsupported checkpoint model type")
    model = (PlantDiseaseCNNV1(config,allow_custom_architecture=checkpoint.get('allow_custom_architecture',False))
             if kind == "v1" else PlantDiseaseCNN(config)).eval()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    with torch.inference_mode():
        logits = model(pixels)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite predictions")
        values, indices = logits.softmax(dim=1)[0].topk(top_k)
    return [{"class_index":i,"class_name":names[i],"probability":p}
            for p,i in zip(values.tolist(),indices.tolist())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(predict(args.checkpoint,args.image,args.top_k),indent=2))


if __name__ == "__main__":
    main()
