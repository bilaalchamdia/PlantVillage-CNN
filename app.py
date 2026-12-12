
import json
from pathlib import Path

import gradio as gr
from plant_disease_cnn.inference import Predictor


# Find files relative to app.py
BASE_DIR = Path(__file__).resolve().parent

CONFIG_PATH = BASE_DIR / "configs" / "selected_model.json"
CHECKPOINT_PATH = BASE_DIR / "artifacts" / "phase12" / "selected_model.pt"

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)


# Load the trained model only when the first prediction is requested.
_predictor = None


def get_predictor():
    global _predictor

    if _predictor is None:
        if not CHECKPOINT_PATH.is_file():
            raise gr.Error(
                "Model checkpoint not found at "
                "artifacts/phase12/selected_model.pt. "
                "Please provide the selected model checkpoint."
            )

        _predictor = Predictor(
            str(CHECKPOINT_PATH),
            expected_sha256=metadata["checkpoint_sha256"]
        )

    return _predictor


def pretty_label(class_name):
    """Convert model class names into readable labels."""
    plant, _, condition = class_name.partition("___")
    plant = plant.replace(",_", ", ").replace("_", " ")

    if not condition:
        return plant

    return f"{plant} - {condition.replace('_', ' ')}"


def predict_disease(image):
    if image is None:
        raise gr.Error("Please upload a plant leaf image.")

    result = get_predictor().predict(image, top_k=5)

    return {
        pretty_label(item["label"]): item["probability"]
        for item in result["predictions"]
    }


# Gradio interface
with gr.Blocks(title="Plant Disease Detector") as demo:

    gr.Markdown("# Plant Disease Detector")

    gr.Markdown(
        "Upload an image of a plant leaf to predict "
        "potential diseases using our trained CNN model."
    )

    with gr.Row():

        image_input = gr.Image(
            type="pil",
            label="Upload Plant Leaf"
        )

        prediction_output = gr.Label(
            num_top_classes=5,
            label="Disease Predictions"
        )

    predict_button = gr.Button("Predict Disease")

    predict_button.click(
        fn=predict_disease,
        inputs=image_input,
        outputs=prediction_output
    )

    clear_button = gr.ClearButton(
        components=[image_input, prediction_output],
        value="Clear"
    )

    gr.Markdown(
        """
        **Disclaimer:** Predictions are research-demo outputs.
        Scores are uncalibrated and should not be interpreted
        as verified diagnostic confidence or field diagnoses.
        """
    )


if __name__ == "__main__":
    demo.launch()
