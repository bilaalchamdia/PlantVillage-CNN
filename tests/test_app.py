import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METADATA = json.loads((ROOT / "configs" / "selected_model.json").read_text())
CHECKPOINT = ROOT / METADATA["local_checkpoint"]

try:
    import gradio  # noqa: F401
    HAVE_GRADIO = True
except ImportError:
    HAVE_GRADIO = False


@unittest.skipUnless(HAVE_GRADIO, "gradio not installed")
class AppTests(unittest.TestCase):
    def test_pretty_label(self):
        import app
        self.assertEqual(app.pretty_label("Tomato___Early_blight"), "Tomato - Early blight")
        self.assertEqual(app.pretty_label("Pepper,_bell___healthy"), "Pepper, bell - healthy")
        self.assertEqual(app.pretty_label("Background_without_leaves"), "Background without leaves")

    def test_missing_image_raises(self):
        import app
        with self.assertRaises(gradio.Error):
            app.predict_disease(None)

    def test_missing_checkpoint_shows_error(self):
        import app
        from unittest import mock
        from PIL import Image
        with mock.patch.object(app, "CHECKPOINT_PATH", ROOT / "does-not-exist.pt"), \
             mock.patch.object(app, "_predictor", None):
            with self.assertRaises(gradio.Error):
                app.predict_disease(Image.new("RGB", (64, 64)))

    @unittest.skipUnless(CHECKPOINT.is_file(), "V1 checkpoint not present locally")
    def test_predict_returns_top5_distribution(self):
        import app
        from PIL import Image
        out = app.predict_disease(Image.new("RGB", (256, 256), (40, 120, 40)))
        self.assertEqual(len(out), 5)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in out.values()))
        self.assertEqual(list(out.values()), sorted(out.values(), reverse=True))


if __name__ == "__main__":
    unittest.main()
