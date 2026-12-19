"""Tests for src/gradcam.py. Validation leaf photos only.

    python -m unittest tests.test_gradcam -v
"""
import unittest

import numpy as np
from PIL import Image

from src import predict
from src.data import CLASSES, read_splits, resized_path
from src.gradcam import gradcam, input_tensor, overlay


class GradCamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = predict.load_model()
        rows = read_splits("val")
        cls.photos = []
        for name in ("EB", "Healthy", "LB"):
            row = next(r for r in rows if r["class"] == name)
            with Image.open(resized_path(row["image_path"])) as im:
                im.load()
                cls.photos.append(im)

    def test_shape_range_and_not_zero(self):
        for photo in self.photos:
            heat = gradcam(self.model, input_tensor(photo))
            self.assertEqual(heat.shape, (224, 224))
            self.assertGreaterEqual(heat.min(), 0.0)
            self.assertLessEqual(heat.max(), 1.0)
            self.assertGreater(heat.max(), 0.0)

    def test_works_with_frozen_weights_and_no_grad(self):
        """The gradient trap, at its worst: every weight frozen AND the caller inside torch.no_grad()."""
        import torch

        x = input_tensor(self.photos[0])
        expected = gradcam(self.model, x)
        before = [p.requires_grad for p in self.model.parameters()]
        try:
            self.model.requires_grad_(False)
            with torch.no_grad():
                heat = gradcam(self.model, x)
        finally:
            for p, flag in zip(self.model.parameters(), before):
                p.requires_grad_(flag)
        self.assertGreater(heat.max(), 0.0)
        np.testing.assert_allclose(heat, expected, atol=1e-6)

    def test_leaves_model_clean(self):
        gradcam(self.model, input_tensor(self.photos[0]))
        self.assertFalse(self.model.training)
        self.assertEqual(len(self.model.layer4._forward_hooks), 0)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_same_input_same_heatmap(self):
        x = input_tensor(self.photos[2])
        np.testing.assert_array_equal(gradcam(self.model, x), gradcam(self.model, x))

    def test_default_is_predicted_class_and_classes_differ(self):
        x = input_tensor(self.photos[0])
        k = int(self.model(x).argmax(1))
        other = (k + 1) % 3  # another leaf class
        np.testing.assert_array_equal(gradcam(self.model, x), gradcam(self.model, x, k))
        self.assertFalse(np.allclose(gradcam(self.model, x, k), gradcam(self.model, x, other)),
                         f"{CLASSES[k]} and {CLASSES[other]} gave the same heatmap")

    def test_overlay_keeps_size_and_colours_only_the_crop(self):
        photo = Image.new("RGB", (570, 256), (100, 100, 100))
        out = np.asarray(overlay(photo, np.ones((224, 224), dtype=np.float32)))
        self.assertEqual(out.shape, (256, 570, 3))
        self.assertTrue((out[0, 0] == 100).all())             # outside the centre crop: untouched
        self.assertEqual(out[128, 285].tolist(), [111, 60, 60])  # 0.6 * grey + 0.4 * jet(1.0) = dark red


if __name__ == "__main__":
    unittest.main()
