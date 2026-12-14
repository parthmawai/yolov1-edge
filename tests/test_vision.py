"""Synthetic detector fixtures. No camera, weights or execution provider required."""

import unittest

import numpy as np

from vision import CLASSES, detect, draw, preprocess


def outputs(boxes, scores, ids):
    return [
        np.array(boxes, np.float32).reshape(1, -1, 4),
        np.array([scores], np.float32),
        np.array([ids], np.uint8),
    ]


class VisionTests(unittest.TestCase):
    def test_rgb_scaling_and_stretch(self):
        image = np.full((20, 40, 3), (255, 80, 0), np.uint8)
        blob = preprocess(image)
        self.assertEqual(blob.shape, (1, 3, 640, 640))
        self.assertEqual(blob.dtype, np.float32)
        np.testing.assert_allclose(blob[0, :, 0, 0], [0, 80 / 255, 1])
        with self.assertRaises(ValueError):
            preprocess(image[:, :, 0])

    def test_class_aware_suppression_and_clipping(self):
        raw = outputs(
            [[-10, 64, 320, 700], [0, 66, 320, 640], [0, 64, 320, 640]],
            [0.95, 0.85, 0.9], [1, 1, 0],
        )
        found = detect(raw, 1280, 720)
        self.assertEqual([d.class_id for d in found], [1, 0])
        self.assertAlmostEqual(found[0].score, 0.95)
        self.assertEqual(found[0][:4], (0, 72, 640, 720))
        self.assertEqual(len(CLASSES), 80)
        self.assertEqual(CLASSES[1], "bicycle")

    def test_invalid_and_empty_detections(self):
        raw = outputs(
            [[0, 0, 20, 20]] * 3 + [[0, 0, np.inf, 2], [90, 90, 50, 50], [-9, 0, -1, 2]],
            [0.3, 0.8, np.nan, 0.7, 0.8, 0.8], [1, 80, 0, 0, 1, 1],
        )
        self.assertEqual(detect(raw, 320, 180), [])
        self.assertEqual(detect(outputs([], [], []), 320, 180), [])

    def test_shape_validation(self):
        raw = outputs([[10, 10, 220, 180]], [0.8], [1])
        for i, shape in enumerate(((1, 1, 5), (1, 2), (1, 1, 1))):
            bad = raw.copy()
            bad[i] = np.zeros(shape)
            with self.assertRaises(ValueError):
                detect(bad, 640, 640)
        with self.assertRaises(ValueError):
            detect(raw, 640, 640, threshold=1.2)

    def test_draw_keeps_original_unchanged(self):
        image = np.zeros((240, 320, 3), np.uint8)
        raw = outputs([[40, 80, 320, 300]], [0.9], [79])
        rendered = draw(image, detect(raw, 320, 240), "CPU", 12.3)
        self.assertEqual(image.shape, rendered.shape)
        self.assertFalse(image.any())
        self.assertTrue(rendered[30, 20].any())
        self.assertTrue(rendered[-25:].any())


if __name__ == "__main__":
    unittest.main()
