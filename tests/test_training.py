"""CPU loss/loader checks and a shape-only forward pass without allocating weights."""

import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from yolov1_scratch_dataset import YOLODataset
from yolov1_scratch_loss import YoloLoss
from yolov1_scratch_model import YOLOv1GoogLeNet


class TrainingTests(unittest.TestCase):
    def test_architecture_and_grid_shape(self):
        with torch.device("meta"):
            model = YOLOv1GoogLeNet().eval()
            self.assertEqual(sum(isinstance(m, torch.nn.Conv2d) for m in model.modules()), 24)
            self.assertEqual(sum(isinstance(m, torch.nn.Linear) for m in model.modules()), 2)
            self.assertEqual(model(torch.empty(2, 3, 448, 448)).shape, (2, 7, 7, 30))
            with self.assertRaises(ValueError):
                model(torch.empty(1, 3, 640, 640))

    def test_loader_and_cell_collision(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("RGB", (10, 12), "red").save(root / "frame.png")
            manifest = root / "train.csv"
            (root / "frame.txt").write_text("1 0.5 0.5 0.3 0.4\n0 0.5 0.5 0.1 0.1\n")
            for header in ("", "image,label\n"):
                manifest.write_text(header + "frame.png,frame.txt\n")
                dataset = YOLODataset(manifest, root, root, C=2)
                self.assertEqual(len(dataset), 1)
                image, target = dataset[0]
                self.assertEqual(image.shape, (3, 448, 448))
                torch.testing.assert_close(image[:, 0, 0], torch.tensor([1., 0., 0.]))
                self.assertEqual(target.shape, (7, 7, 12))
                torch.testing.assert_close(
                    target[3, 3, :7], torch.tensor([0., 1., 1., .5, .5, .3, .4])
                )
            (root / "frame.txt").write_text("2 0.5 0.5 0.3 0.4\n")
            with self.assertRaisesRegex(ValueError, "invalid class"):
                dataset[0]

    def test_iou_uses_image_units(self):
        # Width 1/7, horizontal shift half a cell => intersection/union = 1/3.
        a = torch.tensor([.25, .5, 1 / 7, .2])
        b = torch.tensor([.75, .5, 1 / 7, .2])
        self.assertAlmostEqual(YoloLoss()._get_iou(a, b).item(), 1 / 3, places=5)

    def test_assignment_and_backward(self):
        target = torch.zeros(1, 7, 7, 30)
        target[0, 2, 3, 2] = 1
        target[0, 2, 3, 20:25] = torch.tensor([1., .2, .6, .1, .15])
        pred = torch.zeros_like(target)
        pred[0, 2, 3, 26:30] = target[0, 2, 3, 21:25]
        pred.requires_grad_()
        loss = YoloLoss()(pred, target)
        self.assertAlmostEqual(loss.item(), 2.)  # missing class and confidence
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertEqual(pred.grad[0, 2, 3, 20].item(), 0.)
        self.assertEqual(pred.grad[0, 2, 3, 25].item(), -2.)

    def test_empty_cells_and_bad_shape(self):
        pred = torch.ones(1, 7, 7, 30, requires_grad=True)
        loss = YoloLoss()(pred, torch.zeros_like(pred))
        self.assertEqual(loss.item(), 49.)  # 49 empty cells * 2 boxes * 0.5
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        with self.assertRaises(ValueError):
            YoloLoss()(pred, torch.zeros(1, 7, 7, 25))


if __name__ == "__main__":
    unittest.main()
