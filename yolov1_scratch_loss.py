"""YOLOv1-style sum of squared errors for a dense grid of detections."""

import torch
from torch import nn


class YoloLoss(nn.Module):
    """Use binary objectness, one responsible box and one class vector per cell."""

    def __init__(self, S=7, B=2, C=20):
        super().__init__()
        if min(S, B, C) < 1:
            raise ValueError("Grid size, boxes per cell and class count must be positive")
        self.S, self.B, self.C = S, B, C
        self.lambda_noobj = 0.5
        self.lambda_coord = 5

    def _get_iou(self, box1, box2):
        """Compare boxes in the same cell using image-normalized units."""
        # Cell origins cancel because both boxes are in the same cell.
        center1, center2 = box1[..., :2] / self.S, box2[..., :2] / self.S
        size1 = box1[..., 2:].clamp_min(0)
        size2 = box2[..., 2:].clamp_min(0)
        lo = torch.maximum(center1 - size1 / 2, center2 - size2 / 2)
        hi = torch.minimum(center1 + size1 / 2, center2 + size2 / 2)
        inter = (hi - lo).clamp_min(0).prod(dim=-1)
        union = size1.prod(dim=-1) + size2.prod(dim=-1) - inter
        return inter / union.clamp_min(1e-9)

    def forward(self, predictions, target):
        expected = (self.S, self.S, self.C + 5 * self.B)
        if (predictions.ndim != 4 or predictions.shape[1:] != expected
                or target.shape != predictions.shape):
            raise ValueError(f"Expected predictions and target of shape [N, {expected}]")

        has_object = target[..., self.C] > 0
        boxes = predictions[..., self.C:].reshape(*predictions.shape[:-1], self.B, 5)
        truth = target[..., self.C + 1:self.C + 5]
        with torch.no_grad():
            best = self._get_iou(boxes[..., 1:], truth.unsqueeze(-2)).argmax(dim=-1)
            responsible = nn.functional.one_hot(best, self.B).bool() & has_object.unsqueeze(-1)

        chosen = boxes[responsible]
        actual = truth[has_object]
        center_loss = (chosen[:, 1:3] - actual[:, :2]).square().sum()

        # Signed square root with finite gradient at zero. Avoid mutating a
        # tensor view saved by autograd during the forward pass.
        def signed_sqrt(t):
            return t / torch.sqrt(t.abs() + 1e-6)

        size_loss = (signed_sqrt(chosen[:, 3:]) - signed_sqrt(actual[:, 2:])).square().sum()
        object_loss = (chosen[:, 0] - 1).square().sum()
        background_loss = boxes[..., 0][~has_object].square().sum()
        class_loss = (predictions[..., :self.C] - target[..., :self.C])[has_object].square().sum()
        return (self.lambda_coord * (center_loss + size_loss)
                + object_loss + self.lambda_noobj * background_loss + class_loss)
