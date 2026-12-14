"""Load YOLO text labels from an image,label CSV manifest."""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class ComposeTransform:
    def __init__(self, size=(448, 448)):
        self.size = size

    def __call__(self, image, boxes):
        # Stretch the full frame. Normalized coordinates are unchanged.
        pixels = np.array(image.resize(self.size), dtype=np.float32)
        return torch.from_numpy(pixels).permute(2, 0, 1).div(255), boxes


def read_manifest(csv_file):
    pairs = []
    with open(csv_file, newline="", encoding="utf-8-sig") as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            if not row:
                continue
            row = [name.strip() for name in row]
            if not pairs and [s.lower() for s in row] == ["image", "label"]:
                continue
            if len(row) != 2 or not all(row):
                raise ValueError(f"{csv_file}:{line}: expected image,label")
            pairs.append(tuple(row))
    if not pairs:
        raise ValueError(f"{csv_file}: no training examples")
    return pairs


class YOLODataset(Dataset):
    """Encode one object per cell. First entry wins when centers share a cell."""

    def __init__(self, csv_file, img_dir, label_dir, S=7, B=2, C=20, transform=None):
        if min(S, B, C) < 1:
            raise ValueError("Grid size, boxes per cell and class count must be positive")
        self.annotations = read_manifest(csv_file)
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        self.transform = transform or ComposeTransform((64 * S, 64 * S))
        self.S, self.B, self.C = S, B, C

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        img_name, label_name = self.annotations[index]
        path = self.label_dir / label_name
        boxes = []
        with path.open(encoding="utf-8-sig") as labels:
            for number, line in enumerate(labels, 1):
                if not line.strip():
                    continue
                try:
                    cls, x, y, w, h = map(float, line.split())
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: expected class x y width height") from exc
                if not (cls.is_integer() and 0 <= cls < self.C and
                        0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError(f"{path}:{number}: invalid class or normalized box")
                boxes.append((cls, x, y, w, h))

        with Image.open(self.img_dir / img_name) as image:
            image, boxes = self.transform(
                image.convert("RGB"), torch.tensor(boxes, dtype=torch.float32).reshape(-1, 5)
            )
        target = torch.zeros(self.S, self.S, self.C + 5 * self.B)
        for cls, x, y, w, h in boxes.tolist():
            row = min(int(self.S * y), self.S - 1)
            col = min(int(self.S * x), self.S - 1)
            cell = target[row, col]
            if cell[self.C] == 0:
                # Centers use cell units. Sizes use full-image units.
                cell[int(cls)] = 1
                cell[self.C:self.C + 5] = torch.tensor(
                    [1, self.S * x - col, self.S * y - row, w, h]
                )
        return image, target
