"""Optional calibration iterator for a matching NCHW ONNX graph."""
from pathlib import Path

import numpy as np
from onnxruntime.quantization import CalibrationDataReader
from PIL import Image


class YOLOCalibrationDataReader(CalibrationDataReader):
    """Supply RGB float32 tensors in [0, 1]. Choose the graph's actual input size."""

    def __init__(self, calibration_dir, *, input_name, image_size, max_samples=None):
        if not input_name or image_size < 1 or (max_samples is not None and max_samples < 1):
            raise ValueError("Specify a graph input name, side length and positive sample limit")
        self.input_name = input_name
        self.image_size = image_size
        self.files = sorted(p for p in Path(calibration_dir).iterdir()
                            if p.is_file() and p.suffix.lower() in {".npy", ".jpg", ".jpeg", ".png"})
        self.files = self.files[:max_samples]
        if not self.files:
            raise ValueError("No calibration samples")
        self.rewind()

    def __len__(self):
        return len(self.files)

    def rewind(self):
        self.samples = iter(self.files)

    def get_next(self):
        path = next(self.samples, None)
        if path is None:
            return None
        size = self.image_size
        if path.suffix.lower() == ".npy":
            data = np.load(path, allow_pickle=False).astype(np.float32)
            if data.ndim == 3:
                data = data[None]
        else:
            with Image.open(path) as im:
                image = im.convert("RGB").resize((size, size))
                data = (np.asarray(image, dtype=np.float32) / 255).transpose(2, 0, 1)[None]
        if data.shape != (1, 3, size, size) or not np.all((0 <= data) & (data <= 1)):
            raise ValueError(f"Expected one RGB sample in [0, 1] with side {size}")
        return {self.input_name: np.ascontiguousarray(data)}
