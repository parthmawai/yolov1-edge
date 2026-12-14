"""Image utilities for a separate three-output detector with COCO-80 class IDs."""

from typing import NamedTuple

import cv2
import numpy as np


INPUT_SIZE = 640
CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


class Detection(NamedTuple):
    """Source image pixels, with exclusive right and bottom edges."""

    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    class_id: int


def preprocess(frame):
    """Stretch a BGR camera frame to square RGB, batch first and channels first."""
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
        raise ValueError("Expected a nonempty uint8 BGR image")
    return cv2.dnn.blobFromImage(frame, 1 / 255, (INPUT_SIZE, INPUT_SIZE), swapRB=True)


def detect(outputs, width, height, threshold=0.45):
    """Filter decoded XYXY boxes in 640-pixel space and suppress within each class."""
    if width <= 0 or height <= 0 or not 0 <= threshold <= 1:
        raise ValueError("Expected positive frame dimensions and a threshold in [0, 1]")
    boxes, scores, ids = outputs
    if (boxes.ndim != 3 or boxes.shape[0] != 1 or boxes.shape[2] != 4
            or scores.shape != boxes.shape[:2] or ids.shape != scores.shape):
        raise ValueError("Expected boxes [1,N,4], scores [1,N], class_ids [1,N]")

    valid = (
        np.isfinite(boxes).all(axis=-1) & (scores >= threshold) & (scores <= 1)
        & (ids >= 0) & (ids < len(CLASSES)) & (ids == np.floor(ids))
    )
    xyxy = boxes[valid].clip(0, INPUT_SIZE).astype(np.float64)
    scores, ids = scores[valid], ids[valid]
    xywh = xyxy.copy()
    xywh[:, 2:] -= xyxy[:, :2]
    nonempty = (xywh[:, 2:] > 0).all(axis=1)
    xyxy *= np.array([width, height, width, height]) / INPUT_SIZE

    detections = []
    for class_id in np.unique(ids[nonempty]):
        indices = np.flatnonzero(nonempty & (ids == class_id))
        # OpenCV takes XYWH and returns indices local to the current class.
        keep = cv2.dnn.NMSBoxes(xywh[indices].tolist(), scores[indices].tolist(), 0.0, 0.4)
        for local in np.ravel(keep):
            i = indices[local]
            x1, y1, x2, y2 = xyxy[i]
            detections.append(Detection(
                int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2)),
                float(scores[i]), int(class_id),
            ))
    return sorted(detections, key=lambda d: d.score, reverse=True)


def draw(frame, detections, backend, latency_ms):
    """Annotate a copy with the caller's backend description and measured inference time."""
    view = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    accent = (68, 224, 180)
    ink = (33, 28, 22)
    for d in detections:
        cv2.rectangle(view, (d.x1, d.y1), (d.x2 - 1, d.y2 - 1), accent, 2)
        label = f"{CLASSES[d.class_id]} {d.score:.2f}"
        (w, h), baseline = cv2.getTextSize(label, font, 0.5, 1)
        x = max(0, min(d.x1, view.shape[1] - w - 8))
        y = max(h + 6, d.y1 - baseline - 3)
        cv2.rectangle(view, (x, y - h - 4), (x + w + 8, y + baseline + 2), accent, -1)
        cv2.putText(view, label, (x + 4, y), font, 0.5, ink, 1, cv2.LINE_AA)

    status = f"{backend}   /   Inference {latency_ms:.1f} ms   /   Objects {len(detections)}"
    height, width = view.shape[:2]
    scale = min(0.5, (width - 8) / max(1, cv2.getTextSize(status, font, 1, 1)[0][0]))
    if scale > 0:
        cv2.rectangle(view, (0, height - 30), (width - 1, height - 1), ink, -1)
        cv2.putText(view, status, (4, height - 10), font, scale, accent, 1, cv2.LINE_AA)
    return view
