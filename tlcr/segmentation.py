"""Сегментація транспортних засобів моделлю YOLO11-seg (Ultralytics)."""
from __future__ import annotations

import cv2
import numpy as np

VEH_CLASSES = [2, 3, 5, 7]          # COCO: car, motorcycle, bus, truck


# ------------------------------------------------------------------ сегментація
class YoloSegmenter:
    """Об'єднана маска всіх транспортних засобів кадру (YOLO11-seg, класи car/motorcycle/bus/truck)."""

    def __init__(self, weights: str = 'yolo11s-seg.pt', imgsz: int = 960, conf: float = 0.25, device=None):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.device = imgsz, conf, device

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        r = self.model.predict(frame, classes=VEH_CLASSES, imgsz=self.imgsz, conf=self.conf,
                               retina_masks=True, verbose=False, device=self.device)[0]
        m = np.zeros(frame.shape[:2], bool)
        if r.masks is not None and len(r.boxes):
            m = (r.masks.data.cpu().numpy() > 0.5).any(0)
            if m.shape != frame.shape[:2]:
                m = cv2.resize(m.astype(np.uint8), frame.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
        return m
