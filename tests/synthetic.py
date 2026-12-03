"""Синтетичне відео для тестів: авто — прямокутники на площині дороги камери 18 з відомими швидкостями."""
import os

import cv2
import numpy as np

from tlcr import strips as ts
from tlcr.config import CAM18
from tlcr.geometry import build_geometry

CAR_BGR = (40, 40, 230)


def make_video(path: str, duration: float = 30.0, fps: int = 25, seed: int = 0, blink: float = 0.03):
    """Пише відео й повертає еталон: масив (смуга 0/1, момент перетину лінії 11 м, швидкість км/год)."""
    g = build_geometry(CAM18, (800, 1280, 3))
    rng = np.random.default_rng(seed)
    cars = []
    for lane in (0, 1):
        t = 1.0
        while t < duration - 5:
            cars.append((lane, t, rng.uniform(25, 60), rng.uniform(4.0, 5.0)))
            t += rng.uniform(1.6, 4.0)
    truth = [(lane, t0 + (g.cfg.y_mid + 6) / (v / 3.6), v) for lane, t0, v, L in cars]
    truth = np.array([r for r in truth if r[1] < duration - 0.5])
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (1280, 800))
    for i in range(int(duration * fps)):
        t = i / fps
        f = np.full((800, 1280, 3), 70, np.uint8)
        cv2.fillPoly(f, [g.roi], (90, 90, 90))
        for lane, t0, v, L in cars:
            y = -6 + (t - t0) * v / 3.6
            if y < -6 or y > 45 or rng.random() < blink:      # blink — «мигання» маски
                continue
            xc = -1.875 if lane == 0 else 1.875
            poly = ts.to_world(g.Hinv, [(xc - 0.9, y), (xc + 0.9, y), (xc + 0.9, y + L), (xc - 0.9, y + L)])
            cv2.fillPoly(f, [poly.astype(np.int32)], CAR_BGR)
        wr.write(f)
    wr.release()
    return truth


def color_segmenter(frame: np.ndarray) -> np.ndarray:
    """Замість YOLO: маска пікселів кольору авто (для тестів без нейромережі)."""
    return (frame[:, :, 2] > 180) & (frame[:, :, 0] < 80)
