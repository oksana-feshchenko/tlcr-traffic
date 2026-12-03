"""Калібрування камери (гомографія), область аналізу, індекси смужок по 0,5 м."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import strips as ts


# ------------------------------------------------------------------ налаштування геометрії
@dataclass
class Geometry:
    H: np.ndarray
    Hinv: np.ndarray
    roi: np.ndarray
    roi_mask: np.ndarray
    flat: np.ndarray
    lab: np.ndarray
    cnt: np.ndarray
    cfg: ts.StripCfg
    calib_err_m: np.ndarray
    scale: float


def strip_cfg(geom: dict) -> ts.StripCfg:
    """Параметри смужок і методу з конфігурації камери: смуги, лінія підрахунку, розділ «params».
    Зона 6 м порогового методу, якщо її не задано, стоїть симетрично навколо лінії підрахунку."""
    from .config import lane_numbers
    y_mid = geom.get('y_mid', 11.0)
    p = dict(geom.get('params', {}))
    p['zone'] = tuple(p.get('zone', (y_mid - 3.0, y_mid + 3.0)))
    return ts.StripCfg(lane_w=geom['lane_w'], y_mid=y_mid, lanes=tuple(lane_numbers(geom)),
                       lane_x0=geom.get('lane_x0'), **p)


def build_geometry(geom: dict, frame_shape) -> Geometry:
    """Гомографія, маска області та індекси смужок для кадру заданого розміру.
    Якщо розмір кадру відрізняється від того, на якому задано точки, точки масштабуються."""
    h, w = frame_shape[:2]
    W0, H0 = geom.get('frame_size', [w, h])
    sx, sy = w / W0, h / H0
    sc = lambda pts: [(p[0] * sx, p[1] * sy) for p in pts]
    if 'points' in geom:                              # довільні пари «піксель → метри на дорозі»
        img_pts = sc([p[:2] for p in geom['points']])
        world = [tuple(p[2:4]) for p in geom['points']]
    else:                                             # прямокутник на розмітці + проміжні штрихи
        L = geom['n_periods'] * geom['dash_period']
        img_pts = sc(geom['cal_img']) + sc(geom.get('dash_img', []))
        world = [(0, 0), (geom['lane_w'], 0), (geom['lane_w'], L), (0, L)] + \
                [(0, (k + 1) * geom['dash_period']) for k in range(len(geom.get('dash_img', [])))]
    H = ts.homography(img_pts, world)
    err = np.linalg.norm(ts.to_world(H, img_pts) - np.array(world), axis=1)
    roi = np.array(sc(geom['roi']), np.int32)
    roi_mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(roi_mask, [roi], 1)
    roi_mask = roi_mask.astype(bool)
    cfg = strip_cfg(geom)
    flat, lab, cnt = ts.strip_index(H, roi_mask, cfg)
    if cnt.min() <= 0:
        raise ValueError('Частина смужок не потрапляє в область аналізу — перевірте точки калібрування й область.')
    return Geometry(H, np.linalg.inv(H), roi, roi_mask, flat, lab, cnt, cfg, err, (sx + sy) / 2)


def world_line_px(g: Geometry, Y: float, x0: float, x1: float) -> np.ndarray:
    return ts.to_world(g.Hinv, [(x0, Y), (x1, Y)]).astype(int)


def draw_strips(frame: np.ndarray, g: Geometry) -> np.ndarray:
    """Кадр із накладеними смужками (для перевірки калібрування)."""
    ov = frame.copy()
    lab_img = np.full(frame.shape[0] * frame.shape[1], -1)
    lab_img[g.flat] = g.lab
    lab_img = lab_img.reshape(frame.shape[:2])
    base = [(0, 200, 0), (0, 200, 200), (200, 130, 0), (200, 0, 200), (0, 130, 230)]   # смуги по черзі
    pal = np.array([[c, tuple(v * 11 // 20 for v in c)] for c in base], np.uint8)       # світла / темна смужка
    m = lab_img >= 0
    ln, kk = lab_img[m] // g.cfg.K, lab_img[m] % g.cfg.K
    ov[m] = (0.55 * ov[m] + 0.45 * pal[ln % len(base), kk % 2]).astype(np.uint8)
    cv2.polylines(ov, [g.roi], True, (255, 255, 255), 1)
    for i, n in enumerate(g.cfg.lanes):               # номер смуги біля початку її смужок
        q = world_line_px(g, g.cfg.y0 + 1.0, *g.cfg.lane_x(i)).mean(0).astype(int)
        cv2.putText(ov, str(n), (int(q[0]) - 6, int(q[1]) + 6), 0, 0.7, (0, 0, 0), 4)
        cv2.putText(ov, str(n), (int(q[0]) - 6, int(q[1]) + 6), 0, 0.7, (255, 255, 255), 2)
    p = world_line_px(g, g.cfg.y_mid, *g.cfg.x_span)
    cv2.line(ov, tuple(p[0]), tuple(p[1]), (255, 255, 255), 2)
    cv2.putText(ov, f'count line {g.cfg.y_mid:g} m', (int(p[1][0]) + 8, int(p[1][1]) + 5), 0, 0.6, (255, 255, 255), 2)
    return ov
