"""Читання відео з заданою частотою кадрів, TLCR смужок кожного кадру, кеш результатів."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

import cv2
import numpy as np

from . import strips as ts
from .geometry import build_geometry


# ------------------------------------------------------------------ обробка відео
def video_start_time(path: str) -> Optional[datetime]:
    """Час початку з назви файлу камери (cam18stream_<unix>.mp4), київський час (UTC+2 у лютому; без DST-тонкощів)."""
    m = re.search(r'stream_(\d{9,11})', os.path.basename(path))
    if not m:
        return None
    t = datetime.fromtimestamp(int(m.group(1)), tz=timezone.utc)
    try:
        from zoneinfo import ZoneInfo
        return t.astimezone(ZoneInfo('Europe/Kyiv')).replace(tzinfo=None)
    except Exception:
        return (t + timedelta(hours=2)).replace(tzinfo=None)


def file_key(path: str, *params) -> str:
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        h.update(f.read(8 << 20))
    h.update(str(os.path.getsize(path)).encode())
    h.update(json.dumps(params, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def segmentation_key(path: str, geom: dict, fps, imgsz, max_seconds) -> str:
    """Ключ збереженої сегментації (папка <відео>_<ключ>): вміст відео й налаштування, що впливають на маски
    та смужки. Напрямок руху («direction») і параметри методу з «params», крім меж і довжини смужок (y0, y1, dy),
    на сегментацію не впливають, тому в ключ не входять: зміна порогів не потребує повторної сегментації."""
    key = {k: v for k, v in geom.items() if k not in ('direction', 'params')}
    strips = {k: v for k, v in geom.get('params', {}).items() if k in ('y0', 'y1', 'dy')}
    if strips:
        key['strips'] = strips
    return file_key(path, key, fps, imgsz, max_seconds)


def first_frame(path: str, tries: int = 300) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    for _ in range(tries):
        ok, f = cap.read()
        if ok and f is not None:
            cap.release()
            return f
    cap.release()
    raise RuntimeError('Не вдалося прочитати жодного кадру з відео.')


def process_video(path: str, geom: dict, proc_fps: float, segmenter: Callable[[np.ndarray], np.ndarray],
                  work_dir: str, max_seconds: Optional[float] = None,
                  progress: Optional[Callable[[float, str], None]] = None) -> dict:
    """Прохід 1: кадри з частотою proc_fps → маски → TLCR смужок і TLCR області; кадри з масками у проміжне відео."""
    import imageio.v2 as imageio
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError('Не вдалося відкрити відео.')
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = n_src / src_fps if n_src > 0 else None
    if max_seconds:
        dur = min(dur, max_seconds) if dur else max_seconds
    g = None
    T, OCC, TL = [], [], []
    step = 1.0 / proc_fps
    t_next, bad = None, 0
    raw_path = os.path.join(work_dir, 'masks_raw.mp4')
    writer = imageio.get_writer(raw_path, fps=proc_fps, codec='libx264', quality=7, macro_block_size=1)
    while True:
        ok = cap.grab()
        if not ok:
            bad += 1
            if bad > 100:
                break
            continue
        bad = 0
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if max_seconds and t > max_seconds:
            break
        if t_next is not None and t < t_next - 1e-6:
            continue
        t_next = t + step if t_next is None or t_next + step < t else t_next + step
        ok, f = cap.retrieve()
        if not ok or f is None:
            continue
        if g is None:
            g = build_geometry(geom, f.shape)
        m = segmenter(f)
        T.append(t)
        OCC.append(np.round(ts.strip_occupancy(m, g.flat, g.lab, g.cnt) * 255).astype(np.uint8))
        TL.append(float(m[g.roi_mask].mean()))
        ov = f.copy()
        ov[m] = (0.45 * ov[m] + 0.55 * np.array((80, 220, 80))).astype(np.uint8)
        writer.append_data(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB))
        if progress and dur:
            progress(min(t / dur, 1.0), f'Сегментація YOLO: {t:.0f} / {dur:.0f} с відео')
    cap.release()
    writer.close()
    if not T:
        raise RuntimeError('У відео не знайдено кадрів для обробки.')
    res = {'t': np.array(T), 'occ': np.array(OCC, np.uint8), 'tlcr': np.array(TL), 'fps': float(proc_fps),
           'raw_video': raw_path}
    np.savez_compressed(os.path.join(work_dir, 'strips.npz'), t=res['t'], occ=res['occ'], tlcr=res['tlcr'],
                        fps=res['fps'])
    return res
