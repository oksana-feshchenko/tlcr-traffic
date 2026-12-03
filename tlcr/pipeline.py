"""Повний конвеєр: відео → сегментація → TLCR смужок → аналіз → звіт."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import analyze, summary
from .config import CAM18, validate_camera
from .geometry import build_geometry
from .report import fig_counts, fig_spacetime, fig_speed, fig_tlcr, render_video
from .segmentation import YoloSegmenter
from .video import first_frame, process_video, segmentation_key, video_start_time


# ------------------------------------------------------------------ повний конвеєр
@dataclass
class RunResult:
    summary: pd.DataFrame
    vehicles: pd.DataFrame
    figs: Dict[str, plt.Figure]
    video: str
    csv: str
    info: str
    out_dir: str
    strip_occ_mean: float = float('nan')     # середня зайнятість смужок за відео (для оцінки ризику затору)
    start: Optional[datetime] = None         # час початку відео з назви файлу камери


def run(path: str, geom: dict = None, proc_fps: float = 5, imgsz: int = 960, k_thr: float = 0.25,
        max_seconds: Optional[float] = None, out_root: str = 'results', segmenter=None,
        progress: Optional[Callable[[float, str], None]] = None) -> RunResult:
    geom = validate_camera(geom or CAM18)
    key = segmentation_key(path, geom, proc_fps, imgsz, max_seconds)
    out_dir = os.path.join(out_root, f'{os.path.splitext(os.path.basename(path))[0]}_{key}')
    os.makedirs(out_dir, exist_ok=True)
    npz = os.path.join(out_dir, 'strips.npz')
    raw = os.path.join(out_dir, 'masks_raw.mp4')
    cached = os.path.exists(npz) and os.path.exists(raw)
    if cached:
        d = np.load(npz)
        P = {'t': d['t'], 'occ': d['occ'], 'tlcr': d['tlcr'], 'fps': float(d['fps']), 'raw_video': raw}
        if progress:
            progress(0.7, 'Використано збережену сегментацію (відео вже оброблялося)')
    else:
        if segmenter is None:
            if progress:
                progress(0.0, 'Завантаження моделі YOLO11-seg')
            segmenter = YoloSegmenter(imgsz=imgsz)
        sub = (lambda f, s: progress(0.7 * f, s)) if progress else None
        P = process_video(path, geom, proc_fps, segmenter, out_dir, max_seconds, sub)
    g = build_geometry(geom, first_frame(path).shape)
    A = analyze(P['t'], P['occ'], P['fps'], g.cfg, k_thr=k_thr, direction=geom.get('direction'))
    start = video_start_time(path)
    S = summary(A, P['tlcr'])
    VEH = A['VEH'].copy()
    VEH.insert(0, '№', np.arange(1, len(VEH) + 1))
    VEH['час, с'] = (VEH.t_mid - A['t'][0]).round(2)
    if start:
        VEH['годинник'] = [(start + timedelta(seconds=float(s))).strftime('%H:%M:%S') for s in VEH.t_mid]
    VEH = VEH.rename(columns={'lane': 'смуга', 'v_kmh': 'швидкість, км/год', 'span_m': 'шлях краю, м',
                              'n': 'кадрів у треку', 'anom': 'аномалія'})
    VEH['швидкість, км/год'] = VEH['швидкість, км/год'].round(1)
    VEH['шлях краю, м'] = VEH['шлях краю, м'].round(1)
    VEH = VEH.drop(columns=['t0', 't1', 't_mid'])
    csv = os.path.join(out_dir, 'vehicles.csv')
    VEH.to_csv(csv, index=False, encoding='utf-8-sig')
    S.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    figs = {'spacetime': fig_spacetime(A), 'speed': fig_speed(A, start), 'counts': fig_counts(A, start),
            'tlcr': fig_tlcr(P['t'], P['tlcr'], start)}
    for k, f in figs.items():
        f.savefig(os.path.join(out_dir, f'fig_{k}.png'), dpi=150)
    sub = (lambda f, s: progress(0.7 + 0.3 * f, s)) if progress else None
    video = render_video(A, g, P['raw_video'], os.path.join(out_dir, 'result.mp4'), start, sub)
    dur = S.attrs['duration_s']
    info = (f"Оброблено {dur:.0f} с відео, {len(P['t'])} кадрів ({P['fps']:g} кадр/с). "
            f"Напрямок руху: {'від камери' if A['direction'] > 0 else 'до камери'}"
            + (' (задано в калібруванні). ' if A['direction_given'] else
               ' (визначено за записом: у заторі може бути хибним, тому краще задати «direction» у калібруванні). ') +
            f"Похибка калібрування: до {g.calib_err_m.max():.2f} м. Середній TLCR області: {S.attrs['mean_tlcr']:.3f}."
            + (' Сегментацію взято зі збереженого результату.' if cached else ''))
    if progress:
        progress(1.0, 'Готово')
    return RunResult(S, VEH, figs, video, csv, info, out_dir, float(np.mean(P['occ']) / 255), start)
