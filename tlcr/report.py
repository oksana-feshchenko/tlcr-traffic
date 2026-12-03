"""Графіки та відео з накладками (маски, треки ближнього краю, лічильники)."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Callable, Optional

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .geometry import Geometry, world_line_px

LANE_COLORS = [(60, 170, 255), (255, 170, 60), (90, 200, 90), (220, 120, 220), (80, 220, 230)]
# BGR для відео: 1-ша смуга — помаранчева, 2-га — блакитна, далі зелена, бузкова, жовта
PLOT_COLORS = ['#E67E22', '#1F6FB2', '#27AE60', '#8E44AD', '#B7950B']   # ті самі смуги на графіках


def _lane_color(i: int, video: bool = False):
    pal = LANE_COLORS if video else PLOT_COLORS
    return pal[i % len(pal)]


# ------------------------------------------------------------------ графіки
def _xt(t, t0, start: Optional[datetime]):
    if start is None:
        return np.asarray(t) - t0, 'час від початку, с'
    return [start + timedelta(seconds=float(s)) for s in np.asarray(t)], 'час'


def fig_spacetime(A: dict, t_from: float = None, span: float = 60.0):
    t, cfg = A['t'], A['cfg']
    t_from = t[0] if t_from is None else t_from
    w = (t >= t_from) & (t < t_from + span)
    n = cfg.n_lanes
    fig, axs = plt.subplots(n, 1, figsize=(12, 3.2 * n if n <= 3 else 2.4 * n), sharex=True, squeeze=False)
    axs = axs[:, 0]
    for ln, ax in zip(range(n), axs):
        L = A['lanes'][ln]
        tw = t[w]
        ax.imshow(L['B'][w].T, aspect='auto', origin='lower', cmap='Greys', alpha=0.55,
                  extent=(0, (tw[-1] - t_from) if len(tw) else span, cfg.y0, cfg.y1), interpolation='nearest')
        for r in L['tracks']:
            sel = (r['tt'] >= t_from) & (r['tt'] < t_from + span)
            if sel.sum() >= 2:
                ax.plot(r['tt'][sel] - t_from, r['yy'][sel], '-', lw=2,
                        color='#C0392B' if r['anom'] else '#1F6FB2')
        # момент перетину оцінюється прямою Theil–Sen, тому для авто, що вже стояло на лінії на першому
        # кадрі, він може вийти трохи раніше за початок відео — такі авто малюються на краю діаграми
        tm = L['V'].t_mid[~L['V'].anom & L['V'].t_mid.notna()]
        for tc in tm[(tm >= t_from - 3) & (tm < t_from + span)]:
            ax.plot(max(tc - t_from, 0.3), cfg.y_mid, 'o', color='#E67E22', ms=6, clip_on=False)
        ax.axhline(cfg.y_mid, color='#E67E22', ls='--', lw=1)
        ax.set_ylabel(f'смуга {cfg.lanes[ln]}\nвідстань, м')
        ax.set_xlim(0, span)
    axs[0].set_title('Часо-просторова діаграма: сірий — зайняті смужки, сині лінії — треки ближнього краю, '
                     'помаранчеві точки — зараховані авто', fontsize=10)
    axs[-1].set_xlabel('час, с')
    fig.tight_layout()
    return fig


def fig_speed(A: dict, start=None):
    VEH, t = A['VEH'], A['t']
    fig, ax = plt.subplots(figsize=(12, 4.2))
    for i, ln in enumerate(A['cfg'].lanes):
        c = _lane_color(i)
        V = VEH[(VEH.lane == ln) & ~VEH.anom]
        x, xl = _xt(V.t_mid, t[0], start)
        ax.scatter(x, V.v_kmh, s=18, alpha=0.7, color=c, label=f'смуга {ln}: кожне авто')
    e = A['edges_w']
    good = VEH[~VEH.anom]
    med = [good.v_kmh[(good.t_mid >= a) & (good.t_mid < b)].median() for a, b in zip(e[:-1], e[1:])]
    xm, xl = _xt((e[:-1] + e[1:]) / 2, t[0], start)
    ax.plot(xm, med, 'k-o', lw=2, ms=4, label='медіана у вікні 30 с')
    ax.set_ylabel('швидкість, км/год'); ax.set_xlabel(xl)
    ax.set_ylim(bottom=0); ax.grid(alpha=0.3); ax.legend(loc='upper right', fontsize=9)
    ax.set_title('Швидкість кожного транспортного засобу (метод ближнього краю)', fontsize=11)
    fig.tight_layout()
    return fig


def fig_counts(A: dict, start=None, bin_s: float = 60.0):
    t, VEH = A['t'], A['VEH']
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={'width_ratios': [1.3, 1]})
    good = VEH[~VEH.anom]
    for name, times, st in (('ближній край', good.t_mid.to_numpy(), '-'),
                            ('пороговий метод', np.concatenate([L['thr_t'] for L in A['lanes'].values()]), '--'),
                            ('пороговий + фільтр', np.concatenate([L['thr_filt_t'] for L in A['lanes'].values()]), ':')):
        tt = np.sort(times)
        x, xl = _xt(np.r_[t[0], tt, t[-1]], t[0], start)
        ax[0].step(x, np.r_[0, np.arange(1, len(tt) + 1), len(tt)], st, where='post', lw=2, label=f'{name}: {len(tt)}')
    ax[0].set_ylabel('кількість авто, наростаючим підсумком'); ax[0].set_xlabel(xl)
    ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)
    ax[0].set_title('Кількість авто, що перетнули лінію підрахунку', fontsize=11)
    dur = t[-1] - t[0]
    b = bin_s if dur >= 2 * bin_s else max(10.0, dur / 4)
    edges = np.arange(t[0], t[-1] + b, b)
    labels = A['cfg'].lanes
    width = b * 0.8 / len(labels)
    for i, ln in enumerate(labels):
        c = _lane_color(i)
        n = np.histogram(good.t_mid[good.lane == ln], bins=edges)[0]
        q = n / b * 3600
        pos = edges[:-1] + b / 2 + (i - (len(labels) - 1) / 2) * width
        x, xl = _xt(pos, t[0], start)
        ax[1].bar(x, q, width=(width / 86400 if start else width), color=c, label=f'смуга {ln}')
    ax[1].set_ylabel('інтенсивність, авто/год'); ax[1].set_xlabel(xl)
    ax[1].set_title(f'Інтенсивність за інтервали {b:.0f} с', fontsize=11)
    ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3, axis='y')
    fig.tight_layout()
    return fig


def fig_tlcr(t: np.ndarray, tlcr: np.ndarray, start=None):
    fig, ax = plt.subplots(figsize=(12, 3.2))
    x, xl = _xt(t, t[0], start)
    ax.plot(x, tlcr, color='#7F8C8D', lw=0.8, alpha=0.6, label='кожен кадр')
    k = max(1, int(round(len(t) / max(t[-1] - t[0], 1) * 10)))
    sm = pd.Series(tlcr).rolling(k, center=True, min_periods=1).mean()
    ax.plot(x, sm, color='#1F6FB2', lw=2, label='ковзне середнє 10 с')
    ax.set_ylabel('TLCR області'); ax.set_xlabel(xl); ax.set_ylim(0, max(0.05, float(np.max(tlcr)) * 1.15))
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    ax.set_title('Зайнятість області аналізу (TLCR)', fontsize=11)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ відео з накладками
def render_video(A: dict, g: Geometry, raw_path: str, out_path: str, start=None,
                 progress: Optional[Callable[[float, str], None]] = None) -> str:
    """Прохід 2: кадри з масками + треки ближнього краю зі швидкістю, лінія підрахунку, лічильники."""
    import imageio.v2 as imageio
    t, cfg = A['t'], A['cfg']
    rd = imageio.get_reader(raw_path)
    wr = imageio.get_writer(out_path, fps=A['fps'], codec='libx264', quality=7, macro_block_size=1)
    VEH = A['VEH'][~A['VEH'].anom]
    cross = {ln: np.sort(VEH.t_mid[VEH.lane == ln].to_numpy()) for ln in cfg.lanes}
    line = world_line_px(g, cfg.y_mid, *cfg.x_span)
    nl = cfg.n_lanes
    n = len(t)
    for i, fr in enumerate(rd):
        if i >= n:
            break
        ti = t[i]
        img = cv2.cvtColor(np.asarray(fr), cv2.COLOR_RGB2BGR)
        cv2.polylines(img, [g.roi], True, (255, 255, 255), 1)
        cv2.line(img, tuple(line[0]), tuple(line[1]), (255, 255, 255), 2)
        for ln in range(nl):
            x0, x1 = cfg.lane_x(ln)
            col = _lane_color(ln, video=True)
            for r in A['lanes'][ln]['tracks']:
                if r['anom'] or not (r['t0'] <= ti <= r['t1']):
                    continue
                y = float(np.interp(ti, r['tt'], r['yy']))
                p = world_line_px(g, y, x0 + 0.2, x1 - 0.2)
                cv2.line(img, tuple(p[0]), tuple(p[1]), col, 3)
                lbl = f"{r['v_kmh']:.0f} km/h"
                org = (int(p[1][0]) + 6, int(p[1][1]) + 5) if ln >= nl / 2 else (int(p[0][0]) - 95, int(p[0][1]) + 5)
                cv2.putText(img, lbl, org, 0, 0.6, (0, 0, 0), 4)
                cv2.putText(img, lbl, org, 0, 0.6, col, 2)
            # спалах на лінії підрахунку протягом 0,6 с після зарахування
            c = cross[cfg.lanes[ln]]
            if len(c) and np.any((ti - c >= 0) & (ti - c < 0.6)):
                p = world_line_px(g, cfg.y_mid, x0, x1)
                cv2.line(img, tuple(p[0]), tuple(p[1]), (0, 230, 255), 6)
        # панель
        cnt = [int(np.sum(cross[n] <= ti)) for n in cfg.lanes]
        el = ti - t[0]
        recent = VEH[(VEH.t_mid <= ti) & (VEH.t_mid > ti - 30)]
        v_now = recent.v_kmh.median() if len(recent) else float('nan')
        q = sum(cnt) / el * 3600 if el > 5 else float('nan')
        cv2.rectangle(img, (10, 10), (370, 150 + 25 * (nl - 2)), (25, 25, 25), -1)
        clock = (start + timedelta(seconds=float(ti))).strftime('%H:%M:%S') if start else f'{el:6.1f} s'
        lines = [(f'time  {clock}', (255, 255, 255))] + \
                [(f'lane {n}: {c} veh', _lane_color(i, video=True)) for i, (n, c) in enumerate(zip(cfg.lanes, cnt))] + \
                [(f'speed (30 s): {v_now:.0f} km/h' if np.isfinite(v_now) else 'speed (30 s): -', (255, 255, 255)),
                 (f'flow: {q:.0f} veh/h' if np.isfinite(q) else 'flow: -', (255, 255, 255))]
        for j, (s, col) in enumerate(lines):
            cv2.putText(img, s, (22, 38 + 25 * j), 0, 0.65, col, 2)
        wr.append_data(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if progress and i % 10 == 0:
            progress(i / n, 'Відео з результатами')
    rd.close()
    wr.close()
    return out_path
