"""Аналіз часо-просторової діаграми: треки ближнього краю, швидкість, кількість, пороговий метод, підсумок."""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from . import strips as ts


# ------------------------------------------------------------------ аналіз (метод з tlcr_strips)
def accepted_tracks(tracks, direction: int, cfg: ts.StripCfg, E: np.ndarray = None, t: np.ndarray = None) -> List[dict]:
    """Те саме відсіювання, що в ts.edge_vehicles, але зі збереженням самих треків (для накладок на відео).
    Момент зарахування — фактичний перетин треком лінії підрахунку; якщо передано ближні краї E і час кадрів t,
    перетин розірваного біля лінії треку підтверджується ближніми краями на продовженні його прямої."""
    return ts.accept_tracks(tracks, direction, cfg, E=E, t=t, actual_time=True)


def analyze(t: np.ndarray, occ: np.ndarray, fps: float, cfg: ts.StripCfg, k_thr: float = 0.25,
            win: float = 30.0, direction: int = None) -> dict:
    """direction: +1 — рух від камери (уздовж смужок від 0 до 40 м), −1 — до камери. Для нерухомої камери
    напрямок відомий і задається в її калібруванні (поле «direction»). Якщо не задано — визначається за записом
    (ts.estimate_direction); у заторі, коли авто стоять або повзуть, така оцінка ненадійна."""
    O_all = occ.astype(np.float32) / 255
    lanes = {}                                   # ключ — порядковий номер смуги i; підпис — cfg.lanes[i]
    for ln in range(cfg.n_lanes):
        O = ts.drop_bad_frames(ts.lane_view(O_all, ln, cfg))
        B = ts.binarize_clean(O, fps, cfg)
        lanes[ln] = {'O': O, 'B': B, 'E': ts.near_edges(B)}
    Ec = sum(L['E'].astype(np.int16) for L in lanes.values())
    direction_given = direction in (1, -1)
    if not direction_given:
        direction = ts.estimate_direction(Ec, fps, cfg) if len(t) > 3 * fps else 1
    edges_w = np.arange(t[0], t[-1] + win, win)
    if len(edges_w) < 2:
        edges_w = np.array([t[0], t[-1] + 1e-6])
    Lz = cfg.zone[1] - cfg.zone[0]
    veh_rows = []
    for ln in range(cfg.n_lanes):
        L = lanes[ln]
        raw = ts.stitch_tracks(ts.link_edges(L['E'], t, direction, cfg), direction, cfg)   # зшивання через зупинку
        trk = accepted_tracks(raw, direction, cfg, E=L['E'], t=t)
        V = pd.DataFrame([{k: v for k, v in r.items() if k not in ('tt', 'yy')} for r in trk],
                         columns=['t0', 't1', 't_mid', 'v_kmh', 'span_m', 'n'])
        anom = ts.flag_anomalies(V) if len(V) else np.zeros(0, bool)
        for r, a in zip(trk, anom):
            r['anom'] = bool(a)
        V['anom'] = anom
        V['lane'] = cfg.lanes[ln]
        L['tracks'], L['V'] = trk, V
        # базовий пороговий метод (TLCR зони 6 м) + фільтр різкого підйому
        x = ts.zone_tlcr(L['O'], cfg)
        k = k_thr[min(ln, len(k_thr) - 1)] if isinstance(k_thr, (list, tuple)) else k_thr   # поріг окремо для смуг
        #   (для третьої й далі смуги — останній заданий)
        up, end = ts.pulse_bounds(x, k)
        good = V[~V.anom & V.t_mid.notna()]
        v_w = np.array([good.v_kmh[(good.t_mid >= a) & (good.t_mid < b)].median() for a, b in zip(edges_w[:-1], edges_w[1:])])
        v_fill = np.nanmedian(v_w) if np.isfinite(v_w).any() else np.nan
        v_w = np.where(np.isfinite(v_w), v_w, v_fill)
        if len(up):
            wi = np.clip(np.searchsorted(edges_w, t[up], side='right') - 1, 0, len(v_w) - 1)
            v = v_w[wi] / 3.6
            ok = np.isfinite(v)
            v = np.where(ok, np.maximum(v, 0.3), 1.0)
            gap = np.r_[np.inf, t[up[1:]] - t[end[:-1]]]
            jump, dt = x[up] - x[up - 1], np.maximum(t[up] - t[up - 1], 1e-3)
            rise = ok & (gap < 0.5) & (jump > 0.1) & (jump / dt > 2.5 * v / Lz)
        else:
            rise = np.zeros(0, bool)
        L['thr_t'] = t[end] if len(up) else np.zeros(0)
        L['thr_filt_t'] = t[end][~rise] if len(up) else np.zeros(0)
        L['x_zone'] = x
        veh_rows.append(V)
    VEH = pd.concat(veh_rows, ignore_index=True)
    VEH = VEH[VEH.t_mid.notna()].sort_values('t_mid').reset_index(drop=True)
    return {'t': t, 'fps': fps, 'lanes': lanes, 'direction': direction, 'direction_given': direction_given,
            'VEH': VEH, 'edges_w': edges_w,
            'k_thr': k_thr, 'cfg': cfg}


def summary(A: dict, tlcr: np.ndarray) -> pd.DataFrame:
    t = A['t']
    dur = max(t[-1] - t[0], 1e-6)
    VEH = A['VEH']
    rows = []
    labels = list(A['cfg'].lanes)
    for ln in labels + ['разом']:
        V = VEH[~VEH.anom] if ln == 'разом' else VEH[(VEH.lane == ln) & ~VEH.anom]
        lanes = range(len(labels)) if ln == 'разом' else (labels.index(ln),)
        n_thr = sum(len(A['lanes'][l]['thr_t']) for l in lanes)
        n_flt = sum(len(A['lanes'][l]['thr_filt_t']) for l in lanes)
        rows.append({
            'Смуга': ln,
            'Авто (ближній край)': len(V),
            'Інтенсивність, авто/год': round(len(V) / dur * 3600),
            'Медіанна швидкість, км/год': round(V.v_kmh.median(), 1) if len(V) else np.nan,
            'Середня швидкість, км/год': round(V.v_kmh.mean(), 1) if len(V) else np.nan,
            'Пороговий метод': n_thr,
            'Пороговий + фільтр': n_flt,
            'Аномальних треків': int(VEH[(VEH.lane == ln) if ln != 'разом' else slice(None)].anom.sum()),
        })
    S = pd.DataFrame(rows)
    S.attrs['duration_s'] = dur
    S.attrs['mean_tlcr'] = float(np.mean(tlcr))
    return S
