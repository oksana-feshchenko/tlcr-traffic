"""
Перегляд результатів ймовірнісного прогнозу затору (модуль 02, перевірка з виключенням одного дня).

Читає збережені файли й нічого не перераховує:
  tlcr_120s_C.csv        — ряд TLCR_len області C з кроком 2 хв (модуль 01; або повний tlcr_120s.csv)
  predictions_loo.csv    — ймовірності p_base_tod, p_base_lr, p_A, p_B для кожного моменту й горизонту
  episodes_labelled.csv  — епізоди затору за критерієм (2.16)
  metrics.csv            — метрики за горизонтами
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

DEFAULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'forecast')

MODEL_NAMES = {'p_base_tod': 'частота за годиною доби', 'p_base_lr': 'поточний TLCR (лог. регресія)',
               'p_A': 'спосіб А — класифікація події', 'p_B': 'спосіб Б — прогнозний розподіл'}
DAY_NAMES = ['пн', 'вт', 'ср', 'чт', 'пт', 'сб', 'нд']


def _naive(s: pd.Series) -> pd.Series:
    t = pd.to_datetime(s.astype(str).str.slice(0, 19))
    return t


@dataclass
class ForecastData:
    series: pd.DataFrame
    pred: pd.DataFrame
    episodes: pd.DataFrame
    metrics: pd.DataFrame

    @property
    def days(self):
        return sorted(self.pred.day.unique())

    def day_label(self, day: str) -> str:
        d = pd.Timestamp(day)
        n = int(((self.episodes.start.dt.normalize()) == d).sum())
        return f"{d:%d.%m.%Y} ({DAY_NAMES[d.weekday()]}) — заторів: {n}"


def load(folder: str = DEFAULT_DIR) -> ForecastData:
    def p(*names):
        for n in names:
            f = os.path.join(folder, n)
            if os.path.exists(f):
                return f
        raise FileNotFoundError(f'Немає файлу {names[0]} у {folder}')
    s = pd.read_csv(p('tlcr_120s_C.csv', 'tlcr_120s.csv'))
    if 'roi' in s:
        s = s[s.roi == 'C']
    s['time'] = _naive(s.time)
    if 'valid' in s:
        s = s[s.valid.astype(str).str.lower().isin(['true', '1'])]
    pr = pd.read_csv(p('predictions_loo.csv'))
    pr['time'] = _naive(pr.time)
    pr['day'] = pr.time.dt.strftime('%Y-%m-%d')
    ep = pd.read_csv(p('episodes_labelled.csv'))
    ep['start'], ep['end'] = pd.to_datetime(ep.start), pd.to_datetime(ep.end)
    me = pd.read_csv(p('metrics.csv'))
    return ForecastData(s.sort_values('time').reset_index(drop=True), pr, ep, me)


def metrics_table(fd: ForecastData, H: int) -> pd.DataFrame:
    m = fd.metrics[fd.metrics['H, хв'] == H].copy()
    m['модель'] = m['модель'].map(MODEL_NAMES).fillna(m['модель'])
    m = m.drop(columns=['H, хв', 'позитивних'])
    return m.rename(columns={'тривог на день': 'тривог/день (p ≥ 0,5)'}).reset_index(drop=True)


def event_summary(fd: ForecastData, H: int, model: str = 'p_B', thr: float = 0.5) -> pd.DataFrame:
    """Для кожного епізоду: чи було попередження (p ≥ thr) за H хв до початку, і за скільки хвилин."""
    rows = []
    P = fd.pred[fd.pred.H == H]
    for _, e in fd.episodes.iterrows():
        w = P[(P.time >= e.start - pd.Timedelta(minutes=H + 2)) & (P.time < e.start)]
        hit = w[w[model] >= thr]
        lead = (e.start - hit.time.min()).total_seconds() / 60 if len(hit) else None
        rows.append({'початок затору': e.start.strftime('%d.%m %H:%M'), 'тривалість, хв': int(e.dur_min),
                     'попереджено': 'так' if len(hit) else 'ні',
                     'за, хв': round(lead) if lead is not None else '—'})
    return pd.DataFrame(rows)


def fig_day(fd: ForecastData, day: str, H: int, thr: float = 0.5, models=('p_A', 'p_B', 'p_base_lr')):
    d0 = pd.Timestamp(day)
    d1 = d0 + pd.Timedelta(days=1)
    S = fd.series[(fd.series.time >= d0) & (fd.series.time < d1)]
    P = fd.pred[(fd.pred.day == day) & (fd.pred.H == H)].set_index('time')
    if len(P):          # під час затору прогноз не робиться — розриваємо лінію на пропусках, а не з'єднуємо
        P = P[~P.index.duplicated()].reindex(pd.date_range(P.index.min(), P.index.max(), freq='2min'))
    P = P.rename_axis('time').reset_index()
    E =fd.episodes[(fd.episodes.start < d1) & (fd.episodes.end > d0)]
    fig, ax = plt.subplots(2, 1, figsize=(13, 6.2), sharex=True, gridspec_kw={'height_ratios': [1, 1.1]})
    for a in ax:
        for _, e in E.iterrows():
            a.axvspan(e.start, e.end, color='#E74C3C', alpha=0.15, lw=0)
    ax[0].plot(S.time, S.tlcr_len, color='#1F6FB2', lw=1.4, label='TLCR_len (крок 2 хв)')
    ax[0].axhline(0.18, color='#7F8C8D', ls='--', lw=1, label='поріг зайнятості критерію затору 0,18')
    ax[0].set_ylabel('TLCR_len'); ax[0].legend(loc='upper left', fontsize=9); ax[0].grid(alpha=0.3)
    ax[0].set_title(f'{fd.day_label(day)}   ·   червоним — епізоди затору', fontsize=11)
    styles = {'p_A': ('#E67E22', '-'), 'p_B': ('#2E8B57', '-'), 'p_base_lr': ('#7F8C8D', ':'), 'p_base_tod': ('#9B59B6', ':')}
    for m in models:
        if m in P:
            c, ls = styles.get(m, ('k', '-'))
            ax[1].plot(P.time, P[m], ls, color=c, lw=1.8 if m in ('p_A', 'p_B') else 1.2, label=MODEL_NAMES.get(m, m))
    ax[1].axhline(thr, color='k', ls='--', lw=1, label=f'поріг попередження {thr:g}'.replace('.', ','))
    ax[1].set_ylim(-0.02, 1.02); ax[1].set_ylabel(f'ймовірність затору\nпротягом {H} хв')
    ax[1].legend(loc='upper left', fontsize=9, ncol=2); ax[1].grid(alpha=0.3)
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax[1].set_xlabel('час')
    if len(S):
        ax[1].set_xlim(S.time.min(), S.time.max())
    fig.text(0.99, 0.005, 'Попередні результати: перевірка з виключенням одного дня; моделі не налаштовувались.',
             ha='right', fontsize=8, color='#555555')
    fig.tight_layout()
    return fig
