"""
Ризик виникнення затору протягом 15 хв за відео.

Модель — логістична регресія на двох ознаках, які ПЗ вимірює з відео:
  occ_m3  — TLCR_len, усереднений за 6 хв (три інтервали по 2 хв: два попередні з історії камери + поточне відео);
  v_ratio — медіанна швидкість авто зараз / найбільша медіанна швидкість за останні 20 хв (падіння швидкості).
Навчання — на рядах камери 18 за 03–11.02.2020 (tlcr_120s_C.csv — модуль 01, speed_120s.csv — ноутбук 06)
і 13 епізодах затору (episodes_labelled.csv — модуль 02). Якість — перевірка з виключенням одного дня.

TLCR_len поточного відео оцінюється із середньої зайнятості смужок: TLCR_len ≈ 0,867 · occ + 0,004
(04.02.2020 07:20–07:50, кореляція 1,000).

Перенавчання:  python -m tlcr.risk          → data/forecast/risk_model.json
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from typing import Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'forecast')
MODEL_FILE = os.path.join(DATA_DIR, 'risk_model.json')
H_MIN = 15                      # горизонт прогнозу, хв
OCC_JAM = 0.18                  # поріг TLCR_len (6 хв) у критерії затору (модуль 02)
OCC_FROM_STRIPS = (0.867, 0.004)
FEATURES = ('occ_m3', 'v_ratio')


# ------------------------------------------------------------------ дані
def load_history(folder: str = DATA_DIR) -> pd.DataFrame:
    """Ряд камери з кроком 2 хв (київський час без зони): tlcr_len, n_veh, v_med, intensity_vph."""
    s = pd.read_csv(os.path.join(folder, 'tlcr_120s_C.csv'))
    s['time'] = pd.to_datetime(s['time'].astype(str).str.slice(0, 19))
    s = s[s['valid'].astype(str).str.lower().isin(['true', '1'])].set_index('time')[['tlcr_len', 'n_veh']]
    f = os.path.join(folder, 'speed_120s.csv')
    if os.path.exists(f):
        v = pd.read_csv(f)
        v['time'] = pd.to_datetime(v['time'].astype(str).str.slice(0, 19))
        v = v.set_index('time')
        v.loc[~v['valid'].astype(bool), ['v_med', 'intensity_vph']] = np.nan
        s = s.join(v[['v_med', 'intensity_vph']], how='left')
    else:
        s['v_med'], s['intensity_vph'] = np.nan, np.nan
    s = s.sort_index()
    s['day'] = s.index.normalize()
    return s


def add_features(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    g = s.groupby('day')
    s['occ_m3'] = g['tlcr_len'].transform(lambda x: x.rolling(3, min_periods=2).mean())
    s['v_ref'] = g['v_med'].transform(lambda x: x.rolling(10, min_periods=3).max())
    s['v_ratio'] = (s['v_med'] / s['v_ref']).clip(upper=1.0)
    return s


def load_episodes(folder: str = DATA_DIR) -> pd.DataFrame:
    ep = pd.read_csv(os.path.join(folder, 'episodes_labelled.csv'))
    ep['start'], ep['end'] = pd.to_datetime(ep['start']), pd.to_datetime(ep['end'])
    return ep


def label(s: pd.DataFrame, ep: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    s['congested'], s['y'], s['soon'] = 0, 0, False
    for e in ep.itertuples():
        s.loc[e.start:e.end, 'congested'] = 1
        s.loc[e.start - pd.Timedelta(minutes=H_MIN):e.start - pd.Timedelta(minutes=2), 'y'] = 1
        s.loc[e.start - pd.Timedelta(minutes=H_MIN):e.start, 'soon'] = True
    return s


# ------------------------------------------------------------------ модель
def _fit(X: np.ndarray, y: np.ndarray):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=10.0, max_iter=2000).fit(X, y)


def _alarm_stats(s: pd.DataFrame, p: pd.Series, thr: float, ep: pd.DataFrame, days):
    """Тривога — безперервний проміжок p ≥ thr. Повертає (попереджені, час попередження кожного, хибних, днів)."""
    sig = (p >= thr).reindex(s.index).fillna(False)
    prev = sig.groupby(s['day']).shift(1).fillna(False).astype(bool)
    gap = s.index.to_series().diff().dt.total_seconds().ne(120).to_numpy()
    starts = sig & (~prev | gap)
    calm = (s['congested'] == 0) & ~s['soon'] & s['v_ratio'].notna()
    in_days = s['day'].isin(days)
    fa = int((starts & calm & in_days).sum())
    n_days = int(s.loc[calm & in_days, 'day'].nunique())
    leads = []
    for e in ep.itertuples():
        if e.start.normalize() not in set(days):
            continue
        w = sig.loc[e.start - pd.Timedelta(minutes=H_MIN):e.start - pd.Timedelta(minutes=2)]
        leads.append((e.start - w[w].index.min()).total_seconds() / 60 if w.any() else np.nan)
    return leads, fa, n_days


def _thr_for_budget(s, p, ep, days, budget):
    best = None
    for thr in np.unique(np.quantile(p.dropna(), np.linspace(0.80, 0.9995, 200)))[::-1]:
        leads, fa, nd = _alarm_stats(s, p, thr, ep, days)
        if fa / max(nd, 1) > budget:
            break
        best = thr
    return best if best is not None else float(p.max()) + 1e-9


def train(folder: str = DATA_DIR, budgets=(2.0, 3.0)) -> dict:
    ep = load_episodes(folder)
    s = label(add_features(load_history(folder)), ep)
    tr = s[(s['congested'] == 0) & s['occ_m3'].notna() & s['v_ratio'].notna()]
    days = sorted(tr['day'].unique())
    m = _fit(tr[list(FEATURES)].to_numpy(), tr['y'].to_numpy())
    p_all = pd.Series(m.predict_proba(tr[list(FEATURES)].to_numpy())[:, 1], index=tr.index)
    # перевірка з виключенням одного дня: модель і поріг тривоги — без цього дня
    p_oof = pd.Series(np.nan, index=tr.index)
    loo = {}
    for budget in budgets:
        leads, fa, nd = [], 0, 0
        for d in days:
            trn = tr[tr['day'] != d]
            md = _fit(trn[list(FEATURES)].to_numpy(), trn['y'].to_numpy())
            p_tr = pd.Series(md.predict_proba(trn[list(FEATURES)].to_numpy())[:, 1], index=trn.index)
            thr = _thr_for_budget(s, p_tr, ep, [x for x in days if x != d], budget)
            te = tr[tr['day'] == d]
            p_te = pd.Series(md.predict_proba(te[list(FEATURES)].to_numpy())[:, 1], index=te.index)
            p_oof.loc[te.index] = p_te
            l, f, n = _alarm_stats(s, p_te, thr, ep, [d])
            leads += l; fa += f; nd += n
        hits = int(np.sum(~np.isnan(leads)))
        loo[f'{budget:g}'] = {'попереджено': hits, 'епізодів': len(leads),
                              'медіана_попередження_хв': float(np.nanmedian(leads)) if hits else None,
                              'хибних_на_день': round(fa / max(nd, 1), 2)}
    model = {
        'опис': 'Логістична регресія: P(затор почнеться протягом 15 хв) за TLCR_len (6 хв) і падінням швидкості',
        'ознаки': list(FEATURES), 'coef': m.coef_[0].tolist(), 'intercept': float(m.intercept_[0]),
        'p_high': _thr_for_budget(s, p_all, ep, days, budgets[0]),     # ≈ 2 хибні тривоги на день
        'p_medium': _thr_for_budget(s, p_all, ep, days, budgets[-1]),  # ≈ 3 хибні тривоги на день
        'v_free_kmh': float(tr['v_ref'].median()),
        'occ_from_strips': list(OCC_FROM_STRIPS), 'occ_jam': OCC_JAM, 'horizon_min': H_MIN,
        'навчання': {'днів': len(days), 'епізодів': len(ep), 'моментів': int(len(tr)),
                     'період': f'{tr.index.min():%d.%m.%Y} – {tr.index.max():%d.%m.%Y}'},
        'перевірка_з_виключенням_дня': loo,
        'створено': datetime.now().strftime('%Y-%m-%d %H:%M'),
    }
    return model


def load_model(path: str = MODEL_FILE) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def predict_p(model: dict, occ_m3: float, v_ratio: float) -> float:
    z = model['intercept'] + model['coef'][0] * occ_m3 + model['coef'][1] * v_ratio
    return float(1 / (1 + np.exp(-z)))


# ------------------------------------------------------------------ оцінка для відео
def assess(model: dict, start: Optional[datetime], strip_occ_mean: float, v_med: float, n_veh: int, duration_s: float,
           hist: Optional[pd.DataFrame] = None) -> dict:
    """Ризик затору для щойно обробленого відео. Історія камери (попередні 20 хв) береться з hist, якщо відомий час
    початку відео й для нього є дані; поточний інтервал — виміряний з відео."""
    a, b = model['occ_from_strips']
    occ_now = a * strip_occ_mean + b
    q_now = n_veh / max(duration_s, 1) * 3600
    H = pd.DataFrame()
    if start is not None and hist is not None and len(hist):
        t_bin = pd.Timestamp(start).floor('2min')
        H = hist[(hist.index < t_bin) & (hist.index >= t_bin - pd.Timedelta(minutes=30)) & (hist['day'] == t_bin.normalize())]
    prev_occ = H['tlcr_len'].dropna().iloc[-2:].tolist() if len(H) else []
    occ_m3 = float(np.mean(prev_occ + [occ_now]))
    prev_v = H['v_med'].dropna().iloc[-9:].tolist() if len(H) else []
    v_ref = max(prev_v + [v_med]) if prev_v and np.isfinite(v_med) else model['v_free_kmh']
    v_ratio = float(min(v_med / v_ref, 1.0)) if np.isfinite(v_med) and v_ref > 0 else 1.0
    p = predict_p(model, occ_m3, v_ratio)
    if occ_m3 >= model['occ_jam']:
        level, color = 'затор уже триває', '#C0392B'
    elif p >= model['p_high']:
        level, color = 'високий', '#E74C3C'
    elif p >= model['p_medium']:
        level, color = 'підвищений', '#E67E22'
    else:
        level, color = 'низький', '#27AE60'
    reasons = []
    if occ_m3 >= 0.10:
        reasons.append(f'зайнятість дороги зростає (TLCR_len за 6 хв = {occ_m3:.3f}, поріг затору {model["occ_jam"]})')
    if v_ratio <= 0.8:
        reasons.append(f'швидкість упала до {v_ratio:.0%} від швидкості вільного руху ({v_med:.0f} з {v_ref:.0f} км/год)')
    if not reasons:
        reasons.append('зайнятість і швидкість у межах вільного руху')
    return {'p': p, 'level': level, 'color': color, 'occ_now': occ_now, 'occ_m3': occ_m3, 'v_med': v_med,
            'v_ref': v_ref, 'v_ratio': v_ratio, 'intensity_vph': q_now, 'history_bins': len(H), 'reasons': reasons,
            'start': start, 'hist': H}


def risk_markdown(r: dict, model: dict) -> str:
    v = model['перевірка_з_виключенням_дня'].get('3') or next(iter(model['перевірка_з_виключенням_дня'].values()))
    hist = (f'{r["history_bins"]} інтервалів історії камери до {r["start"]:%H:%M}' if r['history_bins']
            else 'історії камери для цього моменту немає — оцінка лише за відео')
    when = f' · відео від {r["start"]:%d.%m.%Y %H:%M}' if r['start'] else ''
    return (f'### Ризик затору протягом {model["horizon_min"]} хв: '
            f'<span style="color:{r["color"]}">**{r["level"]}**</span>'
            + ('' if r['level'] == 'затор уже триває' else f' · ймовірність **{r["p"]:.0%}**') + f'{when}\n\n'
            + '\n'.join(f'- {x}' for x in r['reasons']) +
            f'\n\nВиміряно з відео: TLCR_len ≈ {r["occ_now"]:.3f}, медіанна швидкість '
            f'{r["v_med"]:.0f} км/год, інтенсивність {r["intensity_vph"]:.0f} авто/год. Враховано: {hist}.\n\n'
            f'<small>Модель: логістична регресія за TLCR_len (6 хв) і падінням швидкості, навчена на '
            f'{model["навчання"]["днів"]} днях ({model["навчання"]["епізодів"]} епізодів затору). Перевірка з виключенням '
            f'одного дня: попереджено {v["попереджено"]}/{v["епізодів"]} заторів, медіанно за '
            f'{v["медіана_попередження_хв"]:.0f} хв, ≈ {v["хибних_на_день"]:.1f} хибних тривог на день.</small>')


def fig_risk(r: dict, model: dict) -> plt.Figure:
    H = r['hist']
    t_now = pd.Timestamp(r['start']).floor('2min') if r['start'] else None
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
    if len(H) and t_now is not None:
        ax[0].plot(H.index, H['tlcr_len'], 'o-', color='0.55', ms=3, label='історія камери')
        ax[1].plot(H.index, H['v_med'], 'o-', color='0.55', ms=3, label='історія камери')
        x_now = t_now
    else:
        x_now = 0
    ax[0].plot([x_now], [r['occ_now']], 'o', color=r['color'], ms=9, label='це відео')
    ax[0].axhline(model['occ_jam'], ls='--', color='#C0392B', lw=1, label='поріг затору')
    ax[0].set_title('Зайнятість дороги TLCR_len'); ax[0].set_ylim(0, max(0.3, r['occ_now'] * 1.2))
    ax[1].plot([x_now], [r['v_med']], 'o', color=r['color'], ms=9, label='це відео')
    ax[1].axhline(0.8 * r['v_ref'], ls='--', color='#E67E22', lw=1, label='80 % швидкості вільного руху')
    ax[1].set_title('Медіанна швидкість, км/год'); ax[1].set_ylim(0, max(80, (r['v_ref'] or 0) * 1.2))
    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=8, loc='lower left')
        if len(H):
            a.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        else:
            a.set_xticks([])
    title = 'Затор уже триває' if r['level'] == 'затор уже триває' else \
        f'Ризик затору протягом {model["horizon_min"]} хв: {r["level"]} ({r["p"]:.0%})'
    fig.suptitle(title, color=r['color'])
    fig.tight_layout()
    return fig


_CACHE: dict = {}


def context():
    """Модель і історія камери (завантажуються один раз)."""
    if 'model' not in _CACHE:
        _CACHE['model'] = load_model()
        try:
            _CACHE['hist'] = load_history() if _CACHE['model'] else None
        except Exception:
            _CACHE['hist'] = None
    return _CACHE['model'], _CACHE['hist']


def assess_video(start: Optional[datetime], strip_occ_mean: float, v_med: float, n_veh: int, duration_s: float):
    """Markdown-висновок і рисунок ризику для обробленого відео; без моделі — підказка й None."""
    model, hist = context()
    if model is None:
        return ('### Ризик затору\nМоделі ще немає: виконайте `python -m tlcr.risk` '
                '(потрібні data/forecast/tlcr_120s_C.csv, speed_120s.csv, episodes_labelled.csv).'), None
    if strip_occ_mean is None or not np.isfinite(strip_occ_mean):
        return '### Ризик затору\nНемає даних зайнятості для цього відео.', None
    v = float(v_med) if v_med is not None and np.isfinite(v_med) else float('nan')
    r = assess(model, start, strip_occ_mean, v, int(n_veh or 0), float(duration_s or 60), hist)
    return risk_markdown(r, model), fig_risk(r, model)


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    m = train()
    with open(MODEL_FILE, 'w', encoding='utf-8') as f:
        json.dump(m, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(m, ensure_ascii=False, indent=1, default=str))
