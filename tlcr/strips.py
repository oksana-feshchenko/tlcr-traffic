"""
tlcr_strips.py — швидкість і кількість транспортних засобів за «лінійною» зайнятістю смуги руху.

Кожна смуга області C ділиться вздовж дороги на смужки завдовжки dy (0,5 м). На кожному кадрі для кожної
смужки обчислюється частка пікселів, зайнятих масками авто (це TLCR смужки). Матриця «час × смужка»
для смуги руху — це часо-просторова діаграма: кожне авто на ній — похила смуга, нахил якої дорівнює швидкості.

Способи визначення швидкості:
  1 — тривалість імпульсу в зоні 6 м:          v = (L_зони + L_авто) / τ        (потрібна довжина авто)
  2 — тривалість і площа імпульсу:            v = L_зони / (τ − A)             (довжина авто скорочується)
  4 — ближній край авто, кожна машина:        v = нахил y_краю(t)              (без довжини й ширини авто)
  5 — затримка між сигналами ближніх країв у двох зонах (взаємна кореляція):  v = D / τ_затримки
  9 — потік / щільність:                       v = q · L̄_авто / зайнятість

Ближній (до камери) край маски лежить біля поверхні дороги, а дальній «подовжений» висотою кузова,
тому способи 4 і 5 використовують саме ближній край. Еталон (трекінг) також бере нижній край рамки.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import theilslopes


# ---------------------------------------------------------------- калібрування
def homography(img_pts: Sequence[Tuple[float, float]], world_pts: Sequence[Tuple[float, float]]) -> np.ndarray:
    """Гомографія 3×3 (пікселі → метри на дорозі) з ≥ 4 пар точок; при > 4 — найменші квадрати (DLT)."""
    A = []
    for (u, v), (x, y) in zip(img_pts, world_pts):
        A.append([-u, -v, -1, 0, 0, 0, u * x, v * x, x])
        A.append([0, 0, 0, -u, -v, -1, u * y, v * y, y])
    _, _, vt = np.linalg.svd(np.asarray(A, float))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def to_world(H: np.ndarray, pts) -> np.ndarray:
    p = np.asarray(pts, float).reshape(-1, 2)
    q = np.column_stack([p, np.ones(len(p))]) @ H.T
    return q[:, :2] / q[:, 2:3]


# ---------------------------------------------------------------- смужки
@dataclass
class StripCfg:
    lane_w: float = 3.75        # ширина смуги, м; типово смуга 1 — X ∈ [−W, 0), смуга 2 — X ∈ [0, W)
    y0: float = 0.0             # початок смужок від точки калібрування 1, м
    y1: float = 40.0            # кінець смужок, м
    dy: float = 0.5             # довжина смужки, м
    occ_thr: float = 0.3        # смужка зайнята, якщо маска покриває більше цієї частки її пікселів
    close_s: float = 0.16       # провали в часі, коротші за це, заповнюються («мигання» маски), с
    open_s: float = 0.08        # сплески в часі, коротші за це, прибираються (пошкоджені кадри), с
    close_m: float = 1.0        # «дірки» вздовж дороги, коротші за це, заповнюються, м
    zone: Tuple[float, float] = (8.0, 14.0)   # зона 6 м для способів 1, 2, 9 і порогового методу, м
    y_mid: float = 11.0         # лінія підрахунку (середина зони), м
    v_max: float = 100.0        # фізична межа швидкості, км/год
    min_span_m: float = 3.0     # мінімальний шлях ближнього краю для оцінки швидкості, м
    min_pts: int = 4            # мінімум кадрів у треку краю
    lanes: Tuple[int, ...] = (1, 2)     # номери смуг, що аналізуються (підписи в результатах)
    lane_x0: Optional[float] = None     # X лівої межі смуги 1, м; None — −lane_w (смуги 1 і 2 по боках X = 0)

    @property
    def n_lanes(self) -> int:
        return len(self.lanes)

    def lane_x(self, i: int) -> Tuple[float, float]:
        """Поперечні межі [X0, X1) i-ї з аналізованих смуг (i = 0 … n_lanes − 1), м."""
        x0 = (-self.lane_w if self.lane_x0 is None else self.lane_x0) + (self.lanes[i] - 1) * self.lane_w
        return x0, x0 + self.lane_w

    @property
    def x_span(self) -> Tuple[float, float]:
        """Поперечні межі всіх аналізованих смуг разом (для лінії підрахунку), м."""
        xs = [self.lane_x(i) for i in range(self.n_lanes)]
        return min(a for a, _ in xs), max(b for _, b in xs)

    @property
    def K(self) -> int:
        return int(round((self.y1 - self.y0) / self.dy))

    def k_of(self, y: float) -> int:
        return int(np.clip(np.floor((y - self.y0) / self.dy), 0, self.K))

    def y_of(self, k) -> np.ndarray:
        return self.y0 + (np.asarray(k) + 0.5) * self.dy


def strip_index(H: np.ndarray, roi_mask: np.ndarray, cfg: StripCfg):
    """Для пікселів ROI: (лінійні індекси пікселів, номер смужки i·K + k, де i — порядковий номер смуги серед
    аналізованих, кількість пікселів у смужках)."""
    w = roi_mask.shape[1]
    ys, xs = np.nonzero(roi_mask)
    XY = to_world(H, np.column_stack([xs, ys]))
    X, Y = XY[:, 0], XY[:, 1]
    lane = np.full(len(X), -1)
    for i in range(cfg.n_lanes):
        x0, x1 = cfg.lane_x(i)
        lane[(X >= x0) & (X < x1)] = i
    k = np.floor((Y - cfg.y0) / cfg.dy).astype(int)
    ok = (lane >= 0) & (k >= 0) & (k < cfg.K)
    lab = lane[ok] * cfg.K + k[ok]
    flat = ys[ok] * w + xs[ok]
    counts = np.bincount(lab, minlength=cfg.n_lanes * cfg.K).astype(float)
    return flat, lab, counts


def strip_occupancy(mask: np.ndarray, flat: np.ndarray, lab: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """TLCR кожної смужки: частка її пікселів, зайнятих масками авто."""
    m = mask.ravel()[flat].astype(float)
    return np.bincount(lab, weights=m, minlength=len(counts)) / np.maximum(counts, 1)


def lane_view(occ: np.ndarray, lane: int, cfg: StripCfg) -> np.ndarray:
    """Матриця [кадри × смужки] для однієї смуги руху."""
    return occ[:, lane * cfg.K:(lane + 1) * cfg.K]


# ---------------------------------------------------------------- очищення
def _morph(B: np.ndarray, n: int, axis: int, op: str) -> np.ndarray:
    """Морфологічне закриття/відкриття вздовж однієї осі з дзеркальним доповненням країв."""
    if n <= 0:
        return B
    shape = [1, 1]; shape[axis] = n + 1
    pad = [(0, 0), (0, 0)]; pad[axis] = (n + 1, n + 1)
    P = np.pad(B, pad, mode='edge')
    f = ndimage.binary_closing if op == 'close' else ndimage.binary_opening
    P = f(P, structure=np.ones(shape, bool))
    sl = [slice(None), slice(None)]; sl[axis] = slice(n + 1, -(n + 1))
    return P[tuple(sl)]


def binarize_clean(O: np.ndarray, fps: float, cfg: StripCfg) -> np.ndarray:
    """Частки → зайнято/вільно; заповнення коротких провалів і прибирання коротких сплесків."""
    B = O > cfg.occ_thr
    B = _morph(B, int(round(cfg.close_m / cfg.dy)), 1, 'close')
    B = _morph(B, int(round(cfg.close_s * fps)), 0, 'close')
    B = _morph(B, int(round(cfg.open_s * fps)), 0, 'open')
    return B


def drop_bad_frames(O: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Кадри, на яких зайнятість різко змінюється одночасно на більшості смужок (пошкоджений кадр),
    замінюються попереднім кадром."""
    if len(O) < 3:
        return O
    B = O > 0.3
    ch = (B[1:-1] != B[:-2]) & (B[1:-1] != B[2:])           # смужка «стрибнула» на один кадр
    bad = np.r_[False, ch.mean(1) > thr, False]
    O = O.copy()
    for i in np.nonzero(bad)[0]:
        O[i] = O[i - 1]
    return O


# ---------------------------------------------------------------- ближній край
def near_edges(B: np.ndarray) -> np.ndarray:
    """Ближні краї: смужка зайнята, а сусідня ближча до камери — вільна (k = 0 відкидається:
    там край може бути обрізаний межею області)."""
    E = np.zeros_like(B)
    E[:, 1:] = B[:, 1:] & ~B[:, :-1]
    return E


def estimate_direction(E: np.ndarray, fps: float, cfg: StripCfg, D: float = 15.0) -> int:
    """+1 — рух від камери (y зростає), −1 — до камери. За знаком затримки між сигналами країв двох зон."""
    s1, s2 = _edge_band(E, cfg, 4.0, 8.0), _edge_band(E, cfg, 4.0 + D, 8.0)
    s1, s2 = s1 - s1.mean(), s2 - s2.mean()
    L = np.arange(max(1, int(D / (cfg.v_max / 3.6) * fps)), int(D / 1.0 * fps))
    L = L[L < len(s1) - 10]
    def best(a, b):
        return max(np.dot(a[:-l], b[l:]) / (len(a) - l) for l in L) if len(L) else 0
    return 1 if best(s1, s2) >= best(s2, s1) else -1


def link_edges(E: np.ndarray, t: np.ndarray, direction: int, cfg: StripCfg,
               max_gap_s: float = 0.3, tol_m: float = 0.75) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Зв'язування ближніх країв між кадрами в треки (1D-трекінг): прогноз за поточною швидкістю треку,
    найближчий край у вікні допуску. Повертає список (час, y) для кожного треку."""
    vmax = cfg.v_max / 3.6
    ys_all = [cfg.y_of(np.nonzero(E[i])[0]) for i in range(len(E))]
    tracks: List[Dict] = []
    active: List[int] = []
    dtf = float(np.median(np.diff(t))) if len(t) > 1 else 0.04
    gap = max(max_gap_s, 2.5 * dtf)                      # допустимий пропуск: 0,3 с або 2 кадри
    for i, ys in enumerate(ys_all):
        ti = t[i]
        active = [a for a in active if ti - tracks[a]['t'][-1] <= gap]
        pairs = []
        for a in active:
            tr = tracks[a]; dt = ti - tr['t'][-1]; y_last = tr['y'][-1]
            if len(tr['t']) >= 3:
                tt, yy = np.array(tr['t'][-8:]), np.array(tr['y'][-8:])
                v_est = np.polyfit(tt - tt[-1], yy, 1)[0] if tt[-1] > tt[0] else 0.0
                if direction * v_est < 0: v_est = 0.0
                pred = y_last + v_est * dt
                g = tol_m + 0.5 * abs(v_est) * dt
                lo, hi = pred - g, pred + g
            else:
                pred = y_last
                lo, hi = (y_last - tol_m, y_last + vmax * dt + tol_m) if direction > 0 else (y_last - vmax * dt - tol_m, y_last + tol_m)
            for j, y in enumerate(ys):
                if lo <= y <= hi:
                    pairs.append((abs(y - pred), a, j))
        used_a, used_j = set(), set()
        for _, a, j in sorted(pairs):
            if a in used_a or j in used_j: continue
            used_a.add(a); used_j.add(j)
            tracks[a]['t'].append(ti); tracks[a]['y'].append(ys[j])
        for j, y in enumerate(ys):
            if j not in used_j:
                tracks.append({'t': [ti], 'y': [y]}); active.append(len(tracks) - 1)
    return [(np.array(tr['t']), np.array(tr['y'])) for tr in tracks]


def stitch_tracks(tracks: List[Tuple[np.ndarray, np.ndarray]], direction: int, cfg: StripCfg,
                  max_pause_s: float = 60.0, tol_m: float = 1.0, creep_ms: float = 0.1, v_stop_ms: float = 2.0,
                  end_s: float = 1.5) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Допуск зупинки: у щільному заторі ближній край авто, що стоїть, зникає (позаду впритул стоїть наступне авто,
    і на кадрі асфальту між ними не видно), а коли рух відновлюється — з'являється знову майже на тому самому місці.
    Трек A продовжується треком B, якщо: A — справжній проїзд (≥ cfg.min_span_m), що закінчився на малій
    швидкості (< v_stop_ms) не біля краю ділянки; B почався пізніше, не більше ніж через max_pause_s, у межах
    [−tol_m; tol_m + creep_ms · пауза] від кінця A за напрямком руху, і рушає з місця (на початку повільніше
    за 2 · v_stop_ms); за час паузи жоден інший край не проходив через це місце (інакше авто вже поїхало)."""
    T = sorted([(np.asarray(tt), np.asarray(yy)) for tt, yy in tracks if len(tt)], key=lambda r: r[0][0])
    n = len(T)

    def speed(tt, yy, at_end):
        m = tt >= tt[-1] - end_s if at_end else tt <= tt[0] + end_s
        return np.polyfit(tt[m] - tt[m][0], yy[m], 1)[0] if m.sum() >= 3 and tt[m][-1] > tt[m][0] else 0.0

    cand = []
    for a, (ta, ya) in enumerate(T):
        y_end = ya[-1]
        if (ya.max() - ya.min() < cfg.min_span_m or abs(speed(ta, ya, True)) >= v_stop_ms
                or not (cfg.y0 + 1.0 < y_end < cfg.y1 - 1.0)):
            continue
        for b, (tb, yb) in enumerate(T):
            pause = tb[0] - ta[-1]
            if b == a or pause <= 0 or pause > max_pause_s or abs(speed(tb, yb, False)) >= 2 * v_stop_ms:
                continue
            dy = direction * (yb[0] - y_end)
            if not (-tol_m <= dy <= tol_m + creep_ms * pause):
                continue
            lo, hi = min(y_end, yb[0]) - tol_m, max(y_end, yb[0]) + tol_m
            blocked = any(np.any((tc > ta[-1]) & (tc < tb[0]) & (yc >= lo) & (yc <= hi))
                          for c, (tc, yc) in enumerate(T) if c not in (a, b))
            if not blocked:
                cand.append((pause, abs(dy), a, b))
    nxt, used_a, used_b = {}, set(), set()
    for _, _, a, b in sorted(cand):                    # найкоротша пауза — першою
        if a in used_a or b in used_b:
            continue
        nxt[a] = b; used_a.add(a); used_b.add(b)
    out = []
    for a in range(n):
        if a in used_b:
            continue
        parts, cur = [T[a]], a
        while cur in nxt:
            cur = nxt[cur]; parts.append(T[cur])
        out.append((np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])))
    return out


def edge_vehicles(tracks, direction: int, cfg: StripCfg, E: Optional[np.ndarray] = None, t: Optional[np.ndarray] = None,
                  ev_win_s: float = 0.3, ev_tol_m: float = 1.0, actual_time: bool = False) -> pd.DataFrame:
    """Для кожного треку ближнього краю: швидкість (нахил Тейла–Сена), момент перетину лінії y_mid.

    Якщо передано ближні краї E і час кадрів t, трек, що сам не покриває лінію y_mid (у вільному русі біля камери
    маска швидкого авто може зникати через кадр, і трек краю рветься на уривки), все одно вважається таким, що
    перетнув лінію, коли біля лінії є спостережений ближній край на продовженні його прямої: у межах ev_win_s
    (= допустимому пропуску зв'язування, 0,3 с) від моменту перетину і ev_tol_m (= допуску зшивання, 1 м)."""
    rows = [{k: v for k, v in r.items() if k not in ('tt', 'yy')}
            for r in accept_tracks(tracks, direction, cfg, E, t, ev_win_s, ev_tol_m, actual_time)]
    return pd.DataFrame(rows, columns=['t0', 't1', 't_mid', 'v_kmh', 'span_m', 'n'])


def accept_tracks(tracks, direction: int, cfg: StripCfg, E: Optional[np.ndarray] = None,
                  t: Optional[np.ndarray] = None, ev_win_s: float = 0.3, ev_tol_m: float = 1.0,
                  actual_time: bool = False, stopped_fallback: bool = True) -> List[dict]:
    """Відбір треків ближнього краю й параметри кожного ТЗ (спільне для edge_vehicles, програми й статистики).

    Авто, що довго стоїть у зоні аналізу, а потім від'їжджає: більшість точок його треку лежить на одній відстані,
    тож нахил Тейла–Сена (медіана попарних нахилів) ≈ 0 і трек раніше відкидався. Якщо такий трек усе ж пройшов
    у напрямку руху щонайменше min_span_m, швидкість береться як середня за весь трек (шлях / час) — так само,
    як ручна швидкість проїзду відрізка разом із зупинкою (stopped_fallback=False вимикає це правило).

    actual_time=True — момент зарахування = фактичний перетин треком лінії y_mid (інакше — за прямою Тейла–Сена);
    E, t задано — перетин треку, розірваного біля лінії, підтверджується ближніми краями на продовженні прямої."""
    if E is not None:
        fi, ki = np.nonzero(E)
        ET, EY = t[fi], cfg.y_of(ki)
    out = []
    for tt, yy in tracks:
        if len(tt) < cfg.min_pts or (yy.max() - yy.min()) < cfg.min_span_m:
            continue
        slope, icpt, _, _ = theilslopes(yy, tt - tt[0])
        if direction * slope <= 0:
            if not stopped_fallback:                      # без правила для авто, що стояло (порівняння варіантів)
                continue
            net = yy[-1] - yy[0]
            if direction * net < cfg.min_span_m or tt[-1] <= tt[0]:
                continue
            slope = net / (tt[-1] - tt[0])                # середня швидкість треку разом із зупинкою
            icpt = yy[0]
        if abs(slope) * 3.6 > 1.2 * cfg.v_max:
            continue
        t_mid = tt[0] + (cfg.y_mid - icpt) / slope
        crosses = (yy.min() - cfg.dy <= cfg.y_mid <= yy.max() + cfg.dy)
        if not crosses and E is not None and tt[0] - 2.0 <= t_mid <= tt[-1] + 2.0:
            m = np.abs(ET - t_mid) <= ev_win_s
            pred = cfg.y_mid + slope * (ET[m] - t_mid)
            crosses = bool(((np.abs(EY[m] - pred) <= ev_tol_m)
                            & (np.abs(EY[m] - cfg.y_mid) <= abs(slope) * ev_win_s + ev_tol_m)).any())
        if actual_time:                               # фактичний момент, коли край проходить лінію (а не пряма:
            yd = np.maximum.accumulate(direction * yy)   # у заторі з зупинками пряма зсуває момент на секунди)
            y = direction * cfg.y_mid
            if yd[0] <= y <= yd[-1]:
                i = int(np.argmax(yd >= y))
                t_mid = float(tt[i]) if i == 0 or yd[i] == yd[i - 1] else \
                    float(tt[i - 1] + (y - yd[i - 1]) / (yd[i] - yd[i - 1]) * (tt[i] - tt[i - 1]))
        out.append({'tt': tt, 'yy': yy, 't0': tt[0], 't1': tt[-1], 't_mid': t_mid if crosses else np.nan,
                    'v_kmh': abs(slope) * 3.6, 'span_m': yy.max() - yy.min(), 'n': len(tt)})
    return out


def flag_anomalies(V: pd.DataFrame, alpha: float = 2.5, v_floor: float = 30.0, nb: int = 5) -> np.ndarray:
    """Аномалія: швидкість машини > alpha × медіани швидкостей сусідніх (за часом) машин смуги і > v_floor."""
    if len(V) == 0:
        return np.zeros(0, bool)
    order = np.argsort(V.t0.to_numpy()); v = V.v_kmh.to_numpy()[order]
    med = np.array([np.median(np.r_[v[max(0, i - nb):i], v[i + 1:i + 1 + nb]]) if len(v) > 1 else v[i]
                    for i in range(len(v))])
    out = np.zeros(len(v), bool); out[order] = (v > alpha * med) & (v > v_floor)
    return out


# ---------------------------------------------------------------- спосіб 5: кореляція ближніх країв
def _edge_band(E: np.ndarray, cfg: StripCfg, y_start: float, width: float) -> np.ndarray:
    k0, k1 = cfg.k_of(y_start), cfg.k_of(y_start + width)
    return E[:, k0:k1].sum(1).astype(float)


def method_corr(E: np.ndarray, t: np.ndarray, fps: float, cfg: StripCfg, direction: int, edges_w: np.ndarray,
                D: float = 18.0, y_start: float = 2.0, band: float = 8.0, v_min: float = 2.0,
                smooth_s: float = 0.12, min_corr: float = 0.3) -> pd.DataFrame:
    """Затримка між сигналами ближніх країв у двох зонах (ширина band, відстань між початками D) у кожному вікні.
    Діапазон затримок обмежений фізично: від D/v_max до D/v_min (але не більше половини вікна)."""
    s1 = _edge_band(E, cfg, y_start, band); s2 = _edge_band(E, cfg, y_start + D, band)
    sg = smooth_s * fps
    if sg >= 0.5:
        s1 = ndimage.gaussian_filter1d(s1, sg); s2 = ndimage.gaussian_filter1d(s2, sg)
    if direction < 0: s1, s2 = s2, s1
    rows = []
    for a, b in zip(edges_w[:-1], edges_w[1:]):
        w = (t >= a) & (t < b); x, y = s1[w], s2[w]; n = len(x)
        lmin = max(1, int(math.floor(D / (cfg.v_max / 3.6) * fps)))
        lmax = min(int(math.ceil(D / (v_min / 3.6) * fps)), n // 2)
        if lmax <= lmin + 1 or x.std() < 1e-6 or y.std() < 1e-6:
            rows.append({'t': a, 'v': np.nan, 'corr': np.nan}); continue
        L = np.arange(lmin, lmax + 1)
        cc = np.array([np.corrcoef(x[:-l], y[l:])[0, 1] for l in L])
        cc = np.nan_to_num(cc, nan=-1)
        i = int(np.argmax(cc)); lag = float(L[i])
        if 0 < i < len(cc) - 1:
            den = cc[i - 1] - 2 * cc[i] + cc[i + 1]
            if den < 0: lag += 0.5 * (cc[i - 1] - cc[i + 1]) / den
        ok = cc[i] >= min_corr and 0 < i < len(cc) - 1     # максимум не на межі діапазону
        rows.append({'t': a, 'v': D / (lag / fps) * 3.6 if ok else np.nan, 'corr': cc[i]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- способи 1, 2: імпульси в зоні 6 м
def zone_pulses(B: np.ndarray, t: np.ndarray, fps: float, cfg: StripCfg, L_veh: float = 4.5) -> pd.DataFrame:
    """Лінійна зайнятість зони (частка зайнятих смужок) → імпульси; для кожного:
    v1 = (L_зони + L_авто)/τ,  v2 = L_зони/(τ − A),  L_ef = A·v2 (ефективна довжина маски)."""
    k0, k1 = cfg.k_of(cfg.zone[0]), cfg.k_of(cfg.zone[1]); Lz = (k1 - k0) * cfg.dy
    lin = B[:, k0:k1].mean(1)
    on = lin > 0
    d = np.diff(np.r_[0, on.astype(int), 0]); st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    rows = []
    for s, e in zip(st, en):
        if s == 0 or e >= len(lin): continue          # імпульс обрізаний межею запису
        tau = (e - s) / fps; A = lin[s:e].sum() / fps
        v1 = (Lz + L_veh) / tau * 3.6
        v2 = Lz / (tau - A) * 3.6 if tau - A > 0.5 / fps else np.nan
        rows.append({'t': t[s], 'tau': tau, 'A': A, 'v1': v1, 'v2': v2,
                     'L_ef': A * v2 / 3.6 if np.isfinite(v2) else np.nan, 'peak': lin[s:e].max()})
    return pd.DataFrame(rows, columns=['t', 'tau', 'A', 'v1', 'v2', 'L_ef', 'peak'])


def zone_linear_occ(B: np.ndarray, cfg: StripCfg) -> np.ndarray:
    k0, k1 = cfg.k_of(cfg.zone[0]), cfg.k_of(cfg.zone[1])
    return B[:, k0:k1].mean(1)


def zone_tlcr(O: np.ndarray, cfg: StripCfg) -> np.ndarray:
    """TLCR зони 6 м (частка пікселів, як у базовому пороговому методі) — середнє часток смужок зони."""
    k0, k1 = cfg.k_of(cfg.zone[0]), cfg.k_of(cfg.zone[1])
    return O[:, k0:k1].mean(1)


# ---------------------------------------------------------------- еталон за треками
def reference_tracks(tracks: pd.DataFrame, H: np.ndarray, cfg: StripCfg, min_pts: int = 8,
                     min_span: float = 5.0) -> pd.DataFrame:
    """Треки (t, id, x, y — нижня середина рамки) → для кожного авто: смуга, швидкість (нахил Тейла–Сена
    координати y уздовж дороги), момент перетину лінії y_mid."""
    XY = to_world(H, tracks[['x', 'y']].to_numpy())
    d = tracks.assign(X=XY[:, 0], Y=XY[:, 1])
    d = d[(d.Y >= cfg.y0) & (d.Y <= cfg.y1)]
    rows = []
    for tid, g in d.groupby('id'):
        if len(g) < min_pts or g.Y.max() - g.Y.min() < min_span: continue
        X = g.X.median()
        lane = 0 if -cfg.lane_w <= X < 0 else (1 if 0 <= X < cfg.lane_w else -1)
        if lane < 0: continue
        tt = g.t.to_numpy(); slope, icpt, _, _ = theilslopes(g.Y.to_numpy(), tt - tt[0])
        if slope == 0: continue
        crosses = g.Y.min() <= cfg.y_mid <= g.Y.max()
        rows.append({'id': tid, 'lane': lane, 'v_kmh': abs(slope) * 3.6, 'dir': int(np.sign(slope)),
                     't_mid': tt[0] + (cfg.y_mid - icpt) / slope if crosses else np.nan,
                     't0': tt[0], 't1': tt[-1]})
    return pd.DataFrame(rows, columns=['id', 'lane', 'v_kmh', 'dir', 't_mid', 't0', 't1'])


def match_events(ref_t: np.ndarray, est_t: np.ndarray, tol: float) -> List[Tuple[int, int]]:
    """Жадібне зіставлення моментів (у межах ±tol): пари (індекс еталона, індекс оцінки)."""
    pairs = sorted((abs(r - e), i, j) for i, r in enumerate(ref_t) for j, e in enumerate(est_t) if abs(r - e) <= tol)
    ui, uj, out = set(), set(), []
    for _, i, j in pairs:
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); out.append((i, j))
    return out


def subsample_idx(t: np.ndarray, fps_dst: float) -> np.ndarray:
    grid = np.arange(t[0], t[-1], 1.0 / fps_dst)
    return np.unique(np.clip(np.searchsorted(t, grid), 0, len(t) - 1))


def count_threshold(x: np.ndarray, t: np.ndarray, k: float) -> np.ndarray:
    """Базовий пороговий метод: моменти перетину порога k знизу вгору (одне перетинання — одне авто)."""
    up = np.nonzero((x[1:] > k) & (x[:-1] <= k))[0] + 1
    return t[up]


def pulse_bounds(x: np.ndarray, k: float) -> Tuple[np.ndarray, np.ndarray]:
    """Імпульси порогового методу: індекси початку (перетин k знизу вгору) і кінця (перший кадр нижче k).
    Кінець імпульсу — задній край авто виходить із зони; цей момент зіставляється з еталоном."""
    b = x > k
    up = np.nonzero(b[1:] & ~b[:-1])[0] + 1
    dn = np.nonzero(~b[1:] & b[:-1])[0] + 1
    end = np.array([dn[dn > u][0] if (dn > u).any() else len(x) - 1 for u in up], int)
    return up, end