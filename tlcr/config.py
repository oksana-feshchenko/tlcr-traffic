"""Конфігурація камери: область аналізу, калібрування, смуги руху, лінія підрахунку, параметри методу.

Обов'язкові поля: «roi» (область аналізу, пікселі), «lane_w» (ширина смуги, м) і калібрування одним зі способів:
  • «cal_img» + «dash_period» + «n_periods» (+ необов'язково «dash_img») — 4 кути прямокутника на дорожній розмітці
    шириною в одну смугу і довжиною n_periods · dash_period та проміжні штрихи (як configs/cam18.json);
  • «points» — довільні пари [x_пікс, y_пікс, X_м, Y_м] (не менше 4), де Y — відстань уздовж дороги, X — поперек.
Необов'язкові поля:
  «frame_size» [ширина, висота] — кадр, на якому задано точки (інший розмір — точки масштабуються);
  «lanes» — номери смуг, які аналізувати (список, напр. [2, 3, 4]) або їх кількість (N → 1…N); типово [1, 2];
  «lane_x0» — поперечна координата X лівої межі смуги 1, м; смуга n займає X ∈ [lane_x0 + (n−1)·lane_w,
             lane_x0 + n·lane_w); типово −lane_w (смуги 1 і 2 по обидва боки лінії калібрування X = 0);
  «y_mid» — лінія підрахунку, м; «direction» — +1/−1, рух у бік зростання/спадання Y;
  «params» — параметри методу (поля StripCfg із PARAM_KEYS): пороги й допуски без зміни коду.
"""
import json
import os

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs')

# параметри методу, які можна змінити в розділі «params» (див. strips.StripCfg)
PARAM_KEYS = ('y0', 'y1', 'dy', 'occ_thr', 'close_s', 'open_s', 'close_m', 'zone', 'v_max', 'min_span_m', 'min_pts')


def lane_numbers(cfg: dict) -> list:
    """Номери смуг, які аналізуються (так вони підписані в результатах)."""
    lanes = cfg.get('lanes', [1, 2])
    return list(range(1, int(lanes) + 1)) if isinstance(lanes, (int, float)) else [int(n) for n in lanes]


def validate_camera(cfg: dict) -> dict:
    """Перевірка полів конфігурації; ValueError з поясненням, чого бракує."""
    if not isinstance(cfg, dict):
        raise ValueError("Конфігурація камери має бути об'єктом JSON")
    missing = [k for k in ('roi', 'lane_w') if k not in cfg]
    if 'points' not in cfg:
        missing += [k for k in ('cal_img', 'dash_period', 'n_periods') if k not in cfg]
    if missing:
        raise ValueError('У конфігурації камери немає полів: ' + ', '.join(f'«{k}»' for k in missing))
    if 'points' in cfg and (len(cfg['points']) < 4 or any(len(p) != 4 for p in cfg['points'])):
        raise ValueError('«points»: потрібно щонайменше 4 точки виду [x_пікс, y_пікс, X_м, Y_м]')
    try:
        lanes = lane_numbers(cfg)
    except (TypeError, ValueError):
        lanes = []
    if not lanes or min(lanes) < 1 or len(set(lanes)) != len(lanes):
        raise ValueError('«lanes»: потрібні різні цілі номери смуг від 1 (або кількість смуг)')
    unknown = [k for k in cfg.get('params', {}) if k not in PARAM_KEYS]
    if unknown:
        raise ValueError(f'«params»: невідомі параметри {", ".join(unknown)}; допустимі: {", ".join(PARAM_KEYS)}')
    return cfg


def list_cameras() -> list:
    """Назви конфігурацій у папці configs/ (без .json)."""
    return sorted(os.path.splitext(f)[0] for f in os.listdir(CONFIG_DIR) if f.endswith('.json'))


def load_camera(path_or_name: str = 'cam18') -> dict:
    """Конфігурація з файлу JSON: шлях до файлу або назва з папки configs/ (без .json)."""
    path = path_or_name if os.path.isfile(path_or_name) else os.path.join(CONFIG_DIR, path_or_name + '.json')
    with open(path, encoding='utf-8') as f:
        cfg = json.load(f)
    return validate_camera(cfg)


CAM18 = load_camera('cam18')
