"""
app.py — вебінтерфейс демонстрації (Gradio).

Запуск локально:        python app.py            → відкриється http://127.0.0.1:7860
Запуск у Google Colab:  python app.py --share    → з'явиться публічне посилання *.gradio.live
Як клієнт REST API:     python app.py --api-url http://127.0.0.1:8000
                        → «Обробити» надсилає відео в API (uvicorn api.main:app) і показує результат
"""
import argparse
import json
import os
import tempfile
import time

import gradio as gr
import pandas as pd

from tlcr.config import CAM18, list_cameras, load_camera, validate_camera
from tlcr.geometry import build_geometry, draw_strips
from tlcr.pipeline import run
from tlcr.segmentation import YoloSegmenter
from tlcr.video import first_frame
from tlcr import forecast_view as fv
from tlcr import risk as rk
from tlcr.video import video_start_time

GEOM_DEFAULT = json.dumps(CAM18, ensure_ascii=False, indent=1)
API_URL = os.getenv('TLCR_API_URL') or None    # задається --api-url; None — обробка локально

try:                                    # дані прогнозу (модуль 02); без них вкладка покаже підказку
    FC = fv.load()
    FC_DAYS = [(FC.day_label(d), d) for d in FC.days]
    FC_DEFAULT = '2020-02-04' if '2020-02-04' in FC.days else FC.days[0]
except Exception as _e:
    FC, FC_DAYS, FC_DEFAULT, FC_ERR = None, [], None, str(_e)


def _geom(text):
    try:
        return validate_camera(json.loads(text))
    except Exception as e:
        raise gr.Error(f'Помилка в конфігурації камери: {e}')


def pick_camera(name):
    """Вибір конфігурації з configs/ — її JSON у поле редагування."""
    return json.dumps(load_camera(name), ensure_ascii=False, indent=1)


def _video(video, vfile):
    """Шлях до відео: файл без перегляду (будь-який формат, напр. AVI NGSIM) має перевагу над полем «Відео з камери»."""
    path = vfile or video
    if not path:
        raise gr.Error('Спочатку завантажте відео.')
    return path


def show_strips(video, vfile, geom_text):
    video = _video(video, vfile)
    f = first_frame(video)
    g = build_geometry(_geom(geom_text), f.shape)
    img = draw_strips(f, g)[:, :, ::-1]
    lanes = ', '.join(map(str, g.cfg.lanes))
    return img, (f'Відхилення точок калібрування: до {g.calib_err_m.max():.2f} м. '
                 f'Смуги {lanes}: по {g.cfg.K} смужок завдовжки {g.cfg.dy} м.')


def _png_fig(path):
    """Графік, отриманий з API як PNG, — у фігуру matplotlib для gr.Plot."""
    import matplotlib.pyplot as plt
    img = plt.imread(path)
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(w / 150, h / 150), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis('off')
    return fig


def _result_head(S, duration_s, info):
    tot = S.iloc[-1]
    v = tot['Медіанна швидкість, км/год']
    v = '—' if v is None or pd.isna(v) else v       # немає авто — немає швидкості
    return (f"### Результат\n"
            f"**{int(tot['Авто (ближній край)'])} авто** за {duration_s:.0f} с · "
            f"**{int(tot['Інтенсивність, авто/год'])} авто/год** · "
            f"медіанна швидкість **{v} км/год**\n\n{info}")


def _risk(S, duration_s, strip_occ_mean, video_name):
    """Висновок про ризик затору за підсумком відео (рядок «разом»)."""
    tot = S.iloc[-1]
    v = tot['Медіанна швидкість, км/год']
    v = float(v) if v is not None and not pd.isna(v) else float('nan')
    return rk.assess_video(video_start_time(video_name), strip_occ_mean, v, int(tot['Авто (ближній край)']), duration_s)


def process_api(video, fps, model, imgsz, max_sec, k1, k2, geom_text, progress):
    """Обробка через REST API: завантаження відео, опитування стану задачі, отримання результату й файлів."""
    import requests
    base = API_URL.rstrip('/')
    data = {'fps': fps, 'model': model, 'imgsz': imgsz, 'max_seconds': float(max_sec or 0), 'k1': k1, 'k2': k2}
    if json.loads(geom_text) != CAM18:          # власне калібрування передаємо, стандартне — ні
        data['geom'] = geom_text
    progress(0.0, desc='Надсилання відео в API')
    try:
        with open(video, 'rb') as f:
            r = requests.post(f'{base}/api/v1/videos', data=data,
                              files={'video': (os.path.basename(video), f)}, timeout=600)
    except requests.RequestException as e:
        raise gr.Error(f'API {base} недоступний: {e}')
    if r.status_code != 202:
        raise gr.Error(f'API відхилив відео ({r.status_code}): {r.text}')
    job_id = r.json()['job_id']
    while True:
        st = requests.get(f'{base}/api/v1/jobs/{job_id}', timeout=30).json()
        if st['status'] == 'done':
            break
        if st['status'] == 'failed':
            raise gr.Error(f"Помилка обробки в API: {st['error']}")
        progress(st['progress'], desc=st['stage'] or st['status'])
        time.sleep(1)
    res = requests.get(f'{base}/api/v1/jobs/{job_id}/result', timeout=60).json()
    out = os.path.join(tempfile.gettempdir(), 'tlcr-api', job_id)
    os.makedirs(out, exist_ok=True)
    paths = {}
    for fl in res['files']:
        p = os.path.join(out, fl['name'])
        with requests.get(base + fl['url'], stream=True, timeout=600) as d:
            d.raise_for_status()
            with open(p, 'wb') as f:
                for chunk in d.iter_content(1 << 20):
                    f.write(chunk)
        paths[fl['name']] = p
    S = pd.DataFrame(res['summary'])
    S['Смуга'] = S['Смуга'].astype(str)
    figs = {k: _png_fig(paths[f'fig_{k}.png']) if f'fig_{k}.png' in paths else None
            for k in ('speed', 'counts', 'spacetime', 'tlcr')}
    head = _result_head(S, res['duration_s'] or 0, res['info'] + f' Задача API: `{job_id}`.')
    risk_md, risk_fig = _risk(S, res['duration_s'] or 60, res.get('strip_occ_mean'), os.path.basename(video))
    return (paths.get('result.mp4'), head, risk_md, risk_fig, S, figs['speed'], figs['counts'], figs['spacetime'],
            figs['tlcr'], paths.get('vehicles.csv'))


def process(video, vfile, fps, model, imgsz, max_sec, k1, k2, geom_text, progress=gr.Progress()):
    video = _video(video, vfile)
    _geom(geom_text)                         # перевірка JSON до будь-якої обробки
    if API_URL:
        return process_api(video, fps, model, imgsz, max_sec, k1, k2, geom_text, progress)
    key_imgsz = f'{model}:{imgsz}'           # ключ кешу: інша модель або розмір — нова сегментація

    def cb(frac, msg):
        progress(frac, desc=msg)

    os.makedirs('results', exist_ok=True)

    class LazySeg:                      # модель вантажиться лише тоді, коли сегментація справді потрібна
        m = None
        def __call__(self, fr):
            if self.m is None:
                cb(0.0, 'Завантаження моделі ' + model)
                self.m = YoloSegmenter(weights=model + '.pt', imgsz=int(imgsz))
            return self.m(fr)

    R = run(video, _geom(geom_text), proc_fps=float(fps), imgsz=key_imgsz,
               k_thr=(float(k1), float(k2)), max_seconds=float(max_sec) if max_sec else None,
               segmenter=LazySeg(), progress=cb)
    S = R.summary.copy()
    S['Смуга'] = S['Смуга'].astype(str)
    head = _result_head(S, R.summary.attrs['duration_s'], R.info)
    risk_md, risk_fig = _risk(S, R.summary.attrs['duration_s'], R.strip_occ_mean, os.path.basename(video))
    return (R.video, head, risk_md, risk_fig, S, R.figs['speed'], R.figs['counts'], R.figs['spacetime'],
            R.figs['tlcr'], R.csv)


def show_forecast(day, H, thr):
    if FC is None:
        raise gr.Error('Немає даних прогнозу в data/forecast/: ' + FC_ERR)
    H, thr = int(H), float(thr)
    ev = fv.event_summary(FC, H, 'p_B', thr)
    return fv.fig_day(FC, day, H, thr), fv.metrics_table(FC, H), ev


with gr.Blocks(title='TLCR: швидкість та інтенсивність за відео') as demo:
    gr.Markdown('## Визначення параметрів транспортного потоку на основі часово-просторової метрики TLCR\n'
                'Відео → маски YOLO11-seg → TLCR смужок по 0,5 м → треки ближнього краю → '
                'швидкість кожного авто, кількість, інтенсивність. Без відстеження об\'єктів.')
    with gr.Tab('Аналіз відео'):
        with gr.Row():
            with gr.Column(scale=1):
                vin = gr.Video(label='Відео з камери', sources=['upload'])
                vfile = gr.File(label='Або файл відео, який браузер не показує (AVI NGSIM тощо) — без перегляду',
                                file_types=['.avi', '.mp4', '.mov', '.mkv', '.webm', '.m4v'], type='filepath')
                with gr.Row():
                    fps = gr.Dropdown([2, 5, 10, 25], value=5, label='Кадрів/с для обробки')
                    max_sec = gr.Number(value=60, label='Обробити перші N секунд (0 — усе)')
                with gr.Accordion('Додаткові параметри', open=False):
                    with gr.Row():
                        model = gr.Dropdown(['yolo11s-seg', 'yolo11n-seg'], value='yolo11s-seg',
                                            label='Модель (n — швидша на процесорі)')
                        imgsz = gr.Dropdown([640, 960], value=960, label='Розмір входу YOLO')
                    with gr.Row():
                        k1 = gr.Slider(0.05, 0.6, value=0.47, step=0.01,
                                       label='Поріг порогового методу, перша смуга')
                        k2 = gr.Slider(0.05, 0.6, value=0.25, step=0.01,
                                       label='Поріг порогового методу, друга й наступні смуги')
                with gr.Accordion('Конфігурація камери: калібрування, смуги, параметри методу', open=False):
                    cam = gr.Dropdown(list_cameras(), value='cam18', label='Конфігурація з папки configs/')
                    geom = gr.Code(GEOM_DEFAULT, language='json',
                                   label='JSON конфігурації (можна змінити: «lanes» — які смуги аналізувати, '
                                         '«params» — пороги методу)')
                    bstr = gr.Button('Показати смужки на першому кадрі')
                    strips_img = gr.Image(label='Смужки й лінія підрахунку')
                    strips_txt = gr.Markdown()
                go = gr.Button('Обробити', variant='primary')
            with gr.Column(scale=2):
                vout = gr.Video(label='Результат: маски, треки ближнього краю, лічильники')
                head = gr.Markdown()
                table = gr.Dataframe(label='Підсумок за смугами', wrap=True)
                csv = gr.File(label='Дані по кожному авто (CSV)')
                risk_md = gr.Markdown()
                with gr.Accordion('Ризик затору: графік на тлі останніх 30 хв камери', open=False):
                    risk_plot = gr.Plot(show_label=False)
        with gr.Tabs():
            with gr.Tab('Зайнятість (TLCR)'):
                p_tlcr = gr.Plot()
            with gr.Tab('Часо-просторова діаграма'):
                p_st = gr.Plot()
            with gr.Tab('Динаміка: швидкість та інтенсивність'):
                p_speed = gr.Plot(label='Швидкість')
                p_counts = gr.Plot(label='Кількість та інтенсивність')
    with gr.Tab('Прогноз затору'):
        gr.Markdown('Ймовірність виникнення затору за динамікою TLCR_len (модуль 02). '
                    'Дані — збережені результати перевірки з виключенням одного дня (`data/forecast/`); '
                    '**результати попередні**.')
        with gr.Row():
            f_day = gr.Dropdown(FC_DAYS, value=FC_DEFAULT, label='День запису')
            f_h = gr.Radio([5, 10, 15], value=10, label='Горизонт прогнозу, хв')
            f_thr = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label='Поріг попередження')
        f_plot = gr.Plot()
        f_metrics = gr.Dataframe(label='Метрики за горизонтом', wrap=True)
        with gr.Accordion('Епізоди затору: чи було попередження (спосіб Б)', open=False):
            f_events = gr.Dataframe(show_label=False, wrap=True)
        for c in (f_day, f_h, f_thr):
            c.change(show_forecast, [f_day, f_h, f_thr], [f_plot, f_metrics, f_events])
        demo.load(show_forecast, [f_day, f_h, f_thr], [f_plot, f_metrics, f_events])
    cam.change(pick_camera, [cam], [geom])
    bstr.click(show_strips, [vin, vfile, geom], [strips_img, strips_txt])
    go.click(process, [vin, vfile, fps, model, imgsz, max_sec, k1, k2, geom],
             [vout, head, risk_md, risk_plot, table, p_speed, p_counts, p_st, p_tlcr, csv])

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--share', action='store_true', help='публічне посилання (для Colab)')
    ap.add_argument('--port', type=int, default=7860)
    ap.add_argument('--host', default=None, help='адреса сервера (0.0.0.0 — для Docker)')
    ap.add_argument('--api-url', default=API_URL,
                    help='адреса REST API (наприклад, http://127.0.0.1:8000); не задано — обробка локально')
    a = ap.parse_args()
    API_URL = a.api_url
    if API_URL:
        print('Режим клієнта REST API:', API_URL)
    demo.queue().launch(share=a.share, server_name=a.host, server_port=a.port,
                        inbrowser=not a.share and not a.host)
