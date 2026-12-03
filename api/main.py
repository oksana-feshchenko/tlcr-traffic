"""
REST API: завантаження відео, асинхронна обробка методом TLCR смужок, результати, прогноз затору.

Запуск:      uvicorn api.main:app --host 0.0.0.0 --port 8000
Документація (Swagger):  http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import logging
import os
import shutil
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Optional

import matplotlib
matplotlib.use('Agg')                       # графіки будуються у фоновому потоці без дисплея

import pandas as pd                          # noqa: E402
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Query, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse   # noqa: E402

from tlcr import __version__                 # noqa: E402
from . import schemas as sc                  # noqa: E402
from .jobs import RESULT_FILE_RE, JobStore, SegmenterFactory, Worker, new_job_id, safe_filename  # noqa: E402
from .settings import Settings               # noqa: E402

VIDEO_EXT = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v'}
CHUNK = 1 << 20

TAGS = [
    {'name': 'Відео', 'description': 'Завантаження відео та керування задачами обробки'},
    {'name': 'Результати', 'description': 'Підсумок за смугами, кожне авто, файли звіту'},
    {'name': 'Прогноз затору', 'description': 'Збережені результати ймовірнісного прогнозу (модуль 02)'},
    {'name': 'Службові', 'description': 'Стан сервісу'},
]
DESCRIPTION = """
Визначення параметрів транспортного потоку (швидкість кожного авто, кількість, інтенсивність, зайнятість)
за відео однієї камери на основі часово-просторової метрики TLCR.

**Порядок роботи:** `POST /api/v1/videos` → `GET /api/v1/jobs/{job_id}` (до статусу `done`) →
`GET /api/v1/jobs/{job_id}/result` → `GET /api/v1/jobs/{job_id}/files/{name}`.

Обробка асинхронна: задачі стають у чергу й виконуються по одній фоновим воркером (YOLO11-seg + TLCR смужок).
"""


def _records(df: pd.DataFrame) -> list:
    """DataFrame → список словників, придатний для JSON (NaN → null, типи numpy → Python)."""
    return json.loads(df.to_json(orient='records', force_ascii=False, date_format='iso'))


def _gpu_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _job_info(job: dict) -> sc.JobInfo:
    return sc.JobInfo(job_id=job['id'], status=job['status'], progress=job['progress'], stage=job['stage'],
                      error=job['error'], filename=job['filename'], params=sc.JobParams(**job['params']),
                      created_at=job['created_at'], finished_at=job['finished_at'])


@lru_cache(maxsize=1)
def _forecast_data():
    from tlcr import forecast_view as fv
    return fv.load()


def create_app(settings: Optional[Settings] = None, segmenter_factory: Optional[SegmenterFactory] = None) -> FastAPI:
    """Застосунок FastAPI. segmenter_factory(model, imgsz) → функція «кадр → маска»; у тестах замінює YOLO."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        os.makedirs(settings.jobs_dir, exist_ok=True)
        store = JobStore(settings.db_path)
        worker = Worker(store, settings, segmenter_factory)
        worker.start()
        app.state.store, app.state.worker = store, worker
        yield
        worker.stop()

    app = FastAPI(title='TLCR traffic API', version=__version__, description=DESCRIPTION, openapi_tags=TAGS,
                  lifespan=lifespan)
    app.state.settings = settings
    api = APIRouter(prefix='/api/v1')

    def store(request: Request) -> JobStore:
        return request.app.state.store

    def get_job(request: Request, job_id: str) -> dict:
        job = store(request).get(job_id)
        if job is None:
            raise HTTPException(404, f'Задачу {job_id} не знайдено')
        return job

    # -------------------------------------------------- відео й задачі
    @api.post('/videos', response_model=sc.JobCreated, status_code=202, tags=['Відео'],
              summary='Завантажити відео на обробку',
              description='Приймає відео (multipart/form-data) і параметри обробки, ставить задачу в чергу й '
                          'одразу повертає її ідентифікатор. Стан задачі — `GET /api/v1/jobs/{job_id}`.',
              responses={400: {'description': 'Неприпустимий файл або калібрування'},
                         413: {'description': 'Файл більший за MAX_UPLOAD_MB'}})
    def upload_video(
            request: Request,
            video: UploadFile = File(..., description='Відео з камери (mp4, avi, mov, mkv, webm)'),
            fps: float = Form(5, gt=0, le=30, description='Кадрів/с для обробки (2, 5, 10, 25)'),
            model: sc.ModelName = Form('yolo11s-seg', description='Модель сегментації'),
            imgsz: int = Form(960, ge=320, le=1920, description='Розмір входу YOLO (640 — швидше, 960 — точніше)'),
            max_seconds: float = Form(60, ge=0, description='Обробити перші N секунд (0 — усе відео)'),
            k1: float = Form(0.47, gt=0, lt=1, description='Поріг порогового методу, смуга 1 (для порівняння)'),
            k2: float = Form(0.25, gt=0, lt=1,
                             description='Поріг порогового методу, смуга 2 і наступні (для порівняння)'),
            geom: Optional[str] = Form(None, description='Конфігурація камери у JSON (як configs/*.json: калібрування, '
                                                         '«lanes», «params»); не задано — камера 18'),
    ):
        filename = safe_filename(video.filename)
        if os.path.splitext(filename)[1].lower() not in VIDEO_EXT:
            raise HTTPException(400, f'Непідтримуваний формат файлу «{video.filename}». '
                                     f'Дозволено: {", ".join(sorted(VIDEO_EXT))}')
        geom_cfg = None
        if geom:
            from tlcr.config import validate_camera
            try:
                geom_cfg = validate_camera(json.loads(geom))
            except (ValueError, TypeError) as e:
                raise HTTPException(400, f'Помилка в конфігурації камери: {e}')

        job_id = new_job_id()
        job_dir = os.path.join(settings.jobs_dir, job_id)
        os.makedirs(job_dir)
        path = os.path.join(job_dir, filename)
        size = 0
        try:
            with open(path, 'wb') as f:
                while chunk := video.file.read(CHUNK):
                    size += len(chunk)
                    if size > settings.max_upload_bytes:
                        raise HTTPException(413, f'Файл більший за {settings.max_upload_mb} МБ')
                    f.write(chunk)
            if size == 0:
                raise HTTPException(400, 'Порожній файл')
        except BaseException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        if geom_cfg is not None:
            with open(os.path.join(job_dir, 'geom.json'), 'w', encoding='utf-8') as f:
                json.dump(geom_cfg, f, ensure_ascii=False)

        params = sc.JobParams(fps=fps, model=model, imgsz=imgsz, max_seconds=max_seconds or None, k1=k1, k2=k2,
                              custom_geometry=geom_cfg is not None)
        store(request).create(job_id, params.model_dump(), filename, path)
        request.app.state.worker.submit(job_id)
        return sc.JobCreated(job_id=job_id, status='queued')

    @api.get('/jobs', response_model=sc.JobList, tags=['Відео'], summary='Список задач',
             description='Задачі від найновішої до найстарішої.')
    def list_jobs(request: Request, limit: int = Query(50, ge=1, le=500, description='Скільки задач повернути'),
                  offset: int = Query(0, ge=0, description='Скільки найновіших задач пропустити')):
        s = store(request)
        return sc.JobList(jobs=[_job_info(j) for j in s.list(limit, offset)], total=s.count())

    @api.get('/jobs/{job_id}', response_model=sc.JobInfo, tags=['Відео'], summary='Стан задачі',
             description='Статус (`queued` | `processing` | `done` | `failed`), прогрес 0–1, поточний етап і помилка.',
             responses={404: {'description': 'Задачу не знайдено'}})
    def job_status(request: Request, job_id: str):
        return _job_info(get_job(request, job_id))

    # -------------------------------------------------- результати
    def result_files(job: dict) -> list:
        d = job['out_dir']
        if not d or not os.path.isdir(d):
            return []
        return sorted(n for n in os.listdir(d) if RESULT_FILE_RE.match(n) and os.path.isfile(os.path.join(d, n)))

    @api.get('/jobs/{job_id}/result', response_model=sc.JobResult, tags=['Результати'],
             summary='Результат обробки',
             description='Опис обробки, підсумок за смугами (кількість, інтенсивність, швидкість), кожне авто '
                         'та посилання на файли звіту. Доступний, коли задача має статус `done`.',
             responses={404: {'description': 'Задачу не знайдено'},
                        409: {'description': 'Задача ще не виконана або завершилася помилкою'}})
    def job_result(request: Request, job_id: str):
        job = get_job(request, job_id)
        if job['status'] != 'done':
            raise HTTPException(409, f'Задача має статус {job["status"]}; результат буде доступний після done'
                                + (f'. Помилка: {job["error"]}' if job['error'] else ''))
        d = job['out_dir']
        try:
            S = pd.read_csv(os.path.join(d, 'summary.csv'), encoding='utf-8-sig')
            V = pd.read_csv(os.path.join(d, 'vehicles.csv'), encoding='utf-8-sig')
        except FileNotFoundError:
            raise HTTPException(410, 'Файли результату видалено зі сховища')
        meta = job['result'] or {}
        files = [sc.FileLink(name=n, url=f'/api/v1/jobs/{job_id}/files/{n}',
                             size_bytes=os.path.getsize(os.path.join(d, n))) for n in result_files(job)]
        return sc.JobResult(job_id=job_id, info=meta.get('info', ''), duration_s=meta.get('duration_s'),
                            mean_tlcr=meta.get('mean_tlcr'), strip_occ_mean=meta.get('strip_occ_mean'), summary=_records(S), vehicles=_records(V), files=files)

    @api.get('/jobs/{job_id}/files/{name:path}', tags=['Результати'], summary='Завантажити файл результату',
             name='get_job_file', response_class=FileResponse,
             description='Файли звіту задачі: `result.mp4`, `fig_*.png`, `vehicles.csv`, `summary.csv`. '
                         'Віддаються лише файли з папки цієї задачі.',
             responses={200: {'content': {'video/mp4': {}, 'image/png': {}, 'text/csv': {}}},
                        400: {'description': 'Неприпустима назва файлу'},
                        404: {'description': 'Задачу або файл не знайдено'}})
    def job_file(request: Request, job_id: str, name: str):
        if '/' in name or '\\' in name or '..' in name or not RESULT_FILE_RE.match(name):
            raise HTTPException(400, 'Неприпустима назва файлу')
        job = get_job(request, job_id)
        d = job['out_dir']
        if job['status'] != 'done' or not d:
            raise HTTPException(404, 'Результат задачі ще не готовий')
        base = os.path.realpath(d)
        path = os.path.realpath(os.path.join(base, name))
        if os.path.dirname(path) != base:                  # повторна перевірка: файл лише з папки цієї задачі
            raise HTTPException(400, 'Неприпустима назва файлу')
        if not os.path.isfile(path):
            raise HTTPException(404, f'Файл {name} не знайдено')
        media = {'.mp4': 'video/mp4', '.png': 'image/png', '.csv': 'text/csv; charset=utf-8'}[os.path.splitext(name)[1]]
        return FileResponse(path, media_type=media, filename=name)

    # -------------------------------------------------- прогноз затору
    def forecast_data():
        try:
            return _forecast_data()
        except Exception as e:
            raise HTTPException(503, f'Немає даних прогнозу в data/forecast/: {e}')

    @api.get('/forecast/days', response_model=list[sc.ForecastDay], tags=['Прогноз затору'],
             summary='Дні з даними прогнозу')
    def forecast_days():
        fd = forecast_data()
        return [sc.ForecastDay(day=d, label=fd.day_label(d)) for d in fd.days]

    @api.get('/forecast', response_model=sc.Forecast, tags=['Прогноз затору'], summary='Прогноз затору за день',
             description='Ряд TLCR_len, ймовірності затору p_A, p_B (та базових моделей) на горизонт H хв, '
                         'епізоди затору дня, метрики моделей і зведення попереджень. Дані попередні.',
             responses={404: {'description': 'Немає даних за цей день'}})
    def forecast(day: str = Query(..., pattern=r'^\d{4}-\d{2}-\d{2}$', description='Дата YYYY-MM-DD',
                                  examples=['2020-02-04']),
                 H: int = Query(10, description='Горизонт прогнозу, хв: 5, 10 або 15'),
                 thr: float = Query(0.5, ge=0, le=1, description='Поріг попередження')):
        from tlcr import forecast_view as fv
        fd = forecast_data()
        if H not in (5, 10, 15):
            raise HTTPException(422, 'Горизонт H має бути 5, 10 або 15 хв')
        if day not in fd.days:
            raise HTTPException(404, f'Немає даних прогнозу за {day}')
        d0 = pd.Timestamp(day)
        d1 = d0 + pd.Timedelta(days=1)
        S = fd.series[(fd.series.time >= d0) & (fd.series.time < d1)][['time', 'tlcr_len']]
        cols = ['time'] + [m for m in ('p_A', 'p_B', 'p_base_lr', 'p_base_tod') if m in fd.pred]
        P = fd.pred[(fd.pred.day == day) & (fd.pred.H == H)][cols].sort_values('time')
        ep_cols = [c for c in ('start', 'end', 'dur_min', 'tlcr_len_max') if c in fd.episodes]
        E = fd.episodes[(fd.episodes.start < d1) & (fd.episodes.end > d0)][ep_cols]
        return sc.Forecast(day=day, label=fd.day_label(day), H=H, thr=thr, series=_records(S),
                           predictions=_records(P), episodes=_records(E),
                           metrics=_records(fv.metrics_table(fd, H)), events=_records(fv.event_summary(fd, H, 'p_B', thr)))

    app.include_router(api)

    # -------------------------------------------------- службові
    @app.get('/health', response_model=sc.Health, tags=['Службові'], summary='Стан сервісу',
             description='Чи працює сервіс, чи доступний GPU, які моделі вже завантажено, скільки задач у черзі.')
    def health(request: Request):
        w = request.app.state.worker
        return sc.Health(status='ok', gpu=_gpu_available(), device=settings.device,
                         model_loaded=bool(w.models.loaded), models=w.models.loaded,
                         queue_size=w.queue.qsize(), version=__version__)

    return app


_log = logging.getLogger('tlcr.api')        # журнал воркера; інші бібліотеки не чіпаємо
if not _log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s'))
    _log.addHandler(_h)
    _log.setLevel(logging.INFO)
    _log.propagate = False

app = create_app()
