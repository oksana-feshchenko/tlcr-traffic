"""
Задачі обробки відео: сховище стану (SQLite), черга й фоновий воркер.

Воркер — один потік, що бере задачі з queue.Queue по черзі й викликає tlcr.pipeline.run().
Моделі YOLO завантажуються один раз (за першої потреби або під час старту) і перевикористовуються.
Стан задач зберігається в SQLite, тому після перезапуску незавершені задачі знову стають у чергу.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import re
import shutil
import sqlite3
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Callable, Dict, Optional

import numpy as np

from .settings import Settings

log = logging.getLogger('tlcr.api')

# файли результату, які можна завантажити через API (strips.npz і masks_raw.mp4 — внутрішній кеш)
RESULT_FILE_RE = re.compile(r'^(result\.mp4|vehicles\.csv|summary\.csv|fig_[A-Za-z0-9_]+\.png)$')
SegmenterFactory = Callable[[str, int], Callable[[np.ndarray], np.ndarray]]

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,
    status      TEXT NOT NULL,
    progress    REAL NOT NULL DEFAULT 0,
    stage       TEXT,
    params      TEXT NOT NULL,
    filename    TEXT NOT NULL,
    video_path  TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    finished_at TEXT,
    error       TEXT,
    out_dir     TEXT,
    result      TEXT
);
CREATE INDEX IF NOT EXISTS jobs_created ON jobs(created_at);
"""


CACHE_FILES = ('strips.npz', 'masks_raw.mp4')        # кеш сегментації, який перевіряє tlcr.pipeline.run()


def seed_from_cache(cache_dir: str, video_path: str, geom: dict, fps: float, imgsz_key: str,
                    max_seconds: Optional[float], out_root: str) -> Optional[str]:
    """Копіює готову сегментацію з cache_dir у папку задачі, щоб run() не запускав YOLO.

    Папка кешу шукається за ключем (вміст відео + налаштування), а не за назвою файлу, тому кеш знаходиться,
    навіть якщо відео перейменовано під час завантаження. Ключ рахується так само, як у run().
    Повертає папку кешу, з якої скопійовано файли, або None.
    """
    from tlcr.video import segmentation_key
    if not cache_dir or not os.path.isdir(cache_dir):
        return None
    key = segmentation_key(video_path, geom, fps, imgsz_key, max_seconds)
    for name in sorted(os.listdir(cache_dir)):
        src = os.path.join(cache_dir, name)
        if not name.endswith('_' + key) or not all(os.path.isfile(os.path.join(src, f)) for f in CACHE_FILES):
            continue
        dst = os.path.join(out_root, f'{os.path.splitext(os.path.basename(video_path))[0]}_{key}')
        os.makedirs(dst, exist_ok=True)
        for f in CACHE_FILES:
            shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
        return src
    return None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def safe_filename(name: str) -> str:
    """Назва файлу без шляху й небезпечних символів (час запису камери в назві cam18stream_<unix> зберігається)."""
    base = os.path.basename((name or '').replace('\\', '/'))
    base = re.sub(r'[^\w.\-]+', '_', base).strip('._')
    return base or 'video.mp4'


# ------------------------------------------------------------------ сховище стану
class JobStore:
    """Стан задач у SQLite. Кожна операція відкриває власне з'єднання — безпечно для кількох потоків.

    Шляхи video_path і out_dir зберігаються відносно папки бази, тому сховище можна перенести
    (резервна копія, інший сервер, локальний запуск ↔ Docker) без зміни записів.
    """
    PATH_FIELDS = ('video_path', 'out_dir')

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.base = os.path.dirname(os.path.abspath(db_path))
        os.makedirs(self.base, exist_ok=True)
        with self._conn() as c:
            c.execute('PRAGMA journal_mode=WAL')
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        c = sqlite3.connect(self.db_path, timeout=30)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    def create(self, job_id: str, params: dict, filename: str, video_path: str) -> dict:
        with self._conn() as c:
            c.execute('INSERT INTO jobs (id, status, progress, stage, params, filename, video_path, created_at) '
                      'VALUES (?, ?, 0, ?, ?, ?, ?, ?)',
                      (job_id, 'queued', 'Очікує в черзі', json.dumps(params, ensure_ascii=False), filename,
                       self._rel(video_path), _now()))
        return self.get(job_id)

    def _rel(self, path: str) -> str:
        """Абсолютний шлях → відносний до сховища з «/» (однаково на Windows і Linux)."""
        try:
            rel = os.path.relpath(os.path.abspath(path), self.base)
        except ValueError:                                 # інший диск Windows — залишаємо як є
            return path
        return path if rel.startswith('..') else rel.replace(os.sep, '/')

    def _abs(self, path: Optional[str]) -> Optional[str]:
        if not path or os.path.isabs(path):
            return path
        return os.path.join(self.base, *path.split('/'))

    def update(self, job_id: str, **fields):
        if not fields:
            return
        fields = {k: self._rel(v) if k in self.PATH_FIELDS and v else v for k, v in fields.items()}
        cols = ', '.join(f'{k} = ?' for k in fields)
        with self._conn() as c:
            c.execute(f'UPDATE jobs SET {cols} WHERE id = ?', (*fields.values(), job_id))

    def get(self, job_id: str) -> Optional[dict]:
        with self._conn() as c:
            r = c.execute('SELECT * FROM jobs WHERE id = ?', (job_id,)).fetchone()
        return self._row(r) if r else None

    def list(self, limit: int = 100, offset: int = 0) -> list:
        with self._conn() as c:
            rows = c.execute('SELECT * FROM jobs ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?',
                             (limit, offset)).fetchall()
        return [self._row(r) for r in rows]

    def count(self) -> int:
        with self._conn() as c:
            return c.execute('SELECT COUNT(*) FROM jobs').fetchone()[0]

    def unfinished(self) -> list:
        """Задачі, перервані зупинкою сервісу (у черзі або в обробці), у порядку створення."""
        with self._conn() as c:
            rows = c.execute("SELECT * FROM jobs WHERE status IN ('queued', 'processing') "
                             'ORDER BY created_at, rowid').fetchall()
        return [self._row(r) for r in rows]

    def _row(self, r: sqlite3.Row) -> dict:
        d = dict(r)
        for k in self.PATH_FIELDS:
            d[k] = self._abs(d[k])
        d['params'] = json.loads(d['params'])
        d['result'] = json.loads(d['result']) if d['result'] else None
        return d


# ------------------------------------------------------------------ моделі
class ModelPool:
    """Моделі YOLO11-seg, завантажені один раз на весь час роботи сервісу (окремо для кожних ваг)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._models: Dict[str, object] = {}
        self._lock = threading.Lock()

    @property
    def loaded(self) -> list:
        return sorted(self._models)

    def get(self, model: str, imgsz: int):
        from tlcr.segmentation import YoloSegmenter
        with self._lock:
            seg = self._models.get(model)
            if seg is None:
                weights = self.settings.weights_for(model)
                log.info('Завантаження моделі %s (%s), пристрій %s', model, weights, self.settings.device)
                seg = YoloSegmenter(weights=weights, imgsz=imgsz, device=self.settings.yolo_device)
                self._models[model] = seg
        seg.imgsz = imgsz          # воркер один, тому розмір входу можна змінювати для кожної задачі
        return seg


# ------------------------------------------------------------------ воркер
class Worker:
    """Фоновий потік: бере задачі з черги й обробляє їх по одній через tlcr.pipeline.run()."""

    PROGRESS_INTERVAL = 0.5        # с; частіше не записуємо прогрес у базу

    def __init__(self, store: JobStore, settings: Settings, segmenter_factory: Optional[SegmenterFactory] = None):
        self.store, self.settings = store, settings
        self.models = ModelPool(settings)
        self.segmenter_factory = segmenter_factory or self.models.get
        self.queue: 'queue.Queue[Optional[str]]' = queue.Queue()
        self._thread: Optional[threading.Thread] = None

    # -------------------------------------------------- керування
    def start(self):
        for job in self.store.unfinished():               # відновлення після перезапуску
            self.store.update(job['id'], status='queued', progress=0.0, stage='Очікує в черзі (після перезапуску)')
            self.queue.put(job['id'])
        if self.settings.preload_model and self.segmenter_factory == self.models.get:
            threading.Thread(target=self._preload, daemon=True, name='tlcr-preload').start()
        self._thread = threading.Thread(target=self._loop, daemon=True, name='tlcr-worker')
        self._thread.start()

    def stop(self, timeout: float = 5.0):
        self.queue.put(None)
        if self._thread:
            self._thread.join(timeout)

    def submit(self, job_id: str):
        self.queue.put(job_id)

    def _preload(self):
        name = os.path.splitext(os.path.basename(self.settings.model_weights))[0]
        try:
            self.models.get(name, 960)
        except Exception:
            log.exception('Не вдалося попередньо завантажити модель %s', name)

    # -------------------------------------------------- обробка
    def _loop(self):
        while True:
            job_id = self.queue.get()
            if job_id is None:
                break
            try:
                self._process(job_id)
            except Exception:                              # воркер не має зупинятися через одну задачу
                log.exception('Неочікувана помилка воркера, задача %s', job_id)
            finally:
                self.queue.task_done()

    def _process(self, job_id: str):
        from tlcr.config import CAM18
        from tlcr.pipeline import run

        job = self.store.get(job_id)
        if job is None or job['status'] not in ('queued', 'processing'):
            return
        p = job['params']
        job_dir = os.path.dirname(job['video_path'])
        geom_file = os.path.join(job_dir, 'geom.json')
        geom = CAM18
        if os.path.exists(geom_file):
            with open(geom_file, encoding='utf-8') as f:
                geom = json.load(f)
        self.store.update(job_id, status='processing', progress=0.0, stage='Підготовка', error=None)

        last = {'t': 0.0, 'stage': None}

        def progress(frac: float, stage: str):
            now = time.monotonic()
            if stage != last['stage'] or now - last['t'] >= self.PROGRESS_INTERVAL or frac >= 1:
                last.update(t=now, stage=stage)
                self.store.update(job_id, progress=float(min(max(frac, 0.0), 1.0)), stage=stage)

        model, imgsz = p['model'], int(p['imgsz'])
        factory = self.segmenter_factory

        class LazySegmenter:
            """Модель потрібна лише тоді, коли сегментація не взята з кешу."""
            seg = None

            def __call__(self, frame):
                if self.seg is None:
                    progress(0.0, 'Підготовка моделі ' + model)
                    self.seg = factory(model, imgsz)
                return self.seg(frame)

        t0 = time.monotonic()
        fps, imgsz_key, max_seconds = float(p['fps']), f'{model}:{imgsz}', p['max_seconds'] or None
        try:
            progress(0.0, 'Пошук збереженої сегментації')
            src = seed_from_cache(self.settings.cache_dir, job['video_path'], geom, fps, imgsz_key, max_seconds, job_dir)
            if src:
                log.info('Задача %s: сегментацію взято з кешу %s', job_id, src)
        except Exception:                                  # кеш — лише прискорення; без нього обробка звичайна
            log.exception('Задача %s: не вдалося використати кеш', job_id)
        try:
            R = run(job['video_path'], geom, proc_fps=fps, imgsz=imgsz_key,
                    k_thr=(float(p['k1']), float(p['k2'])), max_seconds=max_seconds,
                    out_root=job_dir, segmenter=LazySegmenter(), progress=progress)
        except Exception as e:
            log.error('Задача %s: помилка обробки\n%s', job_id, traceback.format_exc())
            self.store.update(job_id, status='failed', stage='Помилка', error=f'{type(e).__name__}: {e}',
                              finished_at=_now())
            return
        finally:
            import matplotlib.pyplot as plt
            plt.close('all')                               # фігури run() інакше накопичуються в пам'яті сервісу

        attrs = R.summary.attrs
        result = {'info': R.info,
                  'duration_s': float(attrs['duration_s']) if 'duration_s' in attrs else None,
                  'mean_tlcr': float(attrs['mean_tlcr']) if 'mean_tlcr' in attrs else None,
                  'strip_occ_mean': R.strip_occ_mean}
        self.store.update(job_id, status='done', progress=1.0, stage='Готово', out_dir=os.path.abspath(R.out_dir),
                          result=json.dumps(result, ensure_ascii=False), finished_at=_now())
        log.info('Задача %s виконана за %.1f с', job_id, time.monotonic() - t0)


def new_job_id() -> str:
    return uuid.uuid4().hex
