"""Конфігурація сервісу зі змінних середовища."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _bool(value: str) -> bool:
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


@dataclass(frozen=True)
class Settings:
    """Параметри сервісу.

    STORAGE_DIR    — папка сховища: база задач jobs.db і файли задач jobs/<job_id>/ (за замовчуванням ./storage)
    MODEL_WEIGHTS  — ваги YOLO11-seg за замовчуванням; інші моделі шукаються в тій самій папці (yolo11s-seg.pt)
    DEVICE         — пристрій для YOLO: auto | cpu | cuda (auto — GPU, якщо доступний)
    MAX_UPLOAD_MB  — найбільший розмір відео, що приймається, МБ (500)
    PRELOAD_MODEL  — завантажити модель під час старту, а не перед першою задачею (false)
    RESULTS_CACHE_DIR — папка з готовими результатами (results/ з Colab, вебінтерфейсу чи cli.py): якщо там є
                     сегментація цього відео з тими самими налаштуваннями, задача бере її й не запускає YOLO
                     (за замовчуванням ./results; порожнє значення — не використовувати)
    """
    storage_dir: str = field(default_factory=lambda: os.path.abspath(os.getenv('STORAGE_DIR', os.path.join(ROOT, 'storage'))))
    model_weights: str = field(default_factory=lambda: os.getenv('MODEL_WEIGHTS', 'yolo11s-seg.pt'))
    device: str = field(default_factory=lambda: os.getenv('DEVICE', 'auto').strip().lower())
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv('MAX_UPLOAD_MB', '500')))
    preload_model: bool = field(default_factory=lambda: _bool(os.getenv('PRELOAD_MODEL', 'false')))
    cache_dir: str = field(default_factory=lambda: os.getenv('RESULTS_CACHE_DIR', os.path.join(ROOT, 'results')))

    def __post_init__(self):
        if self.device not in ('auto', 'cpu', 'cuda'):
            raise ValueError(f'DEVICE має бути auto, cpu або cuda, а не «{self.device}»')

    @property
    def db_path(self) -> str:
        return os.path.join(self.storage_dir, 'jobs.db')

    @property
    def jobs_dir(self) -> str:
        return os.path.join(self.storage_dir, 'jobs')

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def yolo_device(self):
        """Значення параметра device для Ultralytics: None — автоматичний вибір."""
        return {'auto': None, 'cpu': 'cpu', 'cuda': 0}[self.device]

    def weights_for(self, model: str) -> str:
        """Шлях до ваг моделі: файл із папки MODEL_WEIGHTS, якщо він є, інакше назва (Ultralytics завантажить її)."""
        default_name = os.path.splitext(os.path.basename(self.model_weights))[0]
        if model == default_name:
            return self.model_weights
        local = os.path.join(os.path.dirname(self.model_weights), model + '.pt')
        return local if os.path.dirname(self.model_weights) and os.path.exists(local) else model + '.pt'
