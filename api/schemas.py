"""Pydantic-схеми відповідей REST API."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

JobState = Literal['queued', 'processing', 'done', 'failed']
ModelName = Literal['yolo11s-seg', 'yolo11n-seg']


# ------------------------------------------------------------------ задачі
class JobParams(BaseModel):
    """Параметри обробки відео."""
    fps: float = Field(5, description='Кадрів/с для обробки (2, 5, 10, 25)')
    model: ModelName = Field('yolo11s-seg', description='Модель сегментації (n — швидша на процесорі)')
    imgsz: int = Field(960, description='Розмір входу YOLO')
    max_seconds: Optional[float] = Field(60, description='Обробити лише перші N секунд (null — усе відео)')
    k1: float = Field(0.47, description='Поріг базового порогового методу, смуга 1')
    k2: float = Field(0.25, description='Поріг базового порогового методу, смуга 2')
    custom_geometry: bool = Field(False, description='Чи передано власне калібрування камери (інакше — камера 18)')


class JobCreated(BaseModel):
    job_id: str = Field(description='Ідентифікатор задачі')
    status: JobState = Field(description='Початковий стан задачі')


class JobInfo(BaseModel):
    """Стан задачі обробки."""
    job_id: str
    status: JobState = Field(description='queued — у черзі, processing — обробляється, done — готово, failed — помилка')
    progress: float = Field(ge=0, le=1, description='Частка виконання 0–1')
    stage: Optional[str] = Field(None, description='Поточний етап обробки')
    error: Optional[str] = Field(None, description='Текст помилки (для failed)')
    filename: str = Field(description='Назва завантаженого відео')
    params: JobParams
    created_at: datetime
    finished_at: Optional[datetime] = None


class JobList(BaseModel):
    jobs: List[JobInfo]
    total: int = Field(description='Кількість задач у сховищі')


class FileLink(BaseModel):
    name: str = Field(description='Назва файлу')
    url: str = Field(description='Відносне посилання для завантаження')
    size_bytes: int


class JobResult(BaseModel):
    """Результат обробки: підсумок за смугами, кожне авто, файли."""
    job_id: str
    info: str = Field(description='Опис обробки: тривалість, кадри, напрямок руху, похибка калібрування')
    duration_s: Optional[float] = Field(None, description='Тривалість обробленого фрагмента, с')
    mean_tlcr: Optional[float] = Field(None, description='Середній TLCR області аналізу')
    strip_occ_mean: Optional[float] = Field(None, description='Середня зайнятість смужок (для оцінки ризику затору)')
    summary: List[Dict[str, Any]] = Field(description='Підсумок за смугами (рядок «разом» — загальний)')
    vehicles: List[Dict[str, Any]] = Field(description='Кожне авто: смуга, момент проїзду, швидкість, аномалія')
    files: List[FileLink]


# ------------------------------------------------------------------ прогноз затору
class ForecastDay(BaseModel):
    day: str = Field(description='Дата YYYY-MM-DD')
    label: str = Field(description='Підпис дня: дата, день тижня, кількість заторів')


class SeriesPoint(BaseModel):
    time: datetime
    tlcr_len: float


class PredictionPoint(BaseModel):
    time: datetime
    p_A: Optional[float] = Field(None, description='Спосіб А — класифікація події')
    p_B: Optional[float] = Field(None, description='Спосіб Б — прогнозний розподіл')
    p_base_lr: Optional[float] = Field(None, description='Базова модель: поточний TLCR (лог. регресія)')
    p_base_tod: Optional[float] = Field(None, description='Базова модель: частота за годиною доби')


class Episode(BaseModel):
    start: datetime
    end: datetime
    dur_min: float
    tlcr_len_max: Optional[float] = None


class Forecast(BaseModel):
    """Дані прогнозу затору за один день і горизонт."""
    day: str
    label: str
    H: int = Field(description='Горизонт прогнозу, хв')
    thr: float = Field(description='Поріг попередження')
    series: List[SeriesPoint] = Field(description='Ряд TLCR_len з кроком 2 хв')
    predictions: List[PredictionPoint] = Field(description='Ймовірності затору протягом H хв')
    episodes: List[Episode] = Field(description='Епізоди затору цього дня')
    metrics: List[Dict[str, Any]] = Field(description='Метрики моделей для горизонту H (усі дні)')
    events: List[Dict[str, Any]] = Field(description='Для кожного епізоду (усі дні): чи було попередження способом Б')


# ------------------------------------------------------------------ службові
class Health(BaseModel):
    status: Literal['ok']
    gpu: bool = Field(description='Чи доступна відеокарта CUDA')
    device: str = Field(description='Налаштування DEVICE')
    model_loaded: bool = Field(description='Чи завантажено хоча б одну модель YOLO')
    models: List[str] = Field(description='Завантажені моделі')
    queue_size: int = Field(description='Задач у черзі')
    version: str
