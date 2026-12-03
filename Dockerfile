# Образ tlcr-traffic: REST API (uvicorn) і вебінтерфейс (Gradio) — один образ для обох сервісів.
#
# Збірка для процесора (за замовчуванням, компактна версія PyTorch):
#   docker build -t tlcr-traffic .
# Збірка для GPU NVIDIA (PyTorch із CUDA):
#   docker build -t tlcr-traffic:gpu --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 .
FROM python:3.11-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG YOLO_ASSETS=https://github.com/ultralytics/assets/releases/download/v8.4.0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    STORAGE_DIR=/app/storage \
    MODEL_WEIGHTS=/app/weights/yolo11s-seg.pt \
    DEVICE=auto \
    MAX_UPLOAD_MB=500 \
    PRELOAD_MODEL=true

# ffmpeg — відео; libgl1, libglib2.0-0 — потрібні OpenCV
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch окремим шаром: варіант (CPU або CUDA) задається аргументом TORCH_INDEX_URL
RUN pip install torch torchvision --index-url ${TORCH_INDEX_URL}
COPY requirements.txt .
RUN pip install -r requirements.txt

# Ваги YOLO11-seg завантажуються під час збірки, щоб сервіс працював без доступу до інтернету
RUN mkdir -p /app/weights \
 && python -c "import urllib.request as u; [u.urlretrieve('${YOLO_ASSETS}/' + n, '/app/weights/' + n) for n in ('yolo11s-seg.pt', 'yolo11n-seg.pt')]"

COPY . .
RUN mkdir -p /app/storage /app/results

EXPOSE 8000 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
