"""
api — REST API для обробки відео методом TLCR смужок (FastAPI).

Модулі:
  settings — конфігурація зі змінних середовища (STORAGE_DIR, MODEL_WEIGHTS, DEVICE, MAX_UPLOAD_MB)
  schemas  — Pydantic-схеми запитів і відповідей
  jobs     — сховище задач (SQLite), черга і фоновий воркер, що викликає tlcr.pipeline.run()
  main     — застосунок FastAPI та ендпойнти /api/v1/...

Запуск:  uvicorn api.main:app --host 0.0.0.0 --port 8000   → документація на /docs
"""
