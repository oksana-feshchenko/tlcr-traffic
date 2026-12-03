# Архітектура tlcr-traffic

ПЗ визначає параметри транспортного потоку за відео однієї камери методом TLCR смужок і надає їх через REST API.
Усі компоненти працюють в одному процесі API та одному процесі вебінтерфейсу, без зовнішніх сервісів
(Redis, Postgres тощо): черга — `queue.Queue`, стан — SQLite, файли — локальна папка.

## Діаграма компонентів

```mermaid
flowchart LR
    subgraph clients["Клієнти"]
        CURL["curl / інша система"]
        UI["Вебінтерфейс Gradio<br/>app.py --api-url"]
    end

    subgraph api["Сервіс api (uvicorn, порт 8000)"]
        REST["REST API · FastAPI<br/>api/main.py, api/schemas.py"]
        Q[["Черга задач<br/>queue.Queue"]]
        subgraph worker["Воркер (фоновий потік) · api/jobs.py"]
            POOL["Пул моделей<br/>YOLO11-seg, завантажена один раз"]
            PIPE["tlcr.pipeline.run()<br/>сегментація → TLCR смужок → аналіз → звіт"]
        end
        FC["tlcr.forecast_view<br/>прогноз затору"]
    end

    subgraph storage["Сховище STORAGE_DIR (том ./storage)"]
        DB[("jobs.db · SQLite<br/>стан задач")]
        FILES[/"jobs/{job_id}/<br/>відео, result.mp4, fig_*.png,<br/>vehicles.csv, summary.csv"/]
    end

    DATA[/"data/forecast/*.csv"/]

    CURL -- "HTTP: відео, запити стану" --> REST
    UI -- "HTTP" --> REST
    REST -- "нова задача" --> DB
    REST -- "завантажене відео" --> FILES
    REST -- "job_id" --> Q
    Q -- "по одній" --> PIPE
    POOL -- "маски кадрів" --> PIPE
    PIPE -- "прогрес, статус" --> DB
    PIPE -- "звіт" --> FILES
    REST -- "стан задачі" --> DB
    REST -- "результат, файли" --> FILES
    REST --> FC
    FC --> DATA
```

## Життєвий цикл задачі

```mermaid
sequenceDiagram
    participant C as Клієнт
    participant A as REST API
    participant D as SQLite
    participant Q as Черга
    participant W as Воркер
    C->>A: POST /api/v1/videos (відео + параметри)
    A->>D: INSERT jobs (status = queued)
    A->>Q: put(job_id)
    A-->>C: 202 {job_id, status: queued}
    Q->>W: get() → job_id
    W->>D: status = processing
    loop кожен етап run()
        W->>D: progress, stage
        C->>A: GET /api/v1/jobs/{job_id}
        A-->>C: {status, progress, stage}
    end
    W->>D: status = done, out_dir, info
    C->>A: GET /api/v1/jobs/{job_id}/result
    A-->>C: summary, vehicles, посилання на файли
    C->>A: GET /api/v1/jobs/{job_id}/files/result.mp4
    A-->>C: video/mp4
```

## Компоненти

| Компонент | Файл | Відповідальність |
|---|---|---|
| REST API | `api/main.py` | Приймає відео й параметри, перевіряє формат і розмір, віддає стан, результат і файли, дані прогнозу |
| Схеми | `api/schemas.py` | Pydantic-моделі всіх відповідей; з них будується документація `/docs` |
| Сховище задач | `api/jobs.py` → `JobStore` | Таблиця `jobs` у SQLite: `id, status, progress, stage, params, filename, video_path, created_at, finished_at, error, out_dir, result` |
| Воркер | `api/jobs.py` → `Worker` | Один потік: бере задачі з черги, викликає `tlcr.pipeline.run()`, пише прогрес із callback `progress` |
| Пул моделей | `api/jobs.py` → `ModelPool` | Кожна модель YOLO завантажується один раз і перевикористовується всіма задачами |
| Конфігурація | `api/settings.py` | `STORAGE_DIR`, `MODEL_WEIGHTS`, `DEVICE`, `MAX_UPLOAD_MB`, `PRELOAD_MODEL` |
| Метод | `tlcr/` | Сегментація, TLCR смужок, швидкість, кількість, інтенсивність, звіт (API логіку не дублює) |
| Вебінтерфейс | `app.py` | Демонстраційний клієнт: через API (`--api-url`) або локально |

## Рішення

- **Один воркер.** Інференс YOLO займає всю відеокарту, тому паралельна обробка кількох відео не прискорює роботу,
  а лише збільшує потребу в пам'яті. Задачі обробляються послідовно, решта чекає в черзі.
- **Стан у SQLite.** Після перезапуску задачі зі статусом `queued` або `processing` знову стають у чергу.
  Якщо до зупинки сегментацію вже було завершено, її результат береться з кешу `strips.npz` і не виконується вдруге.
- **Файли лише з папки задачі.** Ендпойнт файлів віддає тільки `result.mp4`, `fig_*.png`, `vehicles.csv`, `summary.csv`
  з `out_dir` цієї задачі; назви з `/`, `\`, `..` відхиляються, шлях додатково перевіряється після `realpath`.
- **Один образ — два сервіси.** `api` і `ui` запускаються з того самого образу різними командами;
  варіант для GPU відрізняється лише збіркою PyTorch для CUDA і доступом до відеокарти (`docker-compose.gpu.yml`).
