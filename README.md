# MLOps: Предсказание цены Airbnb

Репозиторий курсового проекта по дисциплине **MLOps** (HSE, BigDataAnalyst).

Цель проекта — построить воспроизводимый ML-пайплайн регрессии цены аренды (`price`),
упаковать обучение и инференс в Docker-контейнеры и объединить их через Docker Compose.

---

## 1. Описание задачи и данных

**Задача:** регрессия цены аренды (`price`) по характеристикам объекта
недвижимости из открытых данных **Inside Airbnb**.

**Целевая переменная:** `price`.

**Признаки:**

- числовые: `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`;
- категориальные: `neighbourhood_cleansed`, `property_type`, `room_type`;
- не используются в модели: `listing_id`, `snapshot_date`.

Исходные данные читаются напрямую из S3-совместимого хранилища (`boto3`, endpoint `https://storage.yandexcloud.net`) по
`s3://` URI.
При недоступности S3 или отсутствии ключа используется локальная копия `data/listings.csv`.

---

## 2. Структура проекта

```text
.
├── .gitignore                # исключения окружений, секретов, данных и кэша
├── README.md                 # этот файл
├── LICENSE                   # лицензия проекта
├── MLOps_Проект.pdf          # описание курсового проекта (локально, *.pdf в .gitignore)
├── data/
│   ├── listings.csv          # локальная копия датасета для fallback (не коммитится)
│   └── train.csv             # локальная копия датасета для fallback (не коммитится)
├── docker/
│   └── .gitkeep              # Dockerfile — для следующих этапов
├── env/
│   ├── .env                  # секреты S3 (не коммитится)
│   ├── environment.yml       # conda-окружение mlops26
│   ├── requirements.txt      # единый список Python-зависимостей
│   └── secretkeys.py         # секреты S3 (не коммитится)
├── data/
│   ├── listings.csv          # локальная копия датасета (не коммитится)
│   └── train.csv             # локальная копия датасета (не коммитится)
├── notebooks/
│   ├── 01_read_data.ipynb    # семинар: чтение данных из S3 + fallback
│   ├── 01_training.ipynb     # baseline: чтение из S3, EDA, обучение, метрики
│   └── 02_pipeline.ipynb     # sklearn Pipeline, сохранение model.pkl
├── src/
│   ├── .gitkeep              # Python-скрипты — для следующих этапов
│   ├── read_data.py          # общий модуль чтения данных из S3 / локального CSV
│   └── pipeline.py           # построение sklearn Pipeline
└── tests/
    └── .gitkeep              # unit-тесты (pytest) — этап ДЗ2
```

## 3. Настройка S3

Ключи доступа и параметры S3 передаются через **переменные окружения** и не попадают в репозиторий.

Поддерживаемые имена переменных:

| Переменная          | Назначение                                                                          |
|---------------------|-------------------------------------------------------------------------------------|
| `ACCESS_KEY_ID`     | Идентификатор ключа доступа к S3 (или `ACCESS_KEY_ID`)                              |
| `SECRET_ACCESS_KEY` | Секретный ключ доступа (или `SECRET_ACCESS_KEY`)                                    |
| `S3_BUCKET`         | Имя бакета (по умолчанию `mlops26-course-bucket`)                                   |
| `S3_KEY`            | Путь к объекту внутри бакета (по умолчанию `prepared/listings.csv`)                 |
| `S3_ENDPOINT_URL`   | Endpoint S3-совместимого хранилища (по умолчанию `https://storage.yandexcloud.net`) |

```bash
# env/.env
ACCESS_KEY_ID=<ACCESS_KEY_ID>
SECRET_ACCESS_KEY=<SECRET_ACCESS_KEY>
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/listings.csv
S3_ENDPOINT_URL=https://storage.yandexcloud.net
```

Загрузка переменных окружения перед запуском:

```bash
set -a
source env/.env
set +a
```

---

## 4. Настройка окружения

### Conda (рекомендуется)

```bash
conda env create -f env/environment.yml
conda activate mlops26
python -m ipykernel install --user --name mlops26 --display-name "mlops26"
```

Запуск Jupyter Lab:

```bash
conda activate mlops26
jupyter lab notebooks/
```

Обновление зависимостей:

```bash
conda env update -f env/environment.yml --prune
```

### Виртуальное окружение (без conda)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r env/requirements.txt
```

> `env/requirements.txt` — единый источник зависимостей.

---

## 5. Запуск обучения

### Jupyter Notebook

```bash
conda activate mlops26
jupyter lab notebooks/
```

- `01_training.ipynb` — читает данные из S3, делит выборку, обучает baseline-модель и считает метрики.
- `02_pipeline.ipynb` — собирает предобработку и модель в `sklearn.pipeline.Pipeline`, сохраняет `model.pkl`, загружает
  его и проверяет предсказания.

---

## 6. Зависимости

Основные библиотеки (полный список в `env/requirements.txt`):

- `pandas`, `numpy` — работа с данными;
- `scikit-learn` — ML-пайплайн и метрики;
- `boto3`, `botocore` — чтение из S3;
- `jupyterlab`, `ipykernel` — ноутбуки.

---
