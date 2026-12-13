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
├── data/
│   ├── listings.csv          # локальная копия датасета (не коммитится)
│   └── train.csv             # локальная копия датасета (не коммитится)
├── docker/
│   └── .gitkeep              # Dockerfile — для следующих этапов
├── env/
│   ├── .env                  # секреты S3 (не коммитится)
│   ├── environment.yml       # conda-окружение mlops26
│   ├── requirements.txt      # единый список Python-зависимостей
│   └── secretkeys.py         # секреты S3 (не коммитится)
├── models/
│   └── model.pkl             # Обученная модель
├── notebooks/
│   ├── 01_read_data.ipynb    # семинар: чтение данных из S3 + fallback
│   ├── 01_training.ipynb     # baseline: чтение из S3, EDA, обучение, метрики
│   ├── 02_pipeline.ipynb     # sklearn Pipeline, сохранение model.pkl
│   └── 03_mlflow.ipynb       # ДЗ2: эксперименты MLflow, сравнение запусков
├── src/
│   ├── .gitkeep              # Python-скрипты — для следующих этапов
│   ├── evaluate_pipeline.py  # оценка сохранённого Pipeline на тесте
│   ├── pipeline.py           # построение sklearn Pipeline
│   ├── read_data.py          # общий модуль чтения данных из S3 / локального CSV
│   └── train_pipeline.py     # обучение и сохранение model.pkl
├── tests/                    # ДЗ2: unit-тесты (pytest)
│   ├── conftest.py           # фикстуры: пути, маленький синтетический датасет
│   ├── test_data.py          # чтение/подготовка данных
│   ├── test_pipeline.py      # Pipeline: преобразования, предсказания, pickle
│   └── test_api.py           # POST /predict через FastAPI TestClient
├── .github/
│   └── workflows/
│       └── tests.yml         # ДЗ2: CI — pytest на push и pull_request
├── app.py                    # ДЗ2: Streamlit-приложение анализа предсказаний
├── .gitignore                # исключения окружений, секретов, данных и кэша
├── LICENSE                   # лицензия проекта
├── MLOps_Проект.pdf          # описание курсового проекта (локально, *.pdf в .gitignore)
└── README.md                 # этот файл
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
| `JOIN_PATH`         | Путь к данным                                                                       |
| `MODEL_PATH`        | Путь к модели                                                                       |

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

### Python-скрипт (batch-обучение)

```bash
conda activate mlops26
python src/train_pipeline.py
```

Результат:

- `models/model.pkl` — обученный `sklearn.pipeline.Pipeline`;
- `models/X_test.csv` — тестовые признаки;
- `models/y_test.csv` — тестовые ответы.

Оценка сохранённого пайплайна:

```bash
python src/evaluate_pipeline.py models/X_test.csv models/y_test.csv --pipeline models/model.pkl
```

---

## 6. Docker Compose

### Подготовка

Необходимо убедиться, что в `env/.env` заданы `ACCESS_KEY_ID` и `SECRET_ACCESS_KEY`.
Затем, выполнить сборку и запуск:

```bash
docker compose -f docker/compose.yaml --profile full up --build train-model api-model
```

Compose последовательно запускает:

1. Сервис `train` — выполняет обучение и сохраняет `model.pkl` в общий volume;
2. Сервис `api` — после успешного завершения `train` загружает модель из volume и поднимает FastAPI.

### Проверка API

После запуска отправьте POST-запрос:

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "data": [
         {
           "latitude": 51.5,
           "longitude": -0.1,
           "accommodates": 4,
           "bathrooms": 1.0,
           "bedrooms": 2.0,
           "beds": 2.0,
           "minimum_nights": 1.0,
           "neighbourhood_cleansed": "Wandsworth",
           "property_type": "Entire rental unit",
           "room_type": "Entire home/apt"
         }
       ]
     }'
```

Ответ:

```json
{
  "predictions": [
    <price>
  ]
}
```

Документация интерактивно доступна по адресу:

```text
http://localhost:8000/docs
```

### Остановка

```bash
docker compose down
```

---

## 7. ДЗ2: MLflow, тесты, CI и Streamlit

### 7.1 MLflow

Ноутбук `notebooks/03_mlflow.ipynb` подключает MLflow к обучению Pipeline из ДЗ1:

- логирует гиперпараметры (`n_estimators`, `learning_rate`, `max_depth`);
- логирует метрики на тестовой выборке (RMSE, MAE, R2);
- сохраняет обученный Pipeline как артефакт запуска;
- проводит три запуска с разными параметрами и сравнивает их через `mlflow.search_runs()`.

Эксперименты пишутся в локальную SQLite-базу `mlflow.db` (в `.gitignore`),
отдельный MLflow-сервер не нужен. Просмотр UI (опционально):

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 7.2 Тесты (pytest)

Тесты в `tests/` запускаются локально без обучения на полных данных, без S3 и без Docker
(используются маленькие синтетические данные и mock-объекты):

- `tests/test_data.py` — подготовка данных и fallback чтения на локальный CSV при ошибке S3;
- `tests/test_pipeline.py` — преобразования Pipeline, количество предсказаний,
  сохранение/загрузка `model.pkl` с совпадением предсказаний;
- `tests/test_api.py` — `POST /predict` через FastAPI `TestClient`.

```bash
python -m pytest tests/ -v
```

### 7.3 CI (GitHub Actions)

Workflow `.github/workflows/tests.yml` запускается на каждый `push` и `pull_request`:
устанавливает Python 3.11 и зависимости из `env/requirements.txt` и выполняет `pytest`.
CI не требует Docker, S3-секретов, MLflow-сервера или полного обучения модели.

### 7.4 Streamlit

Приложение `app.py` — локальный интерфейс анализа результатов инференса:

- загрузка CSV с предсказаниями (колонка `prediction`/`predicted`/`price` или первая числовая);
- число объектов, статистики и распределение предсказаний;
- гистограммы распределений и сравнение базовой и новой выборок
  (сообщение о смещении распределения при дрейфе);
- без загруженных файлов работает на демо-данных.

```bash
streamlit run app.py
```

---

## 8. Зависимости

Основные библиотеки (полный список в `env/requirements.txt`):

- `pandas`, `numpy` — работа с данными;
- `scikit-learn` — ML-пайплайн и метрики;
- `boto3`, `botocore` — чтение из S3;
- `jupyterlab`, `ipykernel` — ноутбуки.

---
