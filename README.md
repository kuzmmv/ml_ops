# MLOps: Предсказание цены Airbnb

Репозиторий курсового проекта по дисциплине **MLOps** (HSE, BigDataAnalyst).

Цель проекта — построить воспроизводимый ML-пайплайн регрессии цены аренды (`price`),
упаковать обучение и инференс в Docker-контейнеры и объединить их через Docker Compose.

## 1. Задача и данные

**Задача:** регрессия цены аренды (`price`) по характеристикам объекта недвижимости
из открытых данных **Inside Airbnb**.

**Целевая переменная:** `price`.

**Признаки:**

- числовые: `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`,
  `minimum_nights`;
- категориальные: `neighbourhood_cleansed`, `property_type`, `room_type`;
- служебные колонки `listing_id` и `snapshot_date` в модели не используются.

Основной источник данных — CSV в S3-совместимом хранилище. Чтение выполняется напрямую
через `boto3` по bucket/key; поддерживается `endpoint_url` для Yandex Cloud и других
S3-совместимых хранилищ. Предварительное ручное скачивание при доступном S3 не требуется.

При ошибке S3 или отсутствии ключей используется локальная копия `data/train.csv`,
если она существует. Для автономного запуска без S3 положите CSV с исходной схемой
данных в `data/train.csv` либо укажите другой путь через `DATA_PATH`.

## 2. Структура проекта

```text
.
├── .github/
│   └── workflows/
│       └── tests.yml          # CI: pytest на push и pull_request
├── compose.yaml               # train + api + общий volume
├── docker/
│   ├── api.dockerfile         # образ FastAPI
│   ├── api.py                 # POST /predict
│   └── train.dockerfile       # образ batch-обучения
├── env/
│   ├── .env.example           # шаблон переменных окружения
│   ├── environment.yml        # conda-окружение mlops26
│   └── requirements.txt       # Python-зависимости
├── notebooks/
│   ├── 01_training.ipynb      # baseline: S3, train/test, метрики
│   ├── 02_pipeline.ipynb      # sklearn Pipeline и model.pkl
│   └── 03_mlflow.ipynb        # три запуска MLflow и сравнение
├── src/
│   ├── evaluate_pipeline.py   # оценка сохранённого Pipeline
│   ├── make_predictions.py    # CSV с предсказаниями для Streamlit
│   ├── pipeline.py            # ColumnTransformer + модель
│   ├── read_data.py           # чтение S3 / локального CSV
│   └── train_pipeline.py      # batch-обучение и сохранение артефактов
├── tests/                     # pytest без S3, Docker и полного обучения
├── app.py                     # Streamlit-анализ предсказаний
├── .gitignore
├── LICENSE
└── README.md
```

Файлы `env/.env`, `env/secretkeys.py`, `data/`, `models/`, `mlruns/` и `mlflow.db`
не коммитятся. Модель `models/model.pkl` создаётся при обучении.

## 3. Настройка S3 и переменных окружения

Создайте локальный файл из шаблона и заполните ключи:

```bash
cp env/.env.example env/.env
```

Поддерживаемые переменные:

| Переменная | Назначение |
|---|---|
| `ACCESS_KEY_ID` | Идентификатор ключа S3; также поддерживается `AWS_ACCESS_KEY_ID` |
| `SECRET_ACCESS_KEY` | Секретный ключ S3; также поддерживается `AWS_SECRET_ACCESS_KEY` |
| `S3_BUCKET` | Bucket, по умолчанию `mlops26-course-bucket` |
| `S3_KEY` | Ключ объекта, по умолчанию `prepared/listings.csv` |
| `S3_ENDPOINT_URL` | Endpoint, по умолчанию `https://storage.yandexcloud.net` |
| `DATA_PATH` | Необязательный путь к локальному CSV для fallback |
| `MODEL_PATH` | Необязательный путь к модели; по умолчанию `<корень>/models/model.pkl` |

Для локальных команд переменные можно загрузить в shell:

```bash
set -a
source env/.env
set +a
```

Python-модули также читают `env/.env` через `python-dotenv`. Реальные ключи в Git,
Dockerfile и `compose.yaml` не попадают: Compose передаёт их контейнерам через
`env_file: env/.env`.

## 4. Настройка окружения

### Conda

```bash
conda env create -f env/environment.yml
conda activate mlops26
python -m ipykernel install --user --name mlops26 --display-name "mlops26"
```

Запуск JupyterLab:

```bash
conda activate mlops26
jupyter lab notebooks/
```

Обновление зависимостей:

```bash
conda env update -f env/environment.yml --prune
```

### Виртуальное окружение без Conda

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r env/requirements.txt
```

## 5. Обучение и оценка

### Jupyter Notebook

```bash
conda activate mlops26
jupyter lab notebooks/
```

Ноутбуки запускаются последовательно сверху вниз:

- `01_training.ipynb` — чтение из S3, разделение train/test, преобразования,
  обучение baseline-модели и расчёт RMSE/MAE/R²;
- `02_pipeline.ipynb` — единый `sklearn.pipeline.Pipeline`, сохранение
  `models/model.pkl`, загрузка и предсказания без повторного обучения;
- `03_mlflow.ipynb` — эксперименты MLflow.

### Python batch-обучение

```bash
conda activate mlops26
python src/train_pipeline.py
```

Скрипт читает данные, обучает Pipeline, печатает метрики и сохраняет рядом:

- `model.pkl` — обученный `sklearn.pipeline.Pipeline`;
- `X_test.csv` — тестовые признаки;
- `y_test.csv` — тестовые ответы.

Каталог определяется переменной `MODEL_PATH`. По умолчанию это `models/`
в корне проекта.

Оценка сохранённого Pipeline без переобучения:

```bash
python src/evaluate_pipeline.py models/X_test.csv models/y_test.csv \
  --pipeline models/model.pkl
```

## 6. Docker Compose

Перед запуском создайте `env/.env` из шаблона и укажите действующие ключи S3.
Затем из **корня репозитория** выполните:

```bash
docker compose up --build
```

Compose выполняет два сервиса:

1. `train` — собирает образ, читает данные из S3, обучает Pipeline, печатает метрики,
   сохраняет `/app/models/model.pkl` в named volume `model_volume` и завершается с кодом 0;
2. `api` — запускается только после успешного завершения `train`, загружает готовый
   Pipeline из того же volume при старте и поднимает FastAPI на порту 8000.

Каталог `./data` монтируется в контейнер обучения read-only как `/app/data`.
Он нужен только для локального fallback; при успешном чтении из S3 не используется.

Обучение отдельно:

```bash
docker compose up --build train
```

Проверка API после запуска:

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

Интерактивная документация: <http://localhost:8000/docs>.

Остановка:

```bash
docker compose down
```

Volume с моделью сохраняется между запусками. Команда `docker compose down -v`
удаляет его вместе с обученной моделью.

## 7. MLflow, тесты, CI и Streamlit

### 7.1 MLflow

`notebooks/03_mlflow.ipynb` использует MLflow как Python-библиотеку:

- логирует гиперпараметры `n_estimators`, `learning_rate`, `max_depth`;
- логирует RMSE, MAE и R² на тестовой выборке;
- сохраняет обученный Pipeline как артефакт;
- выполняет три запуска с разными параметрами;
- сравнивает результаты через `mlflow.search_runs()` и загружает лучший Pipeline.

Эксперименты записываются в локальную SQLite-базу `mlflow.db` в корне проекта.
Отдельный MLflow-сервер не нужен. Опциональный UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 7.2 Тесты

```bash
python -m pytest tests/ -v
```

Тесты используют маленький синтетический DataFrame и mock S3. Полное обучение,
реальные ключи, Docker и работающий API не требуются.

- `tests/test_data.py` — подготовка признаков и fallback чтения;
- `tests/test_pipeline.py` — преобразования, количество предсказаний,
  неизвестные категории и pickle round-trip;
- `tests/test_api.py` — `POST /predict` через FastAPI `TestClient`.

### 7.3 CI

`.github/workflows/tests.yml` запускается на `push` и `pull_request`: устанавливает
Python 3.11 и зависимости из `env/requirements.txt`, затем выполняет pytest.
Docker, S3-секреты, MLflow-сервер и полное обучение в CI не используются.

### 7.4 Streamlit

Подготовить CSV с предсказаниями из сохранённой модели и тестовой выборки:

```bash
python src/make_predictions.py
```

По умолчанию результат сохраняется в `data/predictions.csv`. Пути можно изменить:

```bash
python src/make_predictions.py \
  --model models/model.pkl \
  --features models/X_test.csv \
  --output data/predictions.csv
```

Запуск с загрузкой CSV через sidebar:

```bash
streamlit run app.py
```

Можно сразу передать подготовленный CSV при запуске:

```bash
streamlit run app.py -- --base data/predictions.csv
```

Для сравнения двух файлов:

```bash
streamlit run app.py -- \
  --base data/base_predictions.csv \
  --new data/new_predictions.csv
```

Аргументы приложения указываются после разделителя `--`. Загруженный через sidebar
файл имеет приоритет над соответствующим CLI-аргументом.

Приложение:

- принимает CSV с предсказаниями (`prediction`, `predictions`, `predicted`,
  `y_pred`, `price` или первая числовая колонка);
- показывает число объектов, статистики и распределение предсказаний;
- строит гистограммы, box plot, эмпирическую функцию распределения
  и квантильные кривые;
- сравнивает базовую и новую выборки по распределению;
- без загруженных файлов использует демонстрационные данные.

## 8. Зависимости

Основные библиотеки:

- `pandas`, `numpy` — работа с данными;
- `scikit-learn` — Pipeline, предобработка, модель и метрики;
- `boto3`, `botocore` — чтение из S3;
- `fastapi`, `uvicorn` — API;
- `mlflow` — эксперименты;
- `pytest`, `httpx` — тесты;
- `streamlit` — интерфейс анализа;
- `jupyterlab`, `ipykernel` — ноутбуки.

Полный список находится в `env/requirements.txt`.
