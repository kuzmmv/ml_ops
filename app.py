"""Streamlit-приложение для анализа результатов инференса модели.

Запуск:
    streamlit run app.py

Приложение принимает CSV с предсказаниями (колонка prediction / predictions /
predicted / y_pred / price либо первая числовая), показывает число объектов,
статистики и распределение предсказаний, а также сравнивает базовую и новую
выборки по распределению. Без загруженных файлов работает на демо-данных.
"""

import numpy as np
import pandas as pd
import streamlit as st

PREDICTION_COLUMN_CANDIDATES = ["prediction", "predictions", "predicted", "y_pred", "price"]
HIST_BINS = 30

st.set_page_config(page_title="Анализ предсказаний", layout="wide")


def detect_prediction_column(df: pd.DataFrame) -> str | None:
    for column in PREDICTION_COLUMN_CANDIDATES:
        if column in df.columns and pd.api.types.is_numeric_dtype(df[column]):
            return column
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    return numeric_columns[0] if len(numeric_columns) else None


def load_predictions(uploaded_file) -> pd.Series | None:
    df = pd.read_csv(uploaded_file)
    column = detect_prediction_column(df)
    if column is None:
        st.error(f"В файле `{uploaded_file.name}` нет числовой колонки с предсказаниями.")
        return None
    st.caption(f"Файл `{uploaded_file.name}`: используется колонка `{column}`.")
    return df[column].dropna().astype(float)


def demo_predictions(seed: int, shift: float = 0.0) -> pd.Series:
    rng = np.random.default_rng(seed)
    values = np.concatenate([
        rng.normal(150 + shift, 40, 700),
        rng.normal(320 + shift, 60, 300),
    ])
    return pd.Series(values.round(2), name="prediction")


def stats_frame(samples: dict[str, pd.Series]) -> pd.DataFrame:
    rows = {}
    for name, series in samples.items():
        rows[name] = {
            "Число объектов": len(series),
            "Среднее": series.mean(),
            "Стандартное отклонение": series.std(),
            "Минимум": series.min(),
            "25%": series.quantile(0.25),
            "Медиана": series.median(),
            "75%": series.quantile(0.75),
            "Максимум": series.max(),
        }
    return pd.DataFrame(rows).round(2)


def histogram_frame(samples: dict[str, pd.Series]) -> pd.DataFrame:
    """Гистограммы на общих бинах, нормированные на долю объектов."""
    combined = pd.concat(samples.values())
    bins = np.linspace(combined.min(), combined.max(), HIST_BINS + 1)
    labels = [f"{bins[i]:.0f}–{bins[i + 1]:.0f}" for i in range(HIST_BINS)]
    frame = {}
    for name, series in samples.items():
        counts, _ = np.histogram(series, bins=bins)
        frame[name] = counts / max(len(series), 1)
    return pd.DataFrame(frame, index=labels)


st.title("Анализ предсказаний модели")
st.write(
    "Загрузите CSV с предсказаниями модели (например, ответы `POST /predict`, "
    "сохранённые в колонку `prediction`). Без файлов показываются демо-данные."
)

st.sidebar.header("Данные")
base_file = st.sidebar.file_uploader("Базовая выборка (CSV)", type="csv", key="base")
new_file = st.sidebar.file_uploader("Новая выборка (CSV)", type="csv", key="new")

samples: dict[str, pd.Series] = {}
if base_file is not None:
    series = load_predictions(base_file)
    if series is not None:
        samples["Базовая"] = series
if new_file is not None:
    series = load_predictions(new_file)
    if series is not None:
        samples["Новая"] = series

if not samples:
    st.info("Файлы не загружены — показаны сгенерированные демо-данные.")
    samples = {
        "Базовая": demo_predictions(seed=42),
        "Новая": demo_predictions(seed=43, shift=25.0),
    }

st.subheader("Статистики выборок")
st.dataframe(stats_frame(samples), width="stretch")

st.subheader("Распределение предсказаний")
for name, series in samples.items():
    st.markdown(f"**{name} выборка**")
    st.bar_chart(histogram_frame({name: series}), y_label="доля объектов")

if len(samples) == 2:
    st.subheader("Сравнение базовой и новой выборок")
    names = list(samples)
    st.bar_chart(histogram_frame(samples), y_label="доля объектов")

    base_stats = samples[names[0]].describe()
    new_stats = samples[names[1]].describe()
    comparison = pd.DataFrame({"Базовая": base_stats, "Новая": new_stats})
    comparison["Разница"] = comparison["Новая"] - comparison["Базовая"]
    st.dataframe(comparison.round(2), width="stretch")

    mean_shift = samples[names[1]].mean() - samples[names[0]].mean()
    base_mean = samples[names[0]].mean()
    if base_mean and abs(mean_shift) / abs(base_mean) > 0.1:
        st.warning(
            f"Среднее предсказаний сместилось на {mean_shift:.2f} "
            f"({mean_shift / base_mean:+.1%}) — возможен дрейф данных."
        )
    else:
        st.success("Заметного смещения распределения предсказаний не обнаружено.")
