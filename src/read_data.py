"""
Чтение данных из S3 или локальной копии.
Переменные окружения (можно задать через env/.env):
    ACCESS_KEY_ID / AWS_ACCESS_KEY_ID
    SECRET_ACCESS_KEY / AWS_SECRET_ACCESS_KEY
    S3_BUCKET
    S3_KEY
    S3_ENDPOINT_URL
    DATA_PATH — путь к локальному CSV для fallback
"""

import os
from io import BytesIO
from pathlib import Path
from time import monotonic

import boto3
import pandas as pd
import urllib3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, ReadTimeoutError as BotoReadTimeout
from dotenv import load_dotenv
from pandas import DataFrame
from pandas.io.parsers import TextFileReader

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_DIR = _PROJECT_ROOT / "env"
load_dotenv(_ENV_DIR / ".env", override=False)

S3_BUCKET = os.environ.get("S3_BUCKET", "mlops26-course-bucket")
S3_KEY = os.environ.get("S3_KEY", "prepared/listings.csv")
S3_ENDPOINT_URL = os.environ.get(
    "S3_ENDPOINT_URL", "https://storage.yandexcloud.net"
)
DATA_PATH = os.environ.get("DATA_PATH")

# Для небольшого CSV: обычный S3 успевает ответить, а медленный/недоступный
# endpoint не блокирует обучение бесконечно перед переходом к локальной копии.
S3_CONNECT_TIMEOUT = 3
S3_READ_TIMEOUT = 10
S3_TOTAL_TIMEOUT = 30


def _default_local_path() -> Path:
    if DATA_PATH:
        configured_path = Path(DATA_PATH).expanduser()
        if configured_path.is_absolute():
            return configured_path
        return _PROJECT_ROOT / configured_path
    return _PROJECT_ROOT / "data" / "train.csv"


def _get_s3_client():
    access_key = (
        os.environ.get("ACCESS_KEY_ID") or os.environ.get("AWS_ACCESS_KEY_ID")
    )
    secret_key = (
        os.environ.get("SECRET_ACCESS_KEY")
        or os.environ.get("AWS_SECRET_ACCESS_KEY")
    )
    if not access_key or not secret_key:
        raise RuntimeError(
            "Не заданы ACCESS_KEY_ID / SECRET_ACCESS_KEY "
            "(или AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY)"
        )
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT_URL,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="ru-central1",
        config=Config(
            connect_timeout=S3_CONNECT_TIMEOUT,
            read_timeout=S3_READ_TIMEOUT,
            retries={"max_attempts": 1},
        ),
    )


def read_s3_csv(
        bucket: str | None = None,
        key: str | None = None
) -> DataFrame | TextFileReader:
    bucket = bucket or S3_BUCKET
    key = key or S3_KEY
    s3 = _get_s3_client()
    response = s3.get_object(Bucket=bucket, Key=key)

    chunks = []
    started_at = monotonic()
    with response["Body"] as body:
        while True:
            chunk = body.read(64 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
            if monotonic() - started_at > S3_TOTAL_TIMEOUT:
                raise TimeoutError(
                    f"Превышено время чтения объекта S3: {S3_TOTAL_TIMEOUT} с"
                )

    return pd.read_csv(BytesIO(b"".join(chunks)), dtype={"listing_id": "string"})


def read_data(
        bucket: str | None = None,
        key: str | None = None,
        local_path: Path | str | None = None,
) -> DataFrame | TextFileReader:
    local_path = Path(local_path) if local_path else _default_local_path()
    try:
        return read_s3_csv(bucket, key)
    except (BotoCoreError, ClientError, OSError, RuntimeError, TimeoutError,
            BotoReadTimeout, urllib3.exceptions.ReadTimeoutError) as exc:
        print(
            f"Ошибка чтения из S3 ({type(exc).__name__}). "
            f"Переходим к локальному файлу: {local_path}"
        )
        return pd.read_csv(local_path, dtype={"listing_id": "string"})
