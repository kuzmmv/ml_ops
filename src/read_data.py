"""
Чтение данных из S3 или локальной копии.
Переменные окружения (можно задать через env/.env):
    ACCESS_KEY_ID
    SECRET_ACCESS_KEY
    S3_BUCKET
    S3_KEY
    S3_ENDPOINT_URL
    JOIN_PATH
"""

import os
from pathlib import Path

import boto3
import pandas as pd
import urllib3
from botocore.exceptions import BotoCoreError, ClientError, ReadTimeoutError as BotoReadTimeout
from dotenv import load_dotenv
from pandas import DataFrame
from pandas.io.parsers import TextFileReader

_ENV_DIR = Path(__file__).resolve().parent.parent / "env"
load_dotenv(_ENV_DIR / ".env", override=False)

S3_BUCKET = os.environ.get("S3_BUCKET")
S3_KEY = os.environ.get("S3_KEY")
S3_ENDPOINT_URL = os.environ.get("S3_ENDPOINT_URL")
DATA_PATH = os.environ.get("DATA_PATH")


def _default_local_path() -> Path:
    if DATA_PATH:
        return Path.cwd().parent.joinpath(DATA_PATH)
    return Path("data/train.csv")


def _get_s3_client():
    access_key = os.environ.get("ACCESS_KEY_ID")
    secret_key = os.environ.get("SECRET_ACCESS_KEY")
    if not access_key or not secret_key:
        raise RuntimeError(
            "Не заданы AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY "
            "(или ACCESS_KEY_ID / SECRET_ACCESS_KEY)"
        )
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT_URL,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="ru-central1",
    )


def read_s3_csv(
        bucket: str | None = None,
        key: str | None = None
) -> DataFrame | TextFileReader:
    bucket = bucket or S3_BUCKET
    key = key or S3_KEY
    s3 = _get_s3_client()
    response = s3.get_object(Bucket=bucket, Key=key)
    with response["Body"] as body:
        return pd.read_csv(body, dtype={"listing_id": "string"})


def read_data(
        bucket: str | None = None,
        key: str | None = None,
        local_path: Path | str | None = None,
) -> DataFrame | TextFileReader:
    local_path = Path(local_path) if local_path else _default_local_path()
    try:
        return read_s3_csv(bucket, key)
    except (BotoCoreError, ClientError, OSError, TimeoutError, BotoReadTimeout,
            urllib3.exceptions.ReadTimeoutError) as exc:
        print(
            f"Ошибка чтения из S3 ({type(exc).__name__}). "
            f"Переходим к локальному файлу: {local_path}"
        )
        return pd.read_csv(local_path, dtype={"listing_id": "string"})
