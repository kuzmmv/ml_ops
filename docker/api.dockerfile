FROM python:3.11-slim

WORKDIR /app

COPY env/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY docker/api.py ./api.py

ENV PYTHONUNBUFFERED=1
ENV MODEL_PATH=/app/models/model.pkl

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
