FROM python:3.11-slim

WORKDIR /app

COPY env/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

ENV PYTHONUNBUFFERED=1
ENV MODEL_PATH=/app/models/model.pkl

CMD ["python", "src/train_pipeline.py", "src/evaluate_pipeline.py"]
