FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 AUTO_INGEST_ON_EMPTY=true
ENV INGEST_INTERVAL_HOURS=24 INGEST_CHECK_SECONDS=3600 INGEST_STALE_RUNNING_MINUTES=1 INGEST_ERROR_RETRY_HOURS=6
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 10000
CMD ["sh","-c","python boot.py && exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
