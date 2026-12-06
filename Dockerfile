FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends xz-utils ca-certificates && rm -rf /var/lib/apt/lists/*
COPY source-bundle/ /tmp/source-bundle/
RUN cat /tmp/source-bundle/*.b64 | base64 -d > /tmp/source.tar.xz \
 && tar -xJf /tmp/source.tar.xz -C /tmp \
 && cp -a /tmp/gemma-inspector/. /app/ \
 && rm -rf /tmp/source-bundle /tmp/source.tar.xz /tmp/gemma-inspector \
 && pip install --no-cache-dir -r requirements.txt
EXPOSE 10000
CMD ["sh","-c","uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
