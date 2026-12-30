FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Model weights are downloaded here on first start. Mount a volume to keep them.
ENV HF_HOME=/models PYTHONUNBUFFERED=1
RUN useradd --create-home app && mkdir /models && chown app /models

COPY engine engine
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=5m --start-interval=2s \
    CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
ENTRYPOINT ["python", "-m", "engine.server", "--host", "0.0.0.0"]
