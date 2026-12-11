# unstall gateway image (CPU only; the engine runs in its own container)
FROM python:3.12-slim

RUN useradd --create-home --uid 10001 unstall && mkdir /data && chown unstall /data
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY unstall ./unstall
RUN pip install --no-cache-dir ".[gateway,redis]"

USER unstall
ENV UNSTALL_STORE_PATH=/data/unstall.db UNSTALL_PORT=9000 PYTHONUNBUFFERED=1
EXPOSE 9000
VOLUME ["/data"]
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:9000/healthz', timeout=2)" || exit 1
ENTRYPOINT ["unstall", "serve"]
