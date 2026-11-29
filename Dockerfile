FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/Romaxa55/pa14-ml-container"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

WORKDIR /app

# обучаться от root незачем
RUN groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid appuser --no-create-home --shell /usr/sbin/nologin appuser

# сначала зависимости, чтобы слой кешировался, пока requirements.txt не трогаем
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY train.py docker-entrypoint.sh ./
# датасет по умолчанию, при запуске папку data всё равно монтируем поверх (ro)
COPY data/ ./data/
RUN mkdir -p out && chown appuser:appuser out && chmod 755 docker-entrypoint.sh

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["python", "train.py"]
