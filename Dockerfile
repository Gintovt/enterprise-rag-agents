FROM python:3.12-slim AS builder
WORKDIR /service
RUN pip install --no-cache-dir uv==0.14.0
COPY pyproject.toml uv.lock ./

FROM builder AS api-deps
RUN uv sync --locked --no-default-groups --no-install-project --no-cache --no-python-downloads

FROM builder AS ui-deps
RUN uv sync --locked --only-group ui --no-cache --no-python-downloads

FROM python:3.12-slim AS runtime
ENV PATH="/service/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /service
RUN useradd --system --create-home --uid 10001 rag && mkdir data && chown rag data
USER rag

FROM runtime AS ui
COPY --from=ui-deps /service/.venv /service/.venv
COPY app/__init__.py app/models.py app/ui.py app/ui_client.py ./app/
COPY .streamlit/config.toml ./.streamlit/config.toml
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4).close()"]
CMD ["python", "-m", "streamlit", "run", "app/ui.py", "--server.address=0.0.0.0"]

FROM runtime AS api
COPY --from=api-deps /service/.venv /service/.venv
COPY app/ ./app/
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4).close()"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--limit-concurrency", "32"]
