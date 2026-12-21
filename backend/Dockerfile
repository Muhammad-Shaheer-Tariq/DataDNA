FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /usr/local/bin/uv
WORKDIR /app
ENV PATH="/app/backend/.venv/bin:$PATH" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
COPY backend/pyproject.toml backend/uv.lock backend/
RUN uv sync --project backend --locked --no-install-project
COPY backend/src backend/src
COPY backend/api backend/api
COPY params.yaml .
RUN uv sync --project backend --locked && useradd -m demo && chown demo /app
USER demo
EXPOSE 8000
CMD ["python","-m","uvicorn","api.main:app","--app-dir","backend","--host","0.0.0.0"]
