FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY features ./features
RUN uv sync --frozen --no-dev --extra stream
ENV PATH="/app/.venv/bin:$PATH"
RUN useradd --create-home svc
USER svc
EXPOSE 8300
CMD ["pitfeat", "serve", "--port", "8300"]
