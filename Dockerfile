FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install ".[caso]"

FROM base AS dev
RUN pip install ".[dev,caso]"
COPY tests/ tests/
CMD ["pytest", "-v"]

FROM dev AS notebook
RUN pip install ".[notebook]"
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", \
     "--ServerApp.root_dir=/app/notebooks"]

FROM base AS runtime
ENTRYPOINT ["psi-lab1", "--salida", "/out"]