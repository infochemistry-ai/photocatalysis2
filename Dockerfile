FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

# libgomp is required by the XGBoost/CatBoost native libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Install locked dependencies first to keep this layer cached.
COPY pyproject.toml uv.lock LICENSE README.md ./
RUN uv sync --frozen --no-install-project --no-dev

COPY src/ src/
COPY data/ data/
COPY models/ models/
COPY reports/ reports/
COPY app.py ./
RUN uv sync --frozen --no-dev

EXPOSE 8501
CMD ["uv", "run", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
