# Linux dev container for Triton interpret-mode kernel development.
# Native arm64 on Apple Silicon (Triton ships aarch64 Linux wheels) no x86 emulation.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git && \
    rm -rf /var/lib/apt/lists/*

# uv: fast installer + resolver. Static binary copied from the official image.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /work

# Build the env at /opt/venv, NOT under /work the `-v $PWD:/work` run-mount
# would otherwise shadow a venv living in /work.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH

# Install deps from pyproject (CPU torch + Triton). Interpret mode needs Triton
# importable, not a GPU.
COPY pyproject.toml uv.lock* ./
RUN uv sync

COPY . .

# Run kernels as pure Python on CPU. No CUDA required.
ENV TRITON_INTERPRET=1

CMD ["pytest", "-q"]
