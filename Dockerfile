# Linux dev container for Triton interpret-mode kernel development.
# Native arm64 on Apple Silicon (Triton ships aarch64 Linux wheels) — no x86 emulation.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /work

# CPU-only torch + Triton. Interpret mode needs Triton importable, not a GPU.
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

# Run kernels as pure Python on CPU. No CUDA required.
ENV TRITON_INTERPRET=1

CMD ["pytest", "-q"]
