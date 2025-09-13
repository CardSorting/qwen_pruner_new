# syntax=docker/dockerfile:1

# ---- CPU runtime (default) ----
FROM python:3.10-slim-bullseye AS runtime-cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    TRANSFORMERS_CACHE=/cache/transformers

WORKDIR /app

# System deps kept minimal for smaller image
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ca-certificates \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first for better layer caching
COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

# Copy the rest of the source
COPY . .

# Create non-root user for safety
RUN useradd -m -u 1000 appuser && \
    mkdir -p /cache && chown -R appuser:appuser /app /cache
USER appuser

# Default help; override at runtime with your command
CMD ["python", "unified_pruner.py", "--help"]


# ---- GPU runtime (CUDA 12.1 + cuDNN8) ----
# Build with: docker build --target runtime-gpu -t qwen-pruner:gpu .
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS runtime-gpu

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    TRANSFORMERS_CACHE=/cache/transformers

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    git \
    ca-certificates \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Install CUDA-enabled PyTorch first to match the CUDA base
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu121 \
      torch torchvision torchaudio

# Install the rest (excluding torch if present in requirements)
COPY requirements.txt ./
RUN awk 'tolower($0) !~ /^torch/ && $0 !~ /^#/' requirements.txt > /tmp/requirements.no_torch.txt && \
    python3 -m pip install --no-cache-dir -r /tmp/requirements.no_torch.txt

# Copy the rest of the source
COPY . .

# Create non-root user for safety
RUN useradd -m -u 1000 appuser && \
    mkdir -p /cache && chown -R appuser:appuser /app /cache
USER appuser

CMD ["python3", "unified_pruner.py", "--help"]


# ---- Default final image = CPU runtime ----
FROM runtime-cpu AS final

