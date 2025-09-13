# syntax=docker/dockerfile:1

# ---- GPU runtime (CUDA 12.1 + cuDNN8) ----
ARG TARGETPLATFORM
FROM --platform=$TARGETPLATFORM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    TRANSFORMERS_CACHE=/cache/transformers

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Create cache directory
RUN mkdir -p /cache/huggingface /cache/torch /cache/transformers

# Install PyTorch with CUDA support
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Copy requirements and install other dependencies
COPY requirements.txt ./
RUN python3 -m pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Default command
CMD ["python3", "unified_pruner.py", "--help"]