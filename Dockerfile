# syntax=docker/dockerfile:1

# ---- Build stage ----
FROM --platform=linux/amd64 python:3.10-slim AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy requirements first for better caching
COPY requirements.txt ./

# Install PyTorch with CUDA support first (largest dependency)
# Using latest PyTorch 2.5.0 with CUDA 12.4 for RTX PRO 6000 Blackwell compatibility
RUN pip install --no-cache-dir torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 \
    --index-url https://download.pytorch.org/whl/cu124

# Install other dependencies
RUN pip install --no-cache-dir -r requirements.txt

# ---- Runtime stage ----
FROM --platform=linux/amd64 nvidia/cuda:12.4.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    PATH="/opt/venv/bin:$PATH"

# Install minimal runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv

# Fix python symlinks in virtual environment
RUN rm /opt/venv/bin/python /opt/venv/bin/python3 /opt/venv/bin/python3.10 && \
    ln -s /usr/bin/python3 /opt/venv/bin/python && \
    ln -s /usr/bin/python3 /opt/venv/bin/python3 && \
    ln -s /usr/bin/python3 /opt/venv/bin/python3.10

# Create cache directories and application directories
RUN mkdir -p /cache/huggingface /cache/torch /cache/transformers /app/model /app/output /app/models

WORKDIR /app

# Copy application code (this should be last for better caching)
COPY . .

# Default command
CMD ["/opt/venv/bin/python", "unified_pruner.py", "--help"]