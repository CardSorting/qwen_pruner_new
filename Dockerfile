# syntax=docker/dockerfile:1
# Streamlined SDXL Pruner with Integrated Worker System
# Direct incorporation without complexity overhead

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
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy and install requirements
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        torch==2.4.0 \
        torchvision==0.19.0 \
        torchaudio==2.4.0 \
        --extra-index-url https://download.pytorch.org/whl/cu121 \
    && pip install --no-cache-dir -r requirements.txt

# Runtime stage
FROM --platform=linux/amd64 nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    CUDA_VISIBLE_DEVICES=0 \
    # Worker system environment
    TENSOR_WORKERS=4 \
    BATCH_WORKERS=8 \
    MEMORY_WORKERS=2 \
    CUDA_WORKERS=2

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment
COPY --from=builder /opt/venv /opt/venv

# Fix python symlinks
RUN rm -f /opt/venv/bin/python /opt/venv/bin/python3 /opt/venv/bin/python3.10 && \
    ln -s /usr/bin/python3 /opt/venv/bin/python && \
    ln -s /usr/bin/python3 /opt/venv/bin/python3 && \
    ln -s /usr/bin/python3 /opt/venv/bin/python3.10

# Create directories
RUN mkdir -p /app/model /app/output /cache

# Create Jupyter configuration directory and configure Jupyter for remote access
RUN mkdir -p /root/.jupyter && \
    echo "c.NotebookApp.ip = '0.0.0.0'" > /root/.jupyter/jupyter_notebook_config.py && \
    echo "c.NotebookApp.port = 8888" >> /root/.jupyter/jupyter_notebook_config.py && \
    echo "c.NotebookApp.open_browser = False" >> /root/.jupyter/jupyter_notebook_config.py && \
    echo "c.NotebookApp.allow_root = True" >> /root/.jupyter/jupyter_notebook_config.py && \
    echo "c.NotebookApp.token = ''" >> /root/.jupyter/jupyter_notebook_config.py && \
    echo "c.NotebookApp.password = ''" >> /root/.jupyter/jupyter_notebook_config.py && \
    echo "c.NotebookApp.disable_check_xsrf = True" >> /root/.jupyter/jupyter_notebook_config.py

WORKDIR /app

# Copy core application files
COPY sdxl_pruner_refactored.py ./
COPY tensor_processor.py ./
COPY memory_manager.py ./
COPY batch_scheduler.py ./
COPY performance_monitor.py ./
COPY optimization_config.py ./

# Copy integrated worker system files
COPY worker_types.py ./
COPY priority_queue.py ./
COPY worker_pool_config.py ./
COPY worker_pool.py ./
COPY queue_worker_manager_core.py ./
COPY worker_convenience.py ./
COPY queue_worker_manager.py ./
COPY worker_system_startup.py ./
COPY worker_pool_coordinator.py ./
COPY worker_monitor.py ./

# Copy essential utilities
COPY logger.py ./
COPY model_utils.py ./
COPY memory_utils.py ./

# Copy startup script
COPY startup_streamlined.sh ./
RUN chmod +x startup_streamlined.sh

# Create non-root user
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app /cache && \
    chmod -R 755 /app

USER appuser

EXPOSE 8888

# Simple health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

# Default command
CMD ["./startup_streamlined.sh"]
