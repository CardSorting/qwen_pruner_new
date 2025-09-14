# Docker Files Overview

This directory contains Docker configurations for the Qwen Model Pruner with RTX PRO 6000 Blackwell optimization.

## 📁 **Available Docker Files:**

### 🚀 **Primary (Recommended)**
- **`Dockerfile.dockerhub`** - **USE THIS ONE** - Optimized for Docker Hub deployment
  - Size: 1.98GB (optimized)
  - CUDA 12.1 with latest PyTorch
  - RTX PRO 6000 Blackwell support
  - Non-root user for security
  - Health check included

### 🔧 **Alternative**
- **`Dockerfile.blackwell`** - Multi-stage build version
  - Larger size but more comprehensive
  - Same CUDA support as Docker Hub version
  - Use only if you need the multi-stage approach

### 📋 **Legacy (Updated)**
- **`Dockerfile`** - Updated with Blackwell optimizations
  - Kept for compatibility
  - Same features as Docker Hub version

## 🚀 **Quick Start:**

### Deploy to Docker Hub:
```bash
./deploy_dockerhub.sh
```

### Use the Container:
```bash
docker pull eggcellent1/qwen-pruner-blackwell:latest
docker run --gpus all --rm eggcellent1/qwen-pruner-blackwell:latest python test_cuda_blackwell.py
```

## 📝 **Notes:**
- All Docker files now support RTX PRO 6000 Blackwell (compute capability 9.0)
- CUDA compatibility issues have been resolved
- Use `Dockerfile.dockerhub` for new deployments
- The container is available at: `eggcellent1/qwen-pruner-blackwell:latest`