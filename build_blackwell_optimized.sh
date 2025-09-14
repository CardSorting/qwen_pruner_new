#!/bin/bash

# Optimized Docker build script for Blackwell Workstation Edition
# This script uses Docker BuildKit and multi-stage build optimizations

set -e

echo "🚀 Starting optimized Blackwell Docker build..."

# Enable Docker BuildKit for faster builds
export DOCKER_BUILDKIT=1
export COMPOSE_DOCKER_CLI_BUILD=1

# Build with optimizations for Blackwell
echo "📦 Building with Docker BuildKit optimizations for NVIDIA RTX PRO 6000 Blackwell..."

docker build \
    --file Dockerfile.blackwell \
    --tag qwen-pruner-blackwell:latest \
    --tag qwen-pruner-blackwell:$(date +%Y%m%d-%H%M%S) \
    --build-arg BUILDKIT_INLINE_CACHE=1 \
    --cache-from qwen-pruner-blackwell:latest \
    --progress=plain \
    .

echo "✅ Blackwell build completed successfully!"
echo "🏷️  Image tagged as: qwen-pruner-blackwell:latest"
echo "💡 Build optimizations applied:"
echo "   - Multi-stage build with virtual environment"
echo "   - Docker BuildKit enabled for parallel processing"
echo "   - Layer caching optimized"
echo "   - Reduced build context"
echo "   - Latest PyTorch with CUDA 12.1 support"
echo "   - Optimized for NVIDIA RTX PRO 6000 Blackwell architecture"
echo ""
echo "🔧 To run the container:"
echo "   docker run --gpus all qwen-pruner-blackwell:latest"
