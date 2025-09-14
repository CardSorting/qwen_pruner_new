#!/bin/bash

# Optimized Docker build script for faster builds
# This script uses Docker BuildKit and various optimizations to reduce build time

set -e

echo "🚀 Starting optimized Docker build..."

# Enable Docker BuildKit for faster builds
export DOCKER_BUILDKIT=1
export COMPOSE_DOCKER_CLI_BUILD=1

# Build with optimizations
echo "📦 Building with Docker BuildKit optimizations..."

docker build \
    --file Dockerfile.dockerhub \
    --tag qwen-pruner:latest \
    --tag qwen-pruner:$(date +%Y%m%d-%H%M%S) \
    --build-arg BUILDKIT_INLINE_CACHE=1 \
    --cache-from qwen-pruner:latest \
    --progress=plain \
    .

echo "✅ Build completed successfully!"
echo "🏷️  Image tagged as: qwen-pruner:latest"
echo "💡 Build time should be significantly reduced with these optimizations:"
echo "   - Docker BuildKit enabled"
echo "   - Layer caching optimized"
echo "   - Reduced build context"
echo "   - Combined RUN commands"
echo "   - Pre-built PyTorch wheels"
