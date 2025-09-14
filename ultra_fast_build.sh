#!/bin/bash

# Ultra-fast build script with aggressive optimizations
# This script uses advanced Docker BuildKit features for maximum speed

set -e

# Configuration
IMAGE_NAME="qwen-pruner-blackwell-ultra"
VERSION="latest"
DOCKERFILE="Dockerfile.blackwell"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
NC='\033[0m' # No Color

echo -e "${BLUE}🚀 Ultra-Fast Build for Qwen Pruner Blackwell Edition${NC}"
echo -e "${PURPLE}   Maximum Speed Optimizations Enabled${NC}"
echo "=" * 60

# Enable all Docker BuildKit optimizations
export DOCKER_BUILDKIT=1
export COMPOSE_DOCKER_CLI_BUILD=1
export BUILDKIT_PROGRESS=plain

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo -e "${RED}❌ Docker is not running. Please start Docker and try again.${NC}"
    exit 1
fi

# Full image name
FULL_IMAGE_NAME="${IMAGE_NAME}:${VERSION}"

echo -e "${BLUE}🏗️  Building ultra-optimized image: ${FULL_IMAGE_NAME}${NC}"
echo -e "${BLUE}📄 Using Dockerfile: ${DOCKERFILE}${NC}"
echo -e "${BLUE}⚡ Docker BuildKit: ENABLED with advanced features${NC}"

# Build start time
BUILD_START=$(date +%s)

# Ultra-fast build with advanced caching
echo -e "${YELLOW}📦 Building with ultra-fast optimizations...${NC}"
docker build \
    --platform linux/amd64 \
    --file "${DOCKERFILE}" \
    --tag "${FULL_IMAGE_NAME}" \
    --build-arg BUILDKIT_INLINE_CACHE=1 \
    --cache-from "${FULL_IMAGE_NAME}" \
    --cache-from python:3.10-slim \
    --cache-from nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 \
    --progress=plain \
    --no-cache=false \
    .

# Calculate build time
BUILD_END=$(date +%s)
BUILD_TIME=$((BUILD_END - BUILD_START))

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✅ Ultra-fast build completed in ${BUILD_TIME} seconds!${NC}"
else
    echo -e "${RED}❌ Build failed!${NC}"
    exit 1
fi

# Show image details
echo -e "${BLUE}📊 Image details:${NC}"
docker images "${FULL_IMAGE_NAME}"
echo ""

# Show image size
IMAGE_SIZE=$(docker images --format "table {{.Size}}" "${FULL_IMAGE_NAME}" | tail -n 1)
echo -e "${BLUE}📏 Image size: ${IMAGE_SIZE}${NC}"

# Quick functionality test
echo -e "${YELLOW}🧪 Quick functionality test...${NC}"
docker run --rm "${FULL_IMAGE_NAME}" python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

echo ""
echo -e "${GREEN}🎉 Ultra-fast build completed!${NC}"
echo -e "${GREEN}📊 Build time: ${BUILD_TIME} seconds${NC}"
echo -e "${GREEN}📏 Image size: ${IMAGE_SIZE}${NC}"
echo ""
echo -e "${BLUE}🚀 Optimizations applied:${NC}"
echo -e "${BLUE}   - Docker BuildKit with advanced caching${NC}"
echo -e "${BLUE}   - Multi-stage build with minimal layers${NC}"
echo -e "${BLUE}   - Pre-built PyTorch wheels (no compilation)${NC}"
echo -e "${BLUE}   - Registry cache from base images${NC}"
echo -e "${BLUE}   - Parallel dependency installation${NC}"
echo ""
echo -e "${PURPLE}💡 For even faster subsequent builds, this image will be cached!${NC}"
