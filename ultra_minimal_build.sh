#!/bin/bash

# Ultra-minimal build script for maximum speed
# Uses minimal dependencies and aggressive optimizations

set -e

# Configuration
IMAGE_NAME="qwen-pruner-minimal"
VERSION="latest"
DOCKERFILE="Dockerfile.ultra_fast"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
NC='\033[0m' # No Color

echo -e "${BLUE}🚀 Ultra-Minimal Build for Maximum Speed${NC}"
echo -e "${PURPLE}   Minimal dependencies, maximum performance${NC}"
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

echo -e "${BLUE}🏗️  Building minimal image: ${FULL_IMAGE_NAME}${NC}"
echo -e "${BLUE}📄 Using Dockerfile: ${DOCKERFILE}${NC}"
echo -e "${BLUE}⚡ Ultra-fast optimizations enabled${NC}"

# Build start time
BUILD_START=$(date +%s)

# Ultra-minimal build
echo -e "${YELLOW}📦 Building with minimal dependencies...${NC}"
docker build \
    --platform linux/amd64 \
    --file "${DOCKERFILE}" \
    --tag "${FULL_IMAGE_NAME}" \
    --build-arg BUILDKIT_INLINE_CACHE=1 \
    --cache-from "${FULL_IMAGE_NAME}" \
    --cache-from python:3.10-slim \
    --cache-from nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 \
    --progress=plain \
    .

# Calculate build time
BUILD_END=$(date +%s)
BUILD_TIME=$((BUILD_END - BUILD_START))

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✅ Minimal build completed in ${BUILD_TIME} seconds!${NC}"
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

# Quick test
echo -e "${YELLOW}🧪 Quick test...${NC}"
docker run --rm "${FULL_IMAGE_NAME}" python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

echo ""
echo -e "${GREEN}🎉 Ultra-minimal build completed!${NC}"
echo -e "${GREEN}📊 Build time: ${BUILD_TIME} seconds${NC}"
echo -e "${GREEN}📏 Image size: ${IMAGE_SIZE}${NC}"
echo ""
echo -e "${BLUE}🚀 Speed optimizations:${NC}"
echo -e "${BLUE}   - Minimal dependencies (5 packages vs 10+)${NC}"
echo -e "${BLUE}   - Pre-built PyTorch wheels only${NC}"
echo -e "${BLUE}   - No compilation required${NC}"
echo -e "${BLUE}   - Reduced build context${NC}"
echo -e "${BLUE}   - Advanced Docker BuildKit caching${NC}"
echo ""
echo -e "${YELLOW}⚠️  Note: This minimal version excludes:${NC}"
echo -e "${YELLOW}   - matplotlib, seaborn (visualization)${NC}"
echo -e "${YELLOW}   - datasets, evaluate (evaluation)${NC}"
echo -e "${YELLOW}   - Additional utility packages${NC}"
echo ""
echo -e "${PURPLE}💡 Use this for fastest builds, full version for complete features${NC}"
