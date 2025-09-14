#!/bin/bash

# Balanced build script with dependency options
# Provides fast builds while maintaining application functionality

set -e

# Configuration
IMAGE_NAME="qwen-pruner-balanced"
VERSION="latest"
DOCKERFILE="Dockerfile.blackwell"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
NC='\033[0m' # No Color

echo -e "${BLUE}🚀 Balanced Build for Qwen Pruner Blackwell Edition${NC}"
echo -e "${PURPLE}   Essential dependencies + optional packages${NC}"
echo "=" * 60

# Enable Docker BuildKit
export DOCKER_BUILDKIT=1
export COMPOSE_DOCKER_CLI_BUILD=1
export BUILDKIT_PROGRESS=plain

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo -e "${RED}❌ Docker is not running. Please start Docker and try again.${NC}"
    exit 1
fi

# Ask user for build preference
echo -e "${YELLOW}Choose build type:${NC}"
echo -e "${YELLOW}1. Essential only (fastest - ~60-90 seconds)${NC}"
echo -e "${YELLOW}2. Essential + optional (balanced - ~90-150 seconds)${NC}"
echo -e "${YELLOW}3. Full dependencies (complete - ~150-300 seconds)${NC}"
echo ""
read -p "Enter choice (1-3): " choice

case $choice in
    1)
        BUILD_TYPE="essential"
        TAG_SUFFIX="-essential"
        echo -e "${BLUE}🏗️  Building with essential dependencies only${NC}"
        ;;
    2)
        BUILD_TYPE="balanced"
        TAG_SUFFIX="-balanced"
        echo -e "${BLUE}🏗️  Building with essential + optional dependencies${NC}"
        ;;
    3)
        BUILD_TYPE="full"
        TAG_SUFFIX="-full"
        echo -e "${BLUE}🏗️  Building with all dependencies${NC}"
        ;;
    *)
        echo -e "${RED}Invalid choice. Defaulting to balanced build.${NC}"
        BUILD_TYPE="balanced"
        TAG_SUFFIX="-balanced"
        ;;
esac

# Full image name
FULL_IMAGE_NAME="${IMAGE_NAME}${TAG_SUFFIX}:${VERSION}"

echo -e "${BLUE}📄 Using Dockerfile: ${DOCKERFILE}${NC}"
echo -e "${BLUE}⚡ Docker BuildKit: ENABLED${NC}"

# Build start time
BUILD_START=$(date +%s)

# Build with appropriate optimizations
echo -e "${YELLOW}📦 Building with ${BUILD_TYPE} dependencies...${NC}"

if [ "$BUILD_TYPE" = "essential" ]; then
    # Essential only - skip optional dependencies
    docker build \
        --platform linux/amd64 \
        --file "${DOCKERFILE}" \
        --tag "${FULL_IMAGE_NAME}" \
        --build-arg BUILDKIT_INLINE_CACHE=1 \
        --build-arg SKIP_OPTIONAL=true \
        --cache-from "${FULL_IMAGE_NAME}" \
        --cache-from python:3.10-slim \
        --cache-from nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 \
        --progress=plain \
        .
else
    # Balanced or full - include all dependencies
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
fi

# Calculate build time
BUILD_END=$(date +%s)
BUILD_TIME=$((BUILD_END - BUILD_START))

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✅ ${BUILD_TYPE} build completed in ${BUILD_TIME} seconds!${NC}"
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

# Test the image
echo -e "${YELLOW}🧪 Testing the image...${NC}"

# Test 1: Basic functionality
echo -e "${BLUE}Test 1: Basic Python functionality${NC}"
docker run --rm "${FULL_IMAGE_NAME}" python --version

# Test 2: PyTorch import
echo -e "${BLUE}Test 2: PyTorch import${NC}"
docker run --rm "${FULL_IMAGE_NAME}" python -c "import torch; print(f'PyTorch version: {torch.__version__}')"

# Test 3: Essential dependencies
echo -e "${BLUE}Test 3: Essential dependencies${NC}"
docker run --rm "${FULL_IMAGE_NAME}" python -c "
import numpy as np
import psutil
import transformers
import diffusers
import tqdm
print('✅ All essential dependencies available')
"

# Test 4: Optional dependencies (if included)
if [ "$BUILD_TYPE" != "essential" ]; then
    echo -e "${BLUE}Test 4: Optional dependencies${NC}"
    docker run --rm "${FULL_IMAGE_NAME}" python -c "
try:
    import matplotlib
    import seaborn
    import datasets
    import evaluate
    print('✅ All optional dependencies available')
except ImportError as e:
    print(f'⚠️  Some optional dependencies missing: {e}')
"
fi

# Test 5: Application help
echo -e "${BLUE}Test 5: Application functionality${NC}"
docker run --rm "${FULL_IMAGE_NAME}" python unified_pruner.py --help

echo ""
echo -e "${GREEN}🎉 ${BUILD_TYPE} build completed successfully!${NC}"
echo -e "${GREEN}📊 Build time: ${BUILD_TIME} seconds${NC}"
echo -e "${GREEN}📏 Image size: ${IMAGE_SIZE}${NC}"
echo ""
echo -e "${BLUE}🚀 Build type: ${BUILD_TYPE}${NC}"
echo -e "${BLUE}   - Essential: numpy, psutil, transformers, diffusers, tqdm${NC}"
if [ "$BUILD_TYPE" != "essential" ]; then
    echo -e "${BLUE}   - Optional: matplotlib, seaborn, datasets, evaluate${NC}"
fi
echo ""
echo -e "${PURPLE}💡 This image maintains all core functionality while optimizing build speed!${NC}"
