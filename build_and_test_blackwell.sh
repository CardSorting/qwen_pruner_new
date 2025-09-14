#!/bin/bash

# Quick build and test script for Blackwell Dockerfile
# This builds the image locally and tests it without pushing to Docker Hub

set -e

# Configuration
IMAGE_NAME="qwen-pruner-blackwell-local"
VERSION="latest"
DOCKERFILE="Dockerfile.blackwell"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
NC='\033[0m' # No Color

echo -e "${BLUE}🚀 Quick Build and Test for Qwen Pruner Blackwell Edition${NC}"
echo -e "${PURPLE}   Local build without Docker Hub push${NC}"
echo "=" * 60

# Enable Docker BuildKit for faster builds
export DOCKER_BUILDKIT=1
export COMPOSE_DOCKER_CLI_BUILD=1

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo -e "${RED}❌ Docker is not running. Please start Docker and try again.${NC}"
    exit 1
fi

# Full image name
FULL_IMAGE_NAME="${IMAGE_NAME}:${VERSION}"

echo -e "${BLUE}🏗️  Building image: ${FULL_IMAGE_NAME}${NC}"
echo -e "${BLUE}📄 Using Dockerfile: ${DOCKERFILE}${NC}"
echo -e "${BLUE}⚡ Docker BuildKit: ENABLED${NC}"

# Build start time
BUILD_START=$(date +%s)

# Build the image with optimizations
echo -e "${YELLOW}📦 Building with optimizations...${NC}"
docker build \
    --platform linux/amd64 \
    --file "${DOCKERFILE}" \
    --tag "${FULL_IMAGE_NAME}" \
    --build-arg BUILDKIT_INLINE_CACHE=1 \
    --progress=plain \
    .

# Calculate build time
BUILD_END=$(date +%s)
BUILD_TIME=$((BUILD_END - BUILD_START))

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✅ Build completed successfully in ${BUILD_TIME} seconds!${NC}"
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

# Test 1: Basic Python import
echo -e "${BLUE}Test 1: Basic Python functionality${NC}"
docker run --rm "${FULL_IMAGE_NAME}" python --version

# Test 2: PyTorch import
echo -e "${BLUE}Test 2: PyTorch import${NC}"
docker run --rm "${FULL_IMAGE_NAME}" python -c "import torch; print(f'PyTorch version: {torch.__version__}')"

# Test 3: CUDA availability (if GPU available)
echo -e "${BLUE}Test 3: CUDA availability${NC}"
docker run --rm "${FULL_IMAGE_NAME}" python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Test 4: Application help
echo -e "${BLUE}Test 4: Application help${NC}"
docker run --rm "${FULL_IMAGE_NAME}" python unified_pruner.py --help

echo ""
echo -e "${GREEN}🎉 All tests passed!${NC}"
echo ""
echo -e "${GREEN}📊 Build performance:${NC}"
echo -e "${GREEN}   - Build time: ${BUILD_TIME} seconds${NC}"
echo -e "${GREEN}   - Image size: ${IMAGE_SIZE}${NC}"
echo -e "${GREEN}   - Tests: All passed${NC}"
echo ""
echo -e "${BLUE}🚀 Ready for Docker Hub deployment!${NC}"
echo -e "${YELLOW}   Run: ./deploy_blackwell_dockerhub.sh${NC}"
echo ""
echo -e "${PURPLE}💡 This image is optimized for NVIDIA RTX PRO 6000 Blackwell architecture${NC}"
