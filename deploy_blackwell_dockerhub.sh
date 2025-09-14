#!/bin/bash

# Optimized Docker Hub deployment script for Qwen Pruner Blackwell Edition
# This script builds and pushes the optimized Blackwell container to Docker Hub

set -e

# Configuration
IMAGE_NAME="qwen-pruner-blackwell"
VERSION="latest"
DOCKERFILE="Dockerfile.blackwell"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
NC='\033[0m' # No Color

echo -e "${BLUE}🚀 Optimized Docker Hub Deployment for Qwen Pruner Blackwell Edition${NC}"
echo -e "${PURPLE}   NVIDIA RTX PRO 6000 Blackwell Optimized${NC}"
echo "=" * 70

# Enable Docker BuildKit for faster builds
export DOCKER_BUILDKIT=1
export COMPOSE_DOCKER_CLI_BUILD=1

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo -e "${RED}❌ Docker is not running. Please start Docker and try again.${NC}"
    exit 1
fi

# Check if user is logged into Docker Hub
if ! docker info | grep -q "Username:"; then
    echo -e "${YELLOW}⚠️  Not logged into Docker Hub. Please run 'docker login' first.${NC}"
    echo "   docker login"
    exit 1
fi

# Get Docker Hub username
DOCKER_USERNAME=$(docker info | grep "Username:" | awk '{print $2}')
echo -e "${BLUE}📋 Docker Hub Username: ${DOCKER_USERNAME}${NC}"

# Full image name
FULL_IMAGE_NAME="${DOCKER_USERNAME}/${IMAGE_NAME}:${VERSION}"
TIMESTAMP_TAG="${DOCKER_USERNAME}/${IMAGE_NAME}:$(date +%Y%m%d-%H%M%S)"

echo -e "${BLUE}🏗️  Building optimized image: ${FULL_IMAGE_NAME}${NC}"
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
    --tag "${TIMESTAMP_TAG}" \
    --build-arg BUILDKIT_INLINE_CACHE=1 \
    --cache-from "${FULL_IMAGE_NAME}" \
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

# Ask for confirmation before pushing
echo ""
echo -e "${YELLOW}🤔 Do you want to push this image to Docker Hub? (y/N)${NC}"
read -r response
if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
    echo -e "${BLUE}🚀 Pushing images to Docker Hub...${NC}"
    
    # Push main tag
    echo -e "${YELLOW}📤 Pushing ${FULL_IMAGE_NAME}...${NC}"
    docker push "${FULL_IMAGE_NAME}"
    
    # Push timestamp tag
    echo -e "${YELLOW}📤 Pushing ${TIMESTAMP_TAG}...${NC}"
    docker push "${TIMESTAMP_TAG}"
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}🎉 Successfully pushed to Docker Hub!${NC}"
        echo ""
        echo -e "${GREEN}🐳 To pull and use this image:${NC}"
        echo -e "${GREEN}   docker pull ${FULL_IMAGE_NAME}${NC}"
        echo ""
        echo -e "${GREEN}🚀 To run with GPU support:${NC}"
        echo -e "${GREEN}   docker run --gpus all --rm \\${NC}"
        echo -e "${GREEN}     -v \$(pwd)/models:/app/models \\${NC}"
        echo -e "${GREEN}     -v \$(pwd)/output:/app/output \\${NC}"
        echo -e "${GREEN}     ${FULL_IMAGE_NAME} unified_pruner.py --help${NC}"
        echo ""
        echo -e "${GREEN}🔧 To test CUDA functionality:${NC}"
        echo -e "${GREEN}   docker run --gpus all --rm ${FULL_IMAGE_NAME} python -c \"import torch; print(f'CUDA: {torch.cuda.is_available()}')\"${NC}"
        echo ""
        echo -e "${GREEN}📊 Build performance:${NC}"
        echo -e "${GREEN}   - Build time: ${BUILD_TIME} seconds${NC}"
        echo -e "${GREEN}   - Image size: ${IMAGE_SIZE}${NC}"
        echo -e "${GREEN}   - Optimizations: Multi-stage, BuildKit, Layer caching${NC}"
    else
        echo -e "${RED}❌ Push failed!${NC}"
        exit 1
    fi
else
    echo -e "${YELLOW}⏭️  Skipping push. Images are available locally:${NC}"
    echo -e "${YELLOW}   - ${FULL_IMAGE_NAME}${NC}"
    echo -e "${YELLOW}   - ${TIMESTAMP_TAG}${NC}"
fi

echo ""
echo -e "${BLUE}🎯 Blackwell deployment script completed!${NC}"
echo -e "${PURPLE}💡 This image is optimized for NVIDIA RTX PRO 6000 Blackwell architecture${NC}"
