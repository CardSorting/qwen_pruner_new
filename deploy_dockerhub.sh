#!/bin/bash

# Docker Hub deployment script for Qwen Pruner with RTX PRO 6000 Blackwell support
# This script builds and pushes the optimized container to Docker Hub

set -e

# Configuration
IMAGE_NAME="qwen-pruner-blackwell"
VERSION="latest"
DOCKERFILE="Dockerfile.dockerhub"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}🚀 Docker Hub Deployment for Qwen Pruner (RTX PRO 6000 Blackwell)${NC}"
echo "=" * 70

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

echo -e "${BLUE}🏗️  Building image: ${FULL_IMAGE_NAME}${NC}"
echo -e "${BLUE}📄 Using Dockerfile: ${DOCKERFILE}${NC}"

# Build the image with AMD64 platform
docker build --platform linux/amd64 -f "${DOCKERFILE}" -t "${FULL_IMAGE_NAME}" .

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✅ Build completed successfully!${NC}"
else
    echo -e "${RED}❌ Build failed!${NC}"
    exit 1
fi

# Show image details
echo -e "${BLUE}📊 Image details:${NC}"
docker images "${FULL_IMAGE_NAME}"

# Ask for confirmation before pushing
echo ""
echo -e "${YELLOW}🤔 Do you want to push this image to Docker Hub? (y/N)${NC}"
read -r response
if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
    echo -e "${BLUE}🚀 Pushing image to Docker Hub...${NC}"
    docker push "${FULL_IMAGE_NAME}"
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}🎉 Successfully pushed to Docker Hub!${NC}"
        echo ""
        echo -e "${GREEN}🐳 To use this image:${NC}"
        echo -e "${GREEN}   docker pull ${FULL_IMAGE_NAME}${NC}"
        echo ""
        echo -e "${GREEN}🚀 To run with GPU support:${NC}"
        echo -e "${GREEN}   docker run --gpus all --rm \\${NC}"
        echo -e "${GREEN}     -v \$(pwd)/model:/app/model \\${NC}"
        echo -e "${GREEN}     -v \$(pwd)/output:/app/output \\${NC}"
        echo -e "${GREEN}     ${FULL_IMAGE_NAME} unified_pruner.py --help${NC}"
        echo ""
        echo -e "${GREEN}🔧 To test CUDA functionality:${NC}"
        echo -e "${GREEN}   docker run --gpus all --rm ${FULL_IMAGE_NAME} python test_cuda_blackwell.py${NC}"
    else
        echo -e "${RED}❌ Push failed!${NC}"
        exit 1
    fi
else
    echo -e "${YELLOW}⏭️  Skipping push. Image is available locally as: ${FULL_IMAGE_NAME}${NC}"
fi

echo ""
echo -e "${BLUE}🎯 Deployment script completed!${NC}"
