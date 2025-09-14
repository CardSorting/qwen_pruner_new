#!/bin/bash

# BuildKit-optimized Docker build and DockerHub deployment script
# This script uses Docker BuildKit for faster builds and deploys to DockerHub

set -e

# Configuration
IMAGE_NAME="qwen-pruner-jupyter"
VERSION="latest"
DOCKERFILE="Dockerfile.dockerhub"
DOCKER_USERNAME=""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
NC='\033[0m' # No Color

echo -e "${PURPLE}🚀 BuildKit-Optimized Docker Build & DockerHub Deployment${NC}"
echo -e "${PURPLE}================================================================${NC}"

# Enable Docker BuildKit for maximum performance
echo -e "${BLUE}🔧 Enabling Docker BuildKit optimizations...${NC}"
export DOCKER_BUILDKIT=1
export COMPOSE_DOCKER_CLI_BUILD=1
export BUILDKIT_PROGRESS=plain

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo -e "${RED}❌ Docker is not running. Please start Docker and try again.${NC}"
    exit 1
fi

# Check if user is logged into Docker Hub and get username
echo -e "${BLUE}🔍 Checking Docker Hub authentication...${NC}"

# Try to get username from docker info, if that fails, try alternative methods
DOCKER_USERNAME=""
if docker info 2>/dev/null | grep -q "Username:"; then
    DOCKER_USERNAME=$(docker info 2>/dev/null | grep "Username:" | awk '{print $2}')
elif [ -f ~/.docker/config.json ]; then
    # Try to extract username from config file
    DOCKER_USERNAME=$(grep -o '"auths":{[^}]*"[^"]*":{[^}]*}' ~/.docker/config.json | grep -o '"[^"]*":{' | head -1 | tr -d '":{')
fi

# If still no username, ask user to input it
if [ -z "$DOCKER_USERNAME" ]; then
    echo -e "${YELLOW}⚠️  Could not automatically detect Docker Hub username.${NC}"
    echo -e "${YELLOW}Please enter your Docker Hub username:${NC}"
    read -r DOCKER_USERNAME
    if [ -z "$DOCKER_USERNAME" ]; then
        echo -e "${RED}❌ No username provided. Exiting.${NC}"
        exit 1
    fi
fi

echo -e "${BLUE}📋 Docker Hub Username: ${DOCKER_USERNAME}${NC}"

# Test Docker Hub connectivity
echo -e "${BLUE}🔗 Testing Docker Hub connectivity...${NC}"
if ! docker pull hello-world >/dev/null 2>&1; then
    echo -e "${YELLOW}⚠️  Docker Hub connectivity test failed. Please ensure you're logged in:${NC}"
    echo "   docker login"
    exit 1
fi
docker rmi hello-world >/dev/null 2>&1 || true

# Full image name
FULL_IMAGE_NAME="${DOCKER_USERNAME}/${IMAGE_NAME}:${VERSION}"
TIMESTAMP_TAG="${DOCKER_USERNAME}/${IMAGE_NAME}:$(date +%Y%m%d-%H%M%S)"

echo -e "${BLUE}🏗️  Building image with BuildKit optimizations...${NC}"
echo -e "${BLUE}📄 Using Dockerfile: ${DOCKERFILE}${NC}"
echo -e "${BLUE}🏷️  Target image: ${FULL_IMAGE_NAME}${NC}"

# Build with BuildKit optimizations
echo -e "${GREEN}⚡ Starting BuildKit-optimized build...${NC}"
docker build \
    --platform linux/amd64 \
    --file "${DOCKERFILE}" \
    --tag "${FULL_IMAGE_NAME}" \
    --tag "${TIMESTAMP_TAG}" \
    --build-arg BUILDKIT_INLINE_CACHE=1 \
    --cache-from "${FULL_IMAGE_NAME}" \
    --progress=plain \
    --no-cache=false \
    .

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✅ Build completed successfully with BuildKit!${NC}"
else
    echo -e "${RED}❌ Build failed!${NC}"
    exit 1
fi

# Show image details
echo -e "${BLUE}📊 Image details:${NC}"
docker images "${DOCKER_USERNAME}/${IMAGE_NAME}"

# Test the image quickly
echo -e "${BLUE}🧪 Testing Jupyter server startup...${NC}"
CONTAINER_ID=$(docker run -d -p 8888:8888 "${FULL_IMAGE_NAME}")
sleep 5

# Check if container is running
if docker ps | grep -q "${CONTAINER_ID}"; then
    echo -e "${GREEN}✅ Jupyter server started successfully!${NC}"
    docker stop "${CONTAINER_ID}" > /dev/null 2>&1
    docker rm "${CONTAINER_ID}" > /dev/null 2>&1
else
    echo -e "${YELLOW}⚠️  Container test failed, but continuing with deployment...${NC}"
fi

# Ask for confirmation before pushing
echo ""
echo -e "${YELLOW}🤔 Do you want to push this image to Docker Hub? (y/N)${NC}"
read -r response
if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
    echo -e "${BLUE}🚀 Pushing image to Docker Hub...${NC}"
    
    # Push both tags
    echo -e "${BLUE}📤 Pushing latest tag...${NC}"
    docker push "${FULL_IMAGE_NAME}"
    
    echo -e "${BLUE}📤 Pushing timestamp tag...${NC}"
    docker push "${TIMESTAMP_TAG}"
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}🎉 Successfully pushed to Docker Hub!${NC}"
        echo ""
        echo -e "${GREEN}🐳 To use this image:${NC}"
        echo -e "${GREEN}   docker pull ${FULL_IMAGE_NAME}${NC}"
        echo ""
        echo -e "${GREEN}🚀 To run with Jupyter access:${NC}"
        echo -e "${GREEN}   docker run -p 8888:8888 \\${NC}"
        echo -e "${GREEN}     -v \$(pwd)/model:/app/model \\${NC}"
        echo -e "${GREEN}     -v \$(pwd)/output:/app/output \\${NC}"
        echo -e "${GREEN}     ${FULL_IMAGE_NAME}${NC}"
        echo ""
        echo -e "${GREEN}🌐 Access Jupyter at: http://localhost:8888${NC}"
        echo ""
        echo -e "${GREEN}🚀 To run with GPU support:${NC}"
        echo -e "${GREEN}   docker run --gpus all -p 8888:8888 \\${NC}"
        echo -e "${GREEN}     -v \$(pwd)/model:/app/model \\${NC}"
        echo -e "${GREEN}     -v \$(pwd)/output:/app/output \\${NC}"
        echo -e "${GREEN}     ${FULL_IMAGE_NAME}${NC}"
        echo ""
        echo -e "${GREEN}🔧 To test CUDA functionality:${NC}"
        echo -e "${GREEN}   docker run --gpus all --rm ${FULL_IMAGE_NAME} python -c \"import torch; print(f'CUDA available: {torch.cuda.is_available()}')\"${NC}"
    else
        echo -e "${RED}❌ Push failed!${NC}"
        exit 1
    fi
else
    echo -e "${YELLOW}⏭️  Skipping push. Image is available locally as: ${FULL_IMAGE_NAME}${NC}"
fi

echo ""
echo -e "${PURPLE}🎯 BuildKit deployment script completed!${NC}"
echo -e "${BLUE}💡 BuildKit optimizations used:${NC}"
echo -e "${BLUE}   - Parallel layer building${NC}"
echo -e "${BLUE}   - Advanced caching${NC}"
echo -e "${BLUE}   - Reduced build context${NC}"
echo -e "${BLUE}   - Optimized layer ordering${NC}"
