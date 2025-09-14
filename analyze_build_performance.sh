#!/bin/bash

# Build performance analysis script
# Helps identify build bottlenecks and optimize further

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
NC='\033[0m' # No Color

echo -e "${BLUE}🔍 Build Performance Analysis${NC}"
echo -e "${PURPLE}   Identifying build bottlenecks${NC}"
echo "=" * 50

# Check Docker BuildKit status
echo -e "${BLUE}📊 Docker BuildKit Status:${NC}"
if docker version --format '{{.Client.BuildKit}}' | grep -q "true"; then
    echo -e "${GREEN}✅ Docker BuildKit is enabled${NC}"
else
    echo -e "${YELLOW}⚠️  Docker BuildKit is disabled - this will slow down builds${NC}"
    echo -e "${YELLOW}   Enable with: export DOCKER_BUILDKIT=1${NC}"
fi

# Check available disk space
echo -e "${BLUE}💾 Available Disk Space:${NC}"
df -h / | tail -1 | awk '{print "   Available: " $4 " (" $5 " used)"}'

# Check Docker cache usage
echo -e "${BLUE}🗂️  Docker Cache Usage:${NC}"
docker system df

# Check if base images are cached
echo -e "${BLUE}📦 Base Image Cache Status:${NC}"
if docker images python:3.10-slim | grep -q "python"; then
    echo -e "${GREEN}✅ python:3.10-slim is cached${NC}"
else
    echo -e "${YELLOW}⚠️  python:3.10-slim not cached - will download${NC}"
fi

if docker images nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 | grep -q "cuda"; then
    echo -e "${GREEN}✅ nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 is cached${NC}"
else
    echo -e "${YELLOW}⚠️  nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 not cached - will download${NC}"
fi

# Check build context size
echo -e "${BLUE}📁 Build Context Analysis:${NC}"
CONTEXT_SIZE=$(du -sh . | cut -f1)
echo -e "   Total context size: ${CONTEXT_SIZE}"

# Check .dockerignore effectiveness
echo -e "${BLUE}🚫 .dockerignore Analysis:${NC}"
if [ -f .dockerignore ]; then
    IGNORED_FILES=$(find . -type f | grep -v -f .dockerignore | wc -l)
    TOTAL_FILES=$(find . -type f | wc -l)
    echo -e "   Total files: ${TOTAL_FILES}"
    echo -e "   Files after .dockerignore: ${IGNORED_FILES}"
    echo -e "   Ignored: $((TOTAL_FILES - IGNORED_FILES)) files"
else
    echo -e "${YELLOW}⚠️  No .dockerignore file found${NC}"
fi

# Network speed test (simple)
echo -e "${BLUE}🌐 Network Speed Test:${NC}"
echo -e "   Testing PyPI connectivity..."
if curl -s --connect-timeout 5 https://pypi.org/ > /dev/null; then
    echo -e "${GREEN}✅ PyPI is accessible${NC}"
else
    echo -e "${YELLOW}⚠️  PyPI connectivity issues detected${NC}"
fi

# Recommendations
echo -e "${BLUE}💡 Performance Recommendations:${NC}"
echo -e "   1. Use Docker BuildKit: export DOCKER_BUILDKIT=1"
echo -e "   2. Pull base images first: docker pull python:3.10-slim"
echo -e "   3. Use registry cache: --cache-from <image>"
echo -e "   4. Minimize build context with .dockerignore"
echo -e "   5. Use pre-built wheels for PyTorch"
echo -e "   6. Consider using ultra-minimal build for fastest results"

echo ""
echo -e "${GREEN}🎯 Try these optimized build commands:${NC}"
echo -e "${GREEN}   ./ultra_minimal_build.sh     # Fastest (minimal deps)${NC}"
echo -e "${GREEN}   ./ultra_fast_build.sh        # Fast (full deps)${NC}"
echo -e "${GREEN}   ./build_and_test_blackwell.sh # Standard${NC}"
