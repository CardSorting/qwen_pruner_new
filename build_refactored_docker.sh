#!/bin/bash
# Build script for Refactored SDXL Pruner Docker image

set -e

# Configuration
IMAGE_NAME="sdxl-pruner-refactored"
IMAGE_TAG="latest"
DOCKERFILE="Dockerfile.refactored"

echo "🚀 Building Refactored SDXL Pruner Docker Image"
echo "=============================================="

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker is not running. Please start Docker and try again."
    exit 1
fi

# Check if NVIDIA Docker runtime is available
if ! docker info | grep -q nvidia; then
    echo "⚠️  NVIDIA Docker runtime not detected. GPU acceleration may not work."
    echo "   Install nvidia-docker2 for GPU support."
fi

# Check if Dockerfile exists
if [ ! -f "$DOCKERFILE" ]; then
    echo "❌ Dockerfile not found: $DOCKERFILE"
    exit 1
fi

# Check if startup script exists
if [ ! -f "startup_refactored.sh" ]; then
    echo "❌ Startup script not found: startup_refactored.sh"
    exit 1
fi

# Make startup script executable
chmod +x startup_refactored.sh

echo "📋 Build Configuration:"
echo "  Image name: $IMAGE_NAME"
echo "  Tag: $IMAGE_TAG"
echo "  Dockerfile: $DOCKERFILE"
echo "  Platform: linux/amd64"
echo ""

# Build the Docker image
echo "🔨 Building Docker image..."
docker build \
    --platform linux/amd64 \
    --file "$DOCKERFILE" \
    --tag "$IMAGE_NAME:$IMAGE_TAG" \
    --tag "$IMAGE_NAME:refactored" \
    --progress=plain \
    .

# Check if build was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Docker image built successfully!"
    echo ""
    echo "📊 Image Information:"
    docker images "$IMAGE_NAME" --format "table {{.Repository}}\t{{.Tag}}\t{{.Size}}\t{{.CreatedAt}}"
    
    echo ""
    echo "🚀 Usage Examples:"
    echo "=================="
    echo ""
    echo "# Run with GPU support (recommended):"
    echo "docker run --gpus all -it --rm -p 8888:8888 -v \$(pwd)/models:/app/model -v \$(pwd)/output:/app/output $IMAGE_NAME:$IMAGE_TAG"
    echo ""
    echo "# Run with CPU only:"
    echo "docker run -it --rm -p 8888:8888 -v \$(pwd)/models:/app/model -v \$(pwd)/output:/app/output $IMAGE_NAME:$IMAGE_TAG"
    echo ""
    echo "# Run with custom configuration:"
    echo "docker run --gpus all -it --rm -p 8888:8888 \\"
    echo "  -v \$(pwd)/models:/app/model \\"
    echo "  -v \$(pwd)/output:/app/output \\"
    echo "  -e OMP_NUM_THREADS=16 \\"
    echo "  -e MKL_NUM_THREADS=16 \\"
    echo "  $IMAGE_NAME:$IMAGE_TAG"
    echo ""
    echo "# Access Jupyter Lab:"
    echo "  Open browser to: http://localhost:8888"
    echo ""
    echo "# Run specific commands:"
    echo "docker run --gpus all -it --rm \\"
    echo "  -v \$(pwd)/models:/app/model \\"
    echo "  -v \$(pwd)/output:/app/output \\"
    echo "  $IMAGE_NAME:$IMAGE_TAG \\"
    echo "  python sdxl_pruner_refactored.py --model_path /app/model/your_model.safetensors --config ultra_aggressive"
    echo ""
    echo "🔧 Advanced Usage:"
    echo "=================="
    echo ""
    echo "# Run with specific GPU:"
    echo "docker run --gpus device=0 -it --rm -p 8888:8888 $IMAGE_NAME:$IMAGE_TAG"
    echo ""
    echo "# Run with memory limits:"
    echo "docker run --gpus all --memory=32g --memory-swap=64g -it --rm -p 8888:8888 $IMAGE_NAME:$IMAGE_TAG"
    echo ""
    echo "# Run in background:"
    echo "docker run --gpus all -d --name sdxl-pruner -p 8888:8888 $IMAGE_NAME:$IMAGE_TAG"
    echo ""
    echo "# Access running container:"
    echo "docker exec -it sdxl-pruner bash"
    echo ""
    echo "📚 Documentation:"
    echo "================="
    echo "  README.md - Complete usage guide"
    echo "  REFACTORING_SUMMARY.md - Architecture details"
    echo "  AGGRESSIVE_CHUNKING_SUMMARY.md - Performance optimizations"
    echo ""
    echo "🎯 Quick Start:"
    echo "==============="
    echo "1. Place your SDXL model in ./models/ directory"
    echo "2. Run: docker run --gpus all -it --rm -p 8888:8888 -v \$(pwd)/models:/app/model -v \$(pwd)/output:/app/output $IMAGE_NAME:$IMAGE_TAG"
    echo "3. Open http://localhost:8888 in your browser"
    echo "4. Run: python sdxl_pruner_refactored.py --model_path /app/model/your_model.safetensors --config optimized"
    echo ""
else
    echo "❌ Docker build failed!"
    exit 1
fi
