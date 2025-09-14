#!/bin/bash

# Build script for NVIDIA RTX PRO 6000 Blackwell optimized container
# This script builds a Docker image with CUDA 12.4 and PyTorch 2.5.0 support

set -e

echo "🚀 Building Docker image for NVIDIA RTX PRO 6000 Blackwell Workstation Edition..."
echo "📋 Using CUDA 12.2 with PyTorch 2.5.0 for compute capability 9.0 support"

# Build the Blackwell-optimized image
docker build -f Dockerfile.blackwell -t qwen-pruner-blackwell:latest .

echo "✅ Build completed successfully!"
echo ""
echo "🐳 To run the container with GPU support:"
echo "docker run --gpus all --rm -v \$(pwd)/model:/app/model -v \$(pwd)/output:/app/output qwen-pruner-blackwell:latest"
echo ""
echo "🔧 To run pruning with your configuration:"
echo "docker run --gpus all --rm -v \$(pwd)/model:/app/model -v \$(pwd)/output:/app/output qwen-pruner-blackwell:latest unified_pruner.py --strategy hybrid --method magnitude --text-encoder-layers 1,3 --transformer-layers 2 --attention-heads '{\"0\": [2], \"1\": [1]}' --text-encoder-sparsity 0.15 --transformer-sparsity 0.18 --vae-sparsity 0.05 --target-memory 12 --max-quality-loss 0.15"
