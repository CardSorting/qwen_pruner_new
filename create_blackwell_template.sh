#!/bin/bash

# Script to create a new VAST AI template for the Blackwell-optimized container
# Usage: ./create_blackwell_template.sh

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}🚀 Creating VAST AI Template for Blackwell-Optimized Container${NC}"
echo "=================================================================="

echo -e "${YELLOW}📋 Template Configuration:${NC}"
echo "Name: Qwen Model Pruner Blackwell"
echo "Image: eggcellent1/qwen-pruner-blackwell:latest"
echo "Description: RTX PRO 6000 Blackwell optimized with CUDA 12.1 support"
echo ""

echo -e "${BLUE}📝 Manual Template Creation Steps:${NC}"
echo ""
echo "1. Go to https://vast.ai/console/"
echo "2. Log in to your account"
echo "3. Go to Templates → Create New Template"
echo "4. Fill in the following information:"
echo ""
echo -e "${GREEN}Template Name:${NC} Qwen Model Pruner Blackwell"
echo -e "${GREEN}Description:${NC} Optimized Docker environment for Qwen-Image model pruning with RTX PRO 6000 Blackwell GPU support, CUDA 12.1, and PyTorch optimization"
echo -e "${GREEN}Image:${NC} eggcellent1/qwen-pruner-blackwell:latest"
echo ""
echo -e "${GREEN}Docker Options:${NC}"
echo "-e PYTHONUNBUFFERED=1 -e CUDA_VISIBLE_DEVICES=0 -e TORCH_CUDA_ARCH_LIST=9.0 -e FORCE_CUDA=1 -p 8080:8080 -p 22:22 -h qwen-pruner-blackwell -v /cache:/cache"
echo ""
echo -e "${GREEN}Environment Variables:${NC}"
echo "HF_HOME=/cache/huggingface"
echo "TORCH_HOME=/cache/torch"
echo "PYTHONUNBUFFERED=1"
echo "CUDA_VISIBLE_DEVICES=0"
echo "TORCH_CUDA_ARCH_LIST=9.0"
echo "FORCE_CUDA=1"
echo ""
echo -e "${GREEN}Run Type:${NC} jupyter"
echo -e "${GREEN}Disk Space:${NC} 50 GB"
echo ""
echo -e "${GREEN}On Start Command:${NC}"
echo "#!/bin/bash"
echo "pip install jupyter notebook ipywidgets"
echo "mkdir -p /cache/huggingface /cache/torch /cache/transformers"
echo "nohup jupyter notebook --ip=0.0.0.0 --port=8080 --no-browser --allow-root --NotebookApp.token='' --NotebookApp.password='' --NotebookApp.allow_origin='*' &"
echo "tail -f /dev/null"
echo ""
echo -e "${YELLOW}💡 After creating the template:${NC}"
echo "1. Copy the template hash from the VAST AI console"
echo "2. Update the template hash in quick_create_instance.sh"
echo "3. Use the new template for RTX PRO 6000 Blackwell deployments"
echo ""
echo -e "${GREEN}✨ Template creation instructions complete!${NC}"
