#!/bin/bash

# Vast.ai Instance Creation Script for Qwen Model Pruner
# Usage: ./create_vast_instance.sh YOUR_API_KEY

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}🚀 Vast.ai Instance Creation Script for Qwen Model Pruner${NC}"
echo "================================================================"

# Check if API key is provided
if [ -z "$1" ]; then
    echo -e "${RED}❌ Error: API key required${NC}"
    echo "Usage: ./create_vast_instance.sh YOUR_API_KEY"
    echo ""
    echo "To get your API key:"
    echo "1. Go to https://vast.ai/console/"
    echo "2. Log in to your account"
    echo "3. Go to Account → API Keys"
    echo "4. Copy your API key"
    exit 1
fi

API_KEY="$1"

echo -e "${YELLOW}📝 Setting up Vast.ai CLI...${NC}"

# Set API key
vastai set api-key "$API_KEY"

echo -e "${GREEN}✅ API key set successfully${NC}"

echo -e "${YELLOW}🔍 Searching for high-end GPU offers (RTX 4090/A100 or higher)...${NC}"
echo "Looking for offers with:"
echo "- 1 GPU (RTX 4090, A100, RTX 4080, RTX 3090, or higher)"
echo "- 100GB+ disk space"
echo "- Verified machines"
echo "- Sorted by price (cheapest first)"
echo ""

# Search for high-end GPU offers first
echo -e "${BLUE}🚀 Premium GPU offers (RTX 4090, A100, etc.):${NC}"
vastai search offers 'num_gpus=1 disk_space>=100 verified=True external=False rentable=True' -o 'dph' | grep -E "(RTX_4090|A100|RTX_4080|RTX_3090|A6000|V100|H100)"

echo ""
echo -e "${BLUE}📊 All available offers (for comparison):${NC}"
vastai search offers 'num_gpus=1 disk_space>=100 verified=True external=False rentable=True' -o 'dph'

echo ""
echo -e "${YELLOW}💡 To create an instance using your template, copy an offer ID from above and run:${NC}"
echo ""
echo "vastai create instance <OFFER_ID> --template_hash <NEW_TEMPLATE_HASH> --disk 50"
echo ""
echo -e "${YELLOW}💡 Alternative: Direct image approach (if template doesn't work):${NC}"
echo ""
echo "vastai create instance <RTX_4090_OFFER_ID> \\"
echo "  --disk 50 \\"
echo "  --image eggcellent1/qwen-pruner-blackwell:latest \\"
echo "  --jupyter \\"
echo "  --env '-e HF_HOME=/cache/huggingface -e TORCH_HOME=/cache/torch -e PYTHONUNBUFFERED=1 -e TORCH_CUDA_ARCH_LIST=9.0 -e FORCE_CUDA=1 -p 8080:8080 -p 22:22' \\"
echo "  --onstart-cmd 'pip install jupyter notebook ipywidgets && mkdir -p /cache/huggingface /cache/torch /cache/transformers'"
echo ""

echo -e "${GREEN}🎯 Quick instance creation (replace <OFFER_ID> with actual ID):${NC}"
echo ""
echo "# Using template (recommended for RTX 4090/A100):"
echo "vastai create instance <RTX_4090_OFFER_ID> --template_hash <NEW_TEMPLATE_HASH> --disk 50"
echo ""
echo "# Direct image approach (for high-end GPUs):"
echo "vastai create instance <RTX_4090_OFFER_ID> --disk 50 --image eggcellent1/qwen-pruner-blackwell:latest --jupyter --env '-e HF_HOME=/cache/huggingface -e TORCH_HOME=/cache/torch -e PYTHONUNBUFFERED=1 -e TORCH_CUDA_ARCH_LIST=9.0 -e FORCE_CUDA=1 -p 8080:8080 -p 22:22' --onstart-cmd 'pip install jupyter notebook ipywidgets && mkdir -p /cache/huggingface /cache/torch /cache/transformers'"
echo ""

echo -e "${BLUE}📋 After creating the instance:${NC}"
echo "1. Note the instance IP address"
echo "2. SSH access: ssh root@<instance-ip>"
echo "3. Jupyter access: http://<instance-ip>:8080"
echo "4. Upload your model files to /app/models/ (directory now included in image)"
echo "5. Run pruning: python3 run_pruning.py --model_path /app/models/your-model --preset aggressive"
echo ""
echo -e "${YELLOW}💡 Recommended GPU specifications for large model compression:${NC}"
echo "- RTX 4090 (24GB VRAM): Best performance, ~$0.17/hr"
echo "- A100 (40GB/80GB VRAM): Professional grade, ~$0.30/hr"
echo "- RTX 4080 (16GB VRAM): Good alternative, ~$0.12/hr"
echo "- RTX 3090 (24GB VRAM): Excellent value, ~$0.09/hr"
echo ""

echo -e "${GREEN}✨ Setup complete! Happy pruning!${NC}"
