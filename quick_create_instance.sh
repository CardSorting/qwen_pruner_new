#!/bin/bash

# Quick Vast.ai Instance Creation Script
# Usage: ./quick_create_instance.sh YOUR_API_KEY OFFER_ID

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}🚀 Quick Vast.ai Instance Creation${NC}"
echo "=================================="

# Check if arguments are provided
if [ -z "$1" ] || [ -z "$2" ]; then
    echo -e "${RED}❌ Error: API key and offer ID required${NC}"
    echo "Usage: ./quick_create_instance.sh YOUR_API_KEY OFFER_ID"
    echo ""
    echo "To get your API key: https://vast.ai/console/ → Account → API Keys"
    echo "To get an offer ID: ./create_vast_instance.sh YOUR_API_KEY"
    exit 1
fi

API_KEY="$1"
OFFER_ID="$2"

echo -e "${YELLOW}📝 Setting up Vast.ai CLI...${NC}"
vastai set api-key "$API_KEY"

echo -e "${YELLOW}🏗️  Creating instance with offer ID: $OFFER_ID${NC}"
echo "Using image: eggcellent1/qwen-pruner:gpu"
echo ""

# Create the instance
vastai create instance "$OFFER_ID" \
  --disk 50 \
  --image eggcellent1/qwen-pruner:gpu \
  --jupyter \
  --direct \
  --env '-e HF_HOME=/cache/huggingface -e TORCH_HOME=/cache/torch -e TRANSFORMERS_CACHE=/cache/transformers -e PYTHONUNBUFFERED=1 -e CUDA_VISIBLE_DEVICES=0 -p 8080:8080 -p 22:22' \
  --onstart-cmd 'pip install jupyter notebook ipywidgets && mkdir -p /cache/huggingface /cache/torch /cache/transformers'

echo ""
echo -e "${GREEN}✅ Instance creation command sent!${NC}"
echo ""
echo -e "${BLUE}📋 Next steps:${NC}"
echo "1. Check your instance status: vastai show instances"
echo "2. Once running, note the IP address"
echo "3. SSH access: ssh root@<instance-ip>"
echo "4. Jupyter access: http://<instance-ip>:8080"
echo "5. Upload your model files to /app/models/"
echo "6. Run pruning: python3 run_pruning.py --model_path /app/models/your-model --preset aggressive"
echo ""
echo -e "${GREEN}🎉 Happy pruning!${NC}"
