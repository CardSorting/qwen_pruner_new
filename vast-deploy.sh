#!/bin/bash

# Vast.ai deployment script for Qwen Pruner with Jupyter
# This script provides convenient commands for managing your Vast.ai instances

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
NC='\033[0m' # No Color

echo -e "${PURPLE}🚀 Vast.ai Qwen Pruner Management${NC}"
echo -e "${PURPLE}=================================${NC}"

# Check if vast command is available
if ! command -v vast &> /dev/null; then
    echo -e "${RED}❌ vast command not found. Please run the setup first.${NC}"
    exit 1
fi

case "${1:-help}" in
    "status"|"instances")
        echo -e "${BLUE}📊 Current Vast.ai instances:${NC}"
        vast show instances
        ;;
    
    "launch")
        echo -e "${BLUE}🚀 Launching new RTX 4090 instance with Jupyter...${NC}"
        vast launch instance -g RTX_4090 -n 1 -i eggcellent1/qwen-pruner-jupyter:latest -d 50 --jupyter
        ;;
    
    "ssh")
        INSTANCE_ID="${2:-}"
        if [ -z "$INSTANCE_ID" ]; then
            echo -e "${YELLOW}⚠️  Please provide instance ID: ./vast-deploy.sh ssh <instance_id>${NC}"
            exit 1
        fi
        echo -e "${BLUE}🔗 Getting SSH URL for instance $INSTANCE_ID...${NC}"
        vast ssh-url "$INSTANCE_ID"
        ;;
    
    "stop")
        INSTANCE_ID="${2:-}"
        if [ -z "$INSTANCE_ID" ]; then
            echo -e "${YELLOW}⚠️  Please provide instance ID: ./vast-deploy.sh stop <instance_id>${NC}"
            exit 1
        fi
        echo -e "${YELLOW}⏹️  Stopping instance $INSTANCE_ID...${NC}"
        vast stop instance "$INSTANCE_ID"
        ;;
    
    "destroy")
        INSTANCE_ID="${2:-}"
        if [ -z "$INSTANCE_ID" ]; then
            echo -e "${YELLOW}⚠️  Please provide instance ID: ./vast-deploy.sh destroy <instance_id>${NC}"
            exit 1
        fi
        echo -e "${RED}💥 Destroying instance $INSTANCE_ID (irreversible)...${NC}"
        read -p "Are you sure? (y/N): " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            vast destroy instance "$INSTANCE_ID"
        else
            echo -e "${YELLOW}⏭️  Cancelled.${NC}"
        fi
        ;;
    
    "search")
        echo -e "${BLUE}🔍 Searching for RTX 4090 instances...${NC}"
        vast search offers 'gpu_name=RTX_4090 gpu_ram>=24 reliability>0.99' --limit 5
        ;;
    
    "help"|*)
        echo -e "${BLUE}📖 Available commands:${NC}"
        echo -e "${GREEN}  ./vast-deploy.sh status${NC}           - Show current instances"
        echo -e "${GREEN}  ./vast-deploy.sh launch${NC}           - Launch new RTX 4090 instance"
        echo -e "${GREEN}  ./vast-deploy.sh ssh <id>${NC}         - Get SSH URL for instance"
        echo -e "${GREEN}  ./vast-deploy.sh stop <id>${NC}        - Stop instance"
        echo -e "${GREEN}  ./vast-deploy.sh destroy <id>${NC}     - Destroy instance (irreversible)"
        echo -e "${GREEN}  ./vast-deploy.sh search${NC}           - Search for RTX 4090 instances"
        echo -e "${GREEN}  ./vast-deploy.sh help${NC}             - Show this help"
        echo ""
        echo -e "${BLUE}💡 Example usage:${NC}"
        echo -e "${GREEN}  ./vast-deploy.sh launch${NC}"
        echo -e "${GREEN}  ./vast-deploy.sh ssh 25886611${NC}"
        ;;
esac
