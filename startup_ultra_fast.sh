#!/bin/bash
# Startup script for SDXL Pruner Ultra Fast container
# Allows users to choose between Jupyter and SDXL pruner

echo "🚀 SDXL Pruner Ultra Fast Container Starting..."
echo "=============================================="

# Check if Jupyter is requested via environment variable
if [ "$START_JUPYTER" = "true" ]; then
    echo "📓 Starting Jupyter Notebook Server..."
    echo "   Access at: http://localhost:8888"
    echo "   No token required (configured for easy access)"
    echo ""
    exec python -m jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
else
    echo "🎯 SDXL Pruner - Available Presets:"
    echo "=================================="
    exec python sdxl_pruner.py --list_presets
fi
