#!/bin/bash
# Startup script for SDXL Pruner Blackwell container
# Allows users to choose between Jupyter and SDXL pruner

echo "🚀 SDXL Pruner Blackwell Container Starting..."
echo "============================================="

# Check if Jupyter is requested via environment variable
if [ "$START_JUPYTER" = "true" ]; then
    echo "📓 Starting Jupyter Notebook Server..."
    echo "   Access at: http://localhost:8888"
    echo "   No token required (configured for easy access)"
    echo ""
    # Use virtual environment if available, otherwise use system python
    if [ -f "/opt/venv/bin/jupyter" ]; then
        exec /opt/venv/bin/jupyter notebook --config=/home/appuser/.jupyter/jupyter_notebook_config.py
    else
        exec python -m jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
    fi
else
    echo "🎯 SDXL Pruner - Available Presets:"
    echo "=================================="
    # Use virtual environment if available, otherwise use system python
    if [ -f "/opt/venv/bin/python" ]; then
        exec /opt/venv/bin/python sdxl_pruner.py --list_presets
    else
        exec python sdxl_pruner.py --list_presets
    fi
fi
