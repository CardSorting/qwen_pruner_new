#!/bin/bash
# Startup script for Refactored SDXL Pruner with Aggressive Chunking

set -e

echo "🚀 Starting Refactored SDXL Pruner with Aggressive Chunking"
echo "=========================================================="

# Check CUDA availability
echo "🔍 Checking CUDA availability..."
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'GPU {i}: {torch.cuda.get_device_name(i)}')
        print(f'GPU {i} memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB')
else:
    print('CUDA not available - will use CPU processing')
"

# Check system resources
echo ""
echo "💻 System Resources:"
echo "CPU cores: $(nproc)"
echo "Memory: $(free -h | grep '^Mem:' | awk '{print $2}')"
echo "Disk space: $(df -h / | tail -1 | awk '{print $4}')"

# Set optimal environment variables for aggressive chunking
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-16}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-16}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-16}

echo ""
echo "⚙️  Environment Configuration:"
echo "OMP_NUM_THREADS: $OMP_NUM_THREADS"
echo "MKL_NUM_THREADS: $MKL_NUM_THREADS"
echo "NUMEXPR_NUM_THREADS: $NUMEXPR_NUM_THREADS"
echo "OPENBLAS_NUM_THREADS: $OPENBLAS_NUM_THREADS"

# Test refactored system
echo ""
echo "🧪 Testing Refactored System Components..."
python -c "
try:
    from sdxl_pruner_refactored import RefactoredSDXLPruner
    from optimization_config import get_config_by_name
    from tensor_processor import TensorProcessor
    from memory_manager import SmartMemoryManager
    from batch_scheduler import SimpleBatchScheduler
    from performance_monitor import PerformanceMonitor
    print('✅ All refactored modules imported successfully')
    
    # Test configuration creation
    config = get_config_by_name('optimized')
    print(f'✅ Configuration created: {config.memory_budget_gb}GB memory budget')
    
    # Test component initialization
    tensor_config = config.tensor_processing if hasattr(config, 'tensor_processing') else None
    if tensor_config:
        print(f'✅ Tensor processing config: aggressive_chunking={tensor_config.enable_aggressive_chunking}')
    
except ImportError as e:
    print(f'❌ Import error: {e}')
    exit(1)
except Exception as e:
    print(f'❌ Error: {e}')
    exit(1)
"

# Check if model directory exists and has models
echo ""
echo "📁 Checking for models..."
if [ -d "/app/model" ] && [ "$(ls -A /app/model 2>/dev/null)" ]; then
    echo "✅ Models found in /app/model:"
    ls -la /app/model/
else
    echo "ℹ️  No models found in /app/model - you can mount models here"
fi

# Check output directory
echo ""
echo "📁 Checking output directory..."
if [ -d "/app/output" ]; then
    echo "✅ Output directory ready: /app/output"
    ls -la /app/output/ 2>/dev/null || echo "  (empty)"
else
    echo "ℹ️  Creating output directory..."
    mkdir -p /app/output
fi

# Display usage information
echo ""
echo "🎯 Refactored SDXL Pruner Usage:"
echo "================================="
echo ""
echo "Available configurations:"
echo "  ultra_aggressive  - Maximum performance (32GB+ RAM, 16+ cores)"
echo "  optimized        - Balanced performance (24GB+ RAM, 12+ cores)"
echo "  balanced         - Good performance (16GB+ RAM, 8+ cores)"
echo "  conservative     - Maximum stability (8GB+ RAM, 4+ cores)"
echo ""
echo "Example commands:"
echo "  # Ultra-aggressive processing"
echo "  python sdxl_pruner_refactored.py --model_path /app/model/your_model.safetensors --config ultra_aggressive"
echo ""
echo "  # Optimized processing with analysis"
echo "  python sdxl_pruner_refactored.py --model_path /app/model/your_model.safetensors --config optimized --analyze_only"
echo ""
echo "  # Conservative processing for limited hardware"
echo "  python sdxl_pruner_refactored.py --model_path /app/model/your_model.safetensors --config conservative"
echo ""
echo "  # List available presets"
echo "  python sdxl_pruner_refactored.py --list_presets"
echo ""

# Start Jupyter Lab for interactive use
echo "🚀 Starting Jupyter Lab for interactive development..."
echo "   Access at: http://localhost:8888"
echo "   No password required"
echo ""

# Start Jupyter Lab in background
jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token='' --NotebookApp.password='' &

# Keep container running
echo "🔄 Container is running. Press Ctrl+C to stop."
echo "   Use 'docker exec -it <container_name> bash' to access the container"
echo ""

# Wait for Jupyter to start
sleep 5

# Show Jupyter status
echo "📊 Jupyter Lab Status:"
jupyter lab list 2>/dev/null || echo "   Starting Jupyter Lab..."

# Keep the container alive
tail -f /dev/null
