#!/bin/bash
# Streamlined Startup Script with Integrated Worker System

set -e

echo "🚀 Starting Streamlined SDXL Pruner with Integrated Worker System"
echo "================================================================="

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

# Initialize integrated worker system
echo ""
echo "🚀 Initializing Integrated Worker System..."
python -c "
import os
import sys
from worker_system_startup import initialize_worker_system, get_worker_manager

try:
    # Get worker configuration from environment
    worker_config = {}
    if os.getenv('TENSOR_WORKERS'):
        worker_config['tensor_processing'] = {'max_workers': int(os.getenv('TENSOR_WORKERS'))}
    if os.getenv('BATCH_WORKERS'):
        worker_config['batch_processing'] = {'max_workers': int(os.getenv('BATCH_WORKERS'))}
    if os.getenv('MEMORY_WORKERS'):
        worker_config['memory_management'] = {'max_workers': int(os.getenv('MEMORY_WORKERS'))}
    if os.getenv('CUDA_WORKERS'):
        worker_config['cuda_processing'] = {'max_workers': int(os.getenv('CUDA_WORKERS'))}
    
    # Initialize worker system
    if initialize_worker_system(worker_config):
        print('✅ Integrated worker system initialized successfully')
        
        # Print worker system status
        manager = get_worker_manager()
        status = manager.get_all_stats()
        print(f'📊 Worker System Status:')
        print(f'   Total Pools: {status[\"global\"][\"total_pools\"]}')
        print(f'   System Running: {status[\"global\"][\"running\"]}')
        
        for pool_name, pool_stats in status.items():
            if pool_name != 'global':
                active_tasks = pool_stats['pool_stats']['active_tasks']
                print(f'   {pool_name}: {active_tasks} active tasks')
        
    else:
        print('❌ Failed to initialize integrated worker system')
        sys.exit(1)
        
except Exception as e:
    print(f'❌ Worker system initialization error: {e}')
    import traceback
    traceback.print_exc()
    sys.exit(1)
"

# Test core system components
echo ""
echo "🧪 Testing Core System Components..."
python -c "
try:
    from sdxl_pruner_refactored import RefactoredSDXLPruner
    from optimization_config import get_config_by_name
    from tensor_processor import TensorProcessor
    from memory_manager import SmartMemoryManager
    print('✅ All core modules imported successfully')
    
    # Test configuration creation
    config = get_config_by_name('optimized')
    print(f'✅ Configuration created: {config.memory_budget_gb}GB memory budget')
    
except ImportError as e:
    print(f'❌ Import error: {e}')
    exit(1)
except Exception as e:
    print(f'❌ Error: {e}')
    exit(1)
"

# Check directories
echo ""
echo "📁 Checking directories..."
if [ -d "/app/model" ]; then
    echo "✅ Model directory ready: /app/model"
    ls -la /app/model/ 2>/dev/null || echo "  (empty - mount models here)"
else
    echo "ℹ️  Creating model directory..."
    mkdir -p /app/model
fi

if [ -d "/app/output" ]; then
    echo "✅ Output directory ready: /app/output"
    ls -la /app/output/ 2>/dev/null || echo "  (empty)"
else
    echo "ℹ️  Creating output directory..."
    mkdir -p /app/output
fi

# Display usage information
echo ""
echo "🎯 Streamlined SDXL Pruner Usage:"
echo "=================================="
echo ""
echo "Available configurations:"
echo "  ultra_aggressive  - Maximum performance (32GB+ RAM, 16+ cores)"
echo "  optimized        - Balanced performance (24GB+ RAM, 12+ cores)"
echo "  balanced         - Good performance (16GB+ RAM, 8+ cores)"
echo "  conservative     - Maximum stability (8GB+ RAM, 4+ cores)"
echo ""
echo "Example commands:"
echo "  # Optimized processing with integrated worker system"
echo "  python sdxl_pruner_refactored.py --model_path /app/model/your_model.safetensors --config optimized"
echo ""
echo "  # Check worker system status"
echo "  python -c \"from worker_system_startup import get_worker_manager; print(get_worker_manager().get_all_stats())\""
echo ""
echo "Jupyter Lab Access:"
echo "  # Open http://localhost:8888 in your browser"
echo "  # No password required - direct access"
echo "  # Create notebooks to interact with the worker system"
echo ""

# Set up graceful shutdown handler
cleanup() {
    echo ""
    echo "🛑 Shutting down integrated worker system..."
    python -c "
try:
    from worker_system_startup import shutdown_worker_system
    shutdown_worker_system()
    print('✅ Integrated worker system shutdown complete')
except Exception as e:
    print(f'⚠️ Error during shutdown: {e}')
"
    echo "✅ Cleanup complete"
    exit 0
}

# Start Jupyter Lab for interactive use
echo "🚀 Starting Jupyter Lab for interactive development..."
echo "   Access at: http://localhost:8888"
echo "   No password required"
echo ""

# Start Jupyter Lab in background
jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token='' --NotebookApp.password='' &

# Wait for Jupyter to start
sleep 5

# Show Jupyter status
echo "📊 Jupyter Lab Status:"
jupyter lab list 2>/dev/null || echo "   Starting Jupyter Lab..."

# Set up signal handlers
trap cleanup SIGTERM SIGINT

# Keep the container alive
echo "🔄 Container is running with integrated worker system and Jupyter Lab."
echo "   Jupyter Lab: http://localhost:8888"
echo "   Use 'docker exec -it <container_name> bash' to access the container"
echo "   Worker system is ready for processing tasks"
echo ""

# Keep container running
tail -f /dev/null
