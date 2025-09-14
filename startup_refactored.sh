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

# Initialize and start worker system
echo ""
echo "🚀 Initializing Worker System..."
python -c "
import os
from worker_system_startup import initialize_worker_system, get_worker_manager
from worker_pool_coordinator import start_coordinator
from worker_monitor import start_monitoring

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
        print('✅ Worker system initialized successfully')
        
        # Start coordinator
        from worker_pool_coordinator import get_worker_pool_coordinator
        coordinator = get_worker_pool_coordinator()
        coordinator.start()
        print('✅ Worker pool coordinator started')
        
        # Start monitoring if enabled
        if os.getenv('WORKER_ENABLE_MONITORING', 'true').lower() == 'true':
            monitoring_interval = float(os.getenv('WORKER_MONITORING_INTERVAL', '5.0'))
            start_monitoring(monitoring_interval)
            print(f'✅ Worker monitoring started (interval: {monitoring_interval}s)')
        
        # Print worker system status
        manager = get_worker_manager()
        status = manager.get_all_stats()
        print(f'📊 Worker System Status:')
        print(f'   Total Pools: {status[\"global\"][\"total_pools\"]}')
        print(f'   System Running: {status[\"global\"][\"running\"]}')
        
        for pool_name, pool_stats in status.items():
            if pool_name != 'global':
                active_tasks = pool_stats['pool_stats']['active_tasks']
                queue_size = sum(pool_stats['queue_stats'].values()) if isinstance(pool_stats['queue_stats'], dict) else pool_stats['queue_stats'].get('total', 0)
                print(f'   {pool_name}: {active_tasks} active, {queue_size} queued')
        
    else:
        print('❌ Failed to initialize worker system')
        exit(1)
        
except Exception as e:
    print(f'❌ Worker system initialization error: {e}')
    import traceback
    traceback.print_exc()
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
echo "Worker System Commands:"
echo "  # Check worker system status"
echo "  python start_worker_system.py --status"
echo ""
echo "  # Export worker system metrics"
echo "  python start_worker_system.py --export-metrics /app/output/worker_metrics.json"
echo ""
echo "  # Start worker system with custom configuration"
echo "  python start_worker_system.py --tensor-workers 8 --batch-workers 12 --monitoring-interval 10"
echo ""
echo "  # Example worker system usage"
echo "  python example_worker_usage.py"
echo ""
echo "  # Test worker system"
echo "  python test_worker_system.py"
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

# Set up graceful shutdown handler
cleanup() {
    echo ""
    echo "🛑 Shutting down worker system..."
    python -c "
try:
    from worker_system_startup import shutdown_worker_system
    from worker_pool_coordinator import stop_coordinator
    from worker_monitor import stop_monitoring
    
    stop_monitoring()
    stop_coordinator()
    shutdown_worker_system()
    print('✅ Worker system shutdown complete')
except Exception as e:
    print(f'⚠️ Error during shutdown: {e}')
"
    echo "✅ Cleanup complete"
    exit 0
}

# Set up signal handlers
trap cleanup SIGTERM SIGINT

# Keep the container alive
echo "🔄 Container is running. Press Ctrl+C to stop."
echo "   Use 'docker exec -it <container_name> bash' to access the container"
echo "   Worker system is ready for processing tasks"
echo ""

tail -f /dev/null
