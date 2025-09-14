# Worker System for Queue and Parallel Processing

This document describes the comprehensive worker system that provides centralized queue management, worker pools, and parallel processing capabilities throughout the codebase.

## 🚀 Overview

The worker system consists of several interconnected components that work together to provide efficient parallel processing, task queuing, load balancing, and monitoring capabilities.

### Core Components

1. **QueueWorkerManager** - Centralized management of worker pools and task queues
2. **WorkerPoolCoordinator** - Coordinates task distribution and load balancing
3. **WorkerSystemStartup** - Handles initialization and shutdown of the worker system
4. **WorkerMonitor** - Provides monitoring, health checks, and alerting
5. **StartWorkerSystem** - Main launcher script for the complete system

## 📦 Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Worker System                            │
├─────────────────────────────────────────────────────────────┤
│  StartWorkerSystem (Launcher)                              │
│  ├── WorkerSystemStartup (Initialization)                  │
│  ├── QueueWorkerManager (Core Management)                  │
│  ├── WorkerPoolCoordinator (Task Distribution)             │
│  └── WorkerMonitor (Monitoring & Alerting)                 │
├─────────────────────────────────────────────────────────────┤
│  Worker Pools:                                             │
│  ├── tensor_processing (Tensor operations)                 │
│  ├── batch_processing (Batch operations)                   │
│  ├── memory_management (Memory operations)                 │
│  └── cuda_processing (CUDA operations)                     │
└─────────────────────────────────────────────────────────────┘
```

## 🛠️ Installation and Setup

### Prerequisites

- Python 3.8+
- PyTorch
- psutil (for monitoring, optional)

### Basic Usage

1. **Start the worker system:**
```bash
python start_worker_system.py
```

2. **Start with custom configuration:**
```bash
python start_worker_system.py --tensor-workers 8 --batch-workers 12 --monitoring-interval 5
```

3. **Start without monitoring:**
```bash
python start_worker_system.py --no-monitoring
```

## 📋 Configuration

### Environment Variables

You can configure the worker system using environment variables:

```bash
export TENSOR_WORKERS=8
export BATCH_WORKERS=12
export MEMORY_WORKERS=2
export CUDA_WORKERS=4
```

### Programmatic Configuration

```python
from worker_system_startup import initialize_worker_system

# Custom configuration
config = {
    'tensor_processing': {'max_workers': 8},
    'batch_processing': {'max_workers': 12},
    'memory_management': {'max_workers': 2},
    'cuda_processing': {'max_workers': 4}
}

# Initialize with custom config
initialize_worker_system(config)
```

## 🔧 API Reference

### QueueWorkerManager

The central manager for all worker pools and task queues.

```python
from queue_worker_manager import get_queue_worker_manager, Task, TaskPriority

# Get the global manager
manager = get_queue_worker_manager()

# Create a task
task = Task(
    id="my_task",
    function=my_function,
    args=(arg1, arg2),
    priority=TaskPriority.HIGH
)

# Submit task
future = manager.submit_task(task, "tensor_processing")
result = future.result()
```

### WorkerPoolCoordinator

Coordinates task distribution and load balancing across worker pools.

```python
from worker_pool_coordinator import get_worker_pool_coordinator

coordinator = get_worker_pool_coordinator()

# Distribute parallel tasks
results = coordinator.distribute_parallel_tasks(tasks, max_parallel=8)

# Submit high-priority task
result = coordinator.submit_priority_task(task, preferred_pool="tensor_processing")
```

### Convenience Functions

```python
from queue_worker_manager import (
    submit_tensor_task,
    submit_batch_task,
    submit_memory_task,
    submit_cuda_task
)

# Submit tasks to specific pools
future1 = submit_tensor_task(my_function, arg1, arg2, priority=TaskPriority.HIGH)
future2 = submit_batch_task(my_function, arg1, arg2, priority=TaskPriority.NORMAL)
future3 = submit_memory_task(my_function, arg1, arg2, priority=TaskPriority.CRITICAL)
future4 = submit_cuda_task(my_function, arg1, arg2, priority=TaskPriority.HIGH)
```

## 📊 Monitoring and Health Checks

### Real-time Monitoring

The worker system includes comprehensive monitoring capabilities:

```python
from worker_monitor import get_worker_monitor

monitor = get_worker_monitor()

# Get current metrics
metrics = monitor.get_current_metrics()
print(f"Tensor processing pool: {metrics['tensor_processing']}")

# Get system metrics
system_metrics = monitor.get_system_metrics()
print(f"Total active tasks: {system_metrics.total_active_tasks}")

# Get active alerts
alerts = monitor.get_active_alerts()
print(f"Active alerts: {len(alerts)}")
```

### Health Checks

```python
from queue_worker_manager import get_queue_worker_manager

manager = get_queue_worker_manager()
health = manager.health_check()

for pool_name, is_healthy in health.items():
    status = "✅" if is_healthy else "❌"
    print(f"{status} {pool_name}: {'Healthy' if is_healthy else 'Unhealthy'}")
```

### Metrics Export

```python
# Export metrics to JSON
monitor.export_metrics("worker_metrics.json", hours=24)

# Get metrics summary
summary = monitor.get_metrics_summary(hours=1)
print(f"Average processing time: {summary['pools']['tensor_processing']['avg_processing_time']}")
```

## 🚨 Alerting

The monitoring system includes configurable alerting for various conditions:

### Alert Types

- **High Queue Size** - When task queues become too large
- **High Processing Time** - When tasks take too long to process
- **High Error Rate** - When too many tasks fail
- **Low Worker Utilization** - When workers are underutilized
- **High Memory Usage** - When memory usage is too high
- **Pool Health** - When worker pools become unhealthy

### Custom Alert Callbacks

```python
def my_alert_callback(alert):
    print(f"🚨 ALERT: {alert.message}")
    # Send notification, log to file, etc.

monitor.add_alert_callback(my_alert_callback)
```

## 🔄 Integration with Existing Components

### RefactoredSDXLPruner Integration

The worker system is integrated with the RefactoredSDXLPruner:

```python
from sdxl_pruner_refactored import RefactoredSDXLPruner

# The pruner automatically initializes the worker system
pruner = RefactoredSDXLPruner(model_path)

# Processing will use the worker system if available
result = pruner.prune_model(config)

# Cleanup is handled automatically
pruner.cleanup()
```

### Legacy Compatibility

The system maintains backward compatibility with existing code:

```python
# Legacy worker pool still works
if self.worker_pool:
    future = self.worker_pool.submit(task)

# New worker system takes precedence
if self.worker_system_initialized:
    future = submit_tensor_task(task)
```

## 🎯 Best Practices

### Task Design

1. **Make tasks idempotent** - Tasks should be safe to retry
2. **Handle errors gracefully** - Tasks should catch and handle their own errors
3. **Use appropriate priorities** - Use CRITICAL for urgent tasks, BACKGROUND for non-urgent ones
4. **Keep tasks focused** - Each task should do one thing well

### Resource Management

1. **Monitor memory usage** - Use the monitoring system to track memory consumption
2. **Balance worker counts** - Adjust worker counts based on your hardware and workload
3. **Use appropriate pools** - Submit tasks to the most appropriate worker pool
4. **Clean up resources** - Always call cleanup methods when done

### Performance Optimization

1. **Batch similar tasks** - Group similar tasks together for better efficiency
2. **Use parallel processing** - Leverage the coordinator for parallel task distribution
3. **Monitor performance** - Use the monitoring system to identify bottlenecks
4. **Adjust thresholds** - Tune alert thresholds based on your specific needs

## 🐛 Troubleshooting

### Common Issues

1. **Worker system fails to start**
   - Check if all dependencies are installed
   - Verify that no other instances are running
   - Check system resources (memory, CPU)

2. **Tasks are not being processed**
   - Check if worker pools are healthy
   - Verify task priorities and queue sizes
   - Check for error messages in logs

3. **High memory usage**
   - Reduce worker counts
   - Increase monitoring frequency
   - Check for memory leaks in tasks

4. **Performance issues**
   - Monitor worker utilization
   - Adjust batch sizes
   - Check for bottlenecks in task processing

### Debug Mode

Enable debug logging for more detailed information:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Status Commands

```bash
# Check system status
python start_worker_system.py --status

# Export metrics for analysis
python start_worker_system.py --export-metrics metrics.json
```

## 📈 Performance Tuning

### Worker Pool Sizing

- **Tensor Processing**: 4-8 workers (CPU/GPU intensive)
- **Batch Processing**: 8-16 workers (I/O intensive)
- **Memory Management**: 2-4 workers (memory intensive)
- **CUDA Processing**: 2-4 workers (GPU intensive)

### Monitoring Intervals

- **Development**: 5-10 seconds
- **Production**: 30-60 seconds
- **High-load**: 1-5 seconds

### Alert Thresholds

Adjust thresholds based on your specific workload:

```python
alert_thresholds = {
    'high_queue_size': 50,        # Lower for real-time systems
    'high_processing_time': 10.0, # Adjust based on task complexity
    'high_error_rate': 0.05,      # 5% error rate threshold
    'low_worker_utilization': 0.2, # 20% utilization threshold
    'high_memory_usage': 2048,    # 2GB memory threshold
    'high_cpu_usage': 90.0        # 90% CPU threshold
}
```

## 🔮 Future Enhancements

Planned improvements include:

1. **Dynamic scaling** - Automatic worker pool scaling based on load
2. **Task persistence** - Save tasks to disk for recovery
3. **Distributed processing** - Support for multiple machines
4. **Advanced scheduling** - More sophisticated task scheduling algorithms
5. **Web dashboard** - Web-based monitoring and control interface

## 📝 License

This worker system is part of the Qwen Pruner project and follows the same license terms.

## 🤝 Contributing

Contributions are welcome! Please see the main project README for contribution guidelines.

## 📞 Support

For issues and questions:

1. Check the troubleshooting section above
2. Review the logs for error messages
3. Open an issue on the project repository
4. Check the monitoring metrics for system health
