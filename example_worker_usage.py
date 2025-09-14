#!/usr/bin/env python3
"""
Example Usage of the Worker System
=================================

This script demonstrates how to use the worker system for parallel processing
in the Qwen Pruner codebase.
"""

import time
import random
from typing import List, Tuple
from queue_worker_manager import Task, TaskPriority, submit_tensor_task, submit_batch_task
from worker_system_startup import initialize_worker_system, get_worker_manager, shutdown_worker_system
from worker_pool_coordinator import get_worker_pool_coordinator, start_coordinator, stop_coordinator
from worker_monitor import get_worker_monitor, start_monitoring, stop_monitoring


def example_tensor_task(task_id: str, duration: float = 1.0, complexity: int = 1000) -> str:
    """Example tensor processing task."""
    print(f"🔧 Processing tensor task {task_id} (duration: {duration}s, complexity: {complexity})")
    
    # Simulate tensor processing work
    start_time = time.time()
    result = 0
    for i in range(complexity):
        result += i * random.random()
    
    # Simulate processing time
    time.sleep(duration)
    
    processing_time = time.time() - start_time
    print(f"✅ Completed tensor task {task_id} in {processing_time:.2f}s")
    return f"Tensor task {task_id} completed with result {result:.2f}"


def example_batch_task(task_id: str, batch_size: int = 100) -> str:
    """Example batch processing task."""
    print(f"📦 Processing batch task {task_id} (batch size: {batch_size})")
    
    # Simulate batch processing work
    start_time = time.time()
    results = []
    for i in range(batch_size):
        # Simulate some computation
        result = sum(j * j for j in range(i % 100))
        results.append(result)
    
    processing_time = time.time() - start_time
    print(f"✅ Completed batch task {task_id} in {processing_time:.2f}s")
    return f"Batch task {task_id} processed {batch_size} items"


def example_memory_task(task_id: str, memory_mb: int = 50) -> str:
    """Example memory management task."""
    print(f"🧠 Processing memory task {task_id} (memory: {memory_mb}MB)")
    
    # Simulate memory operations
    start_time = time.time()
    
    # Simulate memory allocation and processing
    data = [random.random() for _ in range(memory_mb * 1000)]
    result = sum(data) / len(data)
    
    processing_time = time.time() - start_time
    print(f"✅ Completed memory task {task_id} in {processing_time:.2f}s")
    return f"Memory task {task_id} processed {memory_mb}MB of data"


def example_cuda_task(task_id: str, gpu_ops: int = 1000) -> str:
    """Example CUDA processing task."""
    print(f"🚀 Processing CUDA task {task_id} (GPU ops: {gpu_ops})")
    
    # Simulate CUDA operations
    start_time = time.time()
    
    # Simulate GPU computation
    result = 0
    for i in range(gpu_ops):
        result += i * i * random.random()
    
    processing_time = time.time() - start_time
    print(f"✅ Completed CUDA task {task_id} in {processing_time:.2f}s")
    return f"CUDA task {task_id} completed {gpu_ops} GPU operations"


def demonstrate_basic_usage():
    """Demonstrate basic worker system usage."""
    print("🚀 Starting basic worker system demonstration...")
    
    # Initialize worker system
    if not initialize_worker_system():
        print("❌ Failed to initialize worker system")
        return
    
    try:
        # Get worker manager
        manager = get_worker_manager()
        print("✅ Worker system initialized")
        
        # Submit some tasks
        print("\n📋 Submitting tasks...")
        
        # Submit tensor tasks
        futures = []
        for i in range(5):
            future = submit_tensor_task(
                example_tensor_task,
                f"tensor_task_{i}",
                duration=0.5,
                complexity=1000,
                priority=TaskPriority.NORMAL
            )
            futures.append(future)
        
        # Submit batch tasks
        for i in range(3):
            future = submit_batch_task(
                example_batch_task,
                f"batch_task_{i}",
                batch_size=200,
                priority=TaskPriority.HIGH
            )
            futures.append(future)
        
        # Wait for all tasks to complete
        print("\n⏳ Waiting for tasks to complete...")
        for i, future in enumerate(futures):
            result = future.result()
            print(f"📊 Task {i+1} result: {result}")
        
        print("✅ All tasks completed successfully!")
        
    finally:
        # Shutdown worker system
        shutdown_worker_system()
        print("🛑 Worker system shutdown complete")


def demonstrate_coordinator_usage():
    """Demonstrate worker pool coordinator usage."""
    print("\n🚀 Starting coordinator demonstration...")
    
    # Initialize worker system
    if not initialize_worker_system():
        print("❌ Failed to initialize worker system")
        return
    
    try:
        # Start coordinator
        coordinator = start_coordinator()
        print("✅ Coordinator started")
        
        # Create a batch of tasks
        tasks = []
        for i in range(10):
            task = Task(
                id=f"coord_task_{i}",
                function=example_tensor_task,
                args=(f"coord_task_{i}", 0.3, 500),
                priority=TaskPriority.NORMAL
            )
            tasks.append(task)
        
        # Distribute tasks using coordinator
        print("\n📦 Distributing tasks with coordinator...")
        results = coordinator.distribute_parallel_tasks(tasks, max_parallel=4)
        
        print(f"✅ Coordinator processed {len(results)} tasks")
        
        # Print coordination stats
        stats = coordinator.get_coordination_stats()
        print(f"📊 Coordination stats: {stats['total_tasks_distributed']} tasks distributed")
        
    finally:
        # Stop coordinator and shutdown
        stop_coordinator()
        shutdown_worker_system()
        print("🛑 Coordinator demonstration complete")


def demonstrate_monitoring():
    """Demonstrate monitoring system usage."""
    print("\n🚀 Starting monitoring demonstration...")
    
    # Initialize worker system
    if not initialize_worker_system():
        print("❌ Failed to initialize worker system")
        return
    
    try:
        # Start monitoring
        monitor = start_monitoring(monitoring_interval=2.0)
        print("✅ Monitoring started")
        
        # Submit some tasks to generate activity
        futures = []
        for i in range(8):
            future = submit_tensor_task(
                example_tensor_task,
                f"monitor_task_{i}",
                duration=1.0,
                complexity=2000,
                priority=TaskPriority.NORMAL
            )
            futures.append(future)
        
        # Wait a bit for monitoring to collect data
        print("\n⏳ Waiting for monitoring data...")
        time.sleep(10)
        
        # Get current metrics
        metrics = monitor.get_current_metrics()
        print("\n📊 Current Metrics:")
        for pool_name, pool_metrics in metrics.items():
            print(f"  {pool_name}: {pool_metrics.active_tasks} active, {pool_metrics.queue_size} queued")
        
        # Get system metrics
        system_metrics = monitor.get_system_metrics()
        if system_metrics:
            print(f"\n📈 System Metrics:")
            print(f"  Total Pools: {system_metrics.total_pools}")
            print(f"  Healthy Pools: {system_metrics.healthy_pools}")
            print(f"  Total Active Tasks: {system_metrics.total_active_tasks}")
            print(f"  Memory Usage: {system_metrics.memory_usage_mb:.1f}MB")
            print(f"  Uptime: {system_metrics.uptime_seconds:.1f}s")
        
        # Get active alerts
        alerts = monitor.get_active_alerts()
        print(f"\n🚨 Active Alerts: {len(alerts)}")
        for alert in alerts:
            print(f"  {alert.severity.upper()}: {alert.message}")
        
        # Wait for tasks to complete
        print("\n⏳ Waiting for tasks to complete...")
        for future in futures:
            result = future.result()
        
        # Export metrics
        monitor.export_metrics("example_metrics.json", hours=1)
        print("📊 Metrics exported to example_metrics.json")
        
    finally:
        # Stop monitoring and shutdown
        stop_monitoring()
        shutdown_worker_system()
        print("🛑 Monitoring demonstration complete")


def demonstrate_priority_queues():
    """Demonstrate priority queue functionality."""
    print("\n🚀 Starting priority queue demonstration...")
    
    # Initialize worker system
    if not initialize_worker_system():
        print("❌ Failed to initialize worker system")
        return
    
    try:
        # Submit tasks with different priorities
        futures = []
        
        # Low priority tasks (should be processed last)
        for i in range(3):
            future = submit_tensor_task(
                example_tensor_task,
                f"low_priority_{i}",
                duration=0.5,
                complexity=1000,
                priority=TaskPriority.LOW
            )
            futures.append(future)
        
        # High priority tasks (should be processed first)
        for i in range(3):
            future = submit_tensor_task(
                example_tensor_task,
                f"high_priority_{i}",
                duration=0.5,
                complexity=1000,
                priority=TaskPriority.HIGH
            )
            futures.append(future)
        
        # Critical priority tasks (should be processed immediately)
        for i in range(2):
            future = submit_tensor_task(
                example_tensor_task,
                f"critical_priority_{i}",
                duration=0.5,
                complexity=1000,
                priority=TaskPriority.CRITICAL
            )
            futures.append(future)
        
        # Wait for all tasks to complete
        print("\n⏳ Waiting for tasks to complete (note the processing order)...")
        for i, future in enumerate(futures):
            result = future.result()
            print(f"📊 Task {i+1} completed: {result}")
        
        print("✅ Priority queue demonstration complete")
        
    finally:
        # Shutdown worker system
        shutdown_worker_system()
        print("🛑 Priority queue demonstration complete")


def main():
    """Main demonstration function."""
    print("🎯 Worker System Usage Examples")
    print("=" * 50)
    
    try:
        # Run demonstrations
        demonstrate_basic_usage()
        demonstrate_coordinator_usage()
        demonstrate_monitoring()
        demonstrate_priority_queues()
        
        print("\n🎉 All demonstrations completed successfully!")
        print("\n💡 Key Takeaways:")
        print("  • Use initialize_worker_system() to start the system")
        print("  • Submit tasks using submit_tensor_task(), submit_batch_task(), etc.")
        print("  • Use the coordinator for parallel task distribution")
        print("  • Monitor system health with the monitoring system")
        print("  • Always call shutdown_worker_system() when done")
        print("  • Use appropriate task priorities for better performance")
        
    except KeyboardInterrupt:
        print("\n🛑 Demonstration interrupted by user")
    except Exception as e:
        print(f"\n❌ Demonstration failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
