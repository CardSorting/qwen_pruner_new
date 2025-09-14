#!/usr/bin/env python3
"""
Queue Worker Manager - Refactored
================================

This is the new refactored version of the queue worker manager that imports
from smaller, focused modules to avoid circular dependencies and improve maintainability.

This module serves as the main entry point and re-exports all the functionality
from the smaller modules.
"""

# Import all the refactored modules
from worker_types import (
    TaskPriority, WorkerType, Task, TaskResult, WorkerPoolConfig,
    WorkerPoolStats, QueueStats, SystemHealth
)

from priority_queue import PriorityQueue, SimpleQueue

from worker_pool_config import (
    WorkerPoolConfigManager, get_config_manager, get_default_configs,
    create_configs_from_env, create_configs_from_dict
)

from worker_pool import WorkerPool

from queue_worker_manager_core import (
    QueueWorkerManager, get_queue_worker_manager, initialize_default_worker_pools,
    start_worker_system, stop_worker_system, cleanup_worker_system
)

from worker_convenience import (
    submit_tensor_task, submit_batch_task, submit_memory_task, submit_cuda_task,
    submit_task_to_pool, submit_batch_to_pool, create_task, create_batch_tasks,
    wait_for_tasks, wait_for_task, get_system_status, get_pool_status,
    get_all_pool_status, clear_all_queues, reset_all_stats, scale_pool,
    wait_for_completion, is_system_healthy, get_health_summary,
    submit_priority_task, submit_background_task, create_parallel_tasks,
    execute_parallel_tasks, get_task_result_summary
)

# Re-export everything for backward compatibility
__all__ = [
    # Types and enums
    'TaskPriority', 'WorkerType', 'Task', 'TaskResult', 'WorkerPoolConfig',
    'WorkerPoolStats', 'QueueStats', 'SystemHealth',
    
    # Queue implementations
    'PriorityQueue', 'SimpleQueue',
    
    # Configuration management
    'WorkerPoolConfigManager', 'get_config_manager', 'get_default_configs',
    'create_configs_from_env', 'create_configs_from_dict',
    
    # Worker pool
    'WorkerPool',
    
    # Core manager
    'QueueWorkerManager', 'get_queue_worker_manager', 'initialize_default_worker_pools',
    'start_worker_system', 'stop_worker_system', 'cleanup_worker_system',
    
    # Convenience functions
    'submit_tensor_task', 'submit_batch_task', 'submit_memory_task', 'submit_cuda_task',
    'submit_task_to_pool', 'submit_batch_to_pool', 'create_task', 'create_batch_tasks',
    'wait_for_tasks', 'wait_for_task', 'get_system_status', 'get_pool_status',
    'get_all_pool_status', 'clear_all_queues', 'reset_all_stats', 'scale_pool',
    'wait_for_completion', 'is_system_healthy', 'get_health_summary',
    'submit_priority_task', 'submit_background_task', 'create_parallel_tasks',
    'execute_parallel_tasks', 'get_task_result_summary'
]


# Example usage function
def example_usage():
    """Example of how to use the refactored worker system."""
    import time
    
    def example_task(task_id: str, duration: float = 1.0):
        """Example task function."""
        print(f"Processing task {task_id} for {duration} seconds...")
        time.sleep(duration)
        return f"Completed {task_id}"
    
    # Initialize and start the worker system
    manager = initialize_default_worker_pools()
    manager.start_all_worker_pools()
    
    try:
        # Submit some example tasks using convenience functions
        futures = []
        for i in range(10):
            future = submit_tensor_task(
                example_task, 
                f"task_{i}", 
                0.5,
                priority=TaskPriority.NORMAL
            )
            futures.append(future)
        
        # Wait for completion
        results = wait_for_tasks(futures)
        
        # Print results
        for result in results:
            if result.success:
                print(f"Task result: {result.result}")
            else:
                print(f"Task failed: {result.error}")
        
        # Print system status
        status = get_system_status()
        print(f"System status: {status}")
        
        # Print performance summary
        summary = manager.get_performance_summary()
        print(f"Performance summary: {summary}")
        
    finally:
        # Clean shutdown
        manager.stop_all_worker_pools()


if __name__ == "__main__":
    example_usage()
