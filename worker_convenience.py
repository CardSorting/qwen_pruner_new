#!/usr/bin/env python3
"""
Worker System Convenience Functions
==================================

This module provides convenient functions for common worker system operations.
It depends on worker_types and queue_worker_manager_core modules.
"""

import time
from typing import Callable, Optional, List, Dict, Any
from concurrent.futures import Future

from worker_types import Task, TaskPriority, TaskResult
from queue_worker_manager_core import get_queue_worker_manager


def submit_tensor_task(function: Callable, *args, priority: TaskPriority = TaskPriority.NORMAL, 
                      task_id: Optional[str] = None, **kwargs) -> Future:
    """Submit a task to the tensor processing worker pool."""
    manager = get_queue_worker_manager()
    task = Task(
        id=task_id or f"tensor_task_{int(time.time() * 1000)}",
        function=function,
        args=args,
        kwargs=kwargs,
        priority=priority
    )
    return manager.submit_task(task, "tensor_processing")


def submit_batch_task(function: Callable, *args, priority: TaskPriority = TaskPriority.NORMAL,
                     task_id: Optional[str] = None, **kwargs) -> Future:
    """Submit a task to the batch processing worker pool."""
    manager = get_queue_worker_manager()
    task = Task(
        id=task_id or f"batch_task_{int(time.time() * 1000)}",
        function=function,
        args=args,
        kwargs=kwargs,
        priority=priority
    )
    return manager.submit_task(task, "batch_processing")


def submit_memory_task(function: Callable, *args, priority: TaskPriority = TaskPriority.HIGH,
                      task_id: Optional[str] = None, **kwargs) -> Future:
    """Submit a task to the memory management worker pool."""
    manager = get_queue_worker_manager()
    task = Task(
        id=task_id or f"memory_task_{int(time.time() * 1000)}",
        function=function,
        args=args,
        kwargs=kwargs,
        priority=priority
    )
    return manager.submit_task(task, "memory_management")


def submit_cuda_task(function: Callable, *args, priority: TaskPriority = TaskPriority.HIGH,
                    task_id: Optional[str] = None, **kwargs) -> Future:
    """Submit a task to the CUDA processing worker pool."""
    manager = get_queue_worker_manager()
    task = Task(
        id=task_id or f"cuda_task_{int(time.time() * 1000)}",
        function=function,
        args=args,
        kwargs=kwargs,
        priority=priority
    )
    return manager.submit_task(task, "cuda_processing")


def submit_task_to_pool(pool_name: str, function: Callable, *args, 
                       priority: TaskPriority = TaskPriority.NORMAL,
                       task_id: Optional[str] = None, **kwargs) -> Future:
    """Submit a task to a specific worker pool."""
    manager = get_queue_worker_manager()
    task = Task(
        id=task_id or f"{pool_name}_task_{int(time.time() * 1000)}",
        function=function,
        args=args,
        kwargs=kwargs,
        priority=priority
    )
    return manager.submit_task(task, pool_name)


def submit_batch_to_pool(pool_name: str, tasks: List[Task]) -> List[Future]:
    """Submit a batch of tasks to a specific worker pool."""
    manager = get_queue_worker_manager()
    return manager.submit_batch(tasks, pool_name)


def create_task(function: Callable, *args, priority: TaskPriority = TaskPriority.NORMAL,
               task_id: Optional[str] = None, max_retries: int = 3, **kwargs) -> Task:
    """Create a task object."""
    return Task(
        id=task_id or f"task_{int(time.time() * 1000)}",
        function=function,
        args=args,
        kwargs=kwargs,
        priority=priority,
        max_retries=max_retries
    )


def create_batch_tasks(functions_and_args: List[tuple], priority: TaskPriority = TaskPriority.NORMAL,
                      base_task_id: Optional[str] = None) -> List[Task]:
    """Create a batch of tasks from a list of (function, args, kwargs) tuples."""
    tasks = []
    base_id = base_task_id or f"batch_{int(time.time() * 1000)}"
    
    for i, item in enumerate(functions_and_args):
        if len(item) == 2:
            function, args = item
            kwargs = {}
        elif len(item) == 3:
            function, args, kwargs = item
        else:
            raise ValueError("Each item must be (function, args) or (function, args, kwargs)")
        
        task = Task(
            id=f"{base_id}_{i}",
            function=function,
            args=args,
            kwargs=kwargs,
            priority=priority
        )
        tasks.append(task)
    
    return tasks


def wait_for_tasks(futures: List[Future], timeout: Optional[float] = None) -> List[TaskResult]:
    """Wait for a list of futures to complete and return results."""
    results = []
    
    for future in futures:
        try:
            result = future.result(timeout=timeout)
            if isinstance(result, TaskResult):
                results.append(result)
            else:
                # Create a TaskResult from the raw result
                task_result = TaskResult(
                    task_id="unknown",
                    success=True,
                    result=result,
                    processing_time=0.0
                )
                results.append(task_result)
        except Exception as e:
            # Create error TaskResult
            task_result = TaskResult(
                task_id="unknown",
                success=False,
                error=e,
                processing_time=0.0
            )
            results.append(task_result)
    
    return results


def wait_for_task(future: Future, timeout: Optional[float] = None) -> TaskResult:
    """Wait for a single future to complete and return result."""
    try:
        result = future.result(timeout=timeout)
        if isinstance(result, TaskResult):
            return result
        else:
            # Create a TaskResult from the raw result
            return TaskResult(
                task_id="unknown",
                success=True,
                result=result,
                processing_time=0.0
            )
    except Exception as e:
        # Create error TaskResult
        return TaskResult(
            task_id="unknown",
            success=False,
            error=e,
            processing_time=0.0
        )


def get_system_status() -> Dict[str, Any]:
    """Get current system status."""
    manager = get_queue_worker_manager()
    return {
        'running': manager.is_running(),
        'uptime_seconds': manager.get_uptime(),
        'pool_count': manager.get_pool_count(),
        'pool_names': manager.get_pool_names(),
        'performance_summary': manager.get_performance_summary(),
        'health': manager.get_system_health()
    }


def get_pool_status(pool_name: str) -> Optional[Dict[str, Any]]:
    """Get status of a specific worker pool."""
    manager = get_queue_worker_manager()
    pool = manager.get_worker_pool(pool_name)
    if not pool:
        return None
    
    return {
        'name': pool_name,
        'running': pool.running,
        'uptime_seconds': pool.get_uptime(),
        'stats': pool.get_stats(),
        'queue_stats': pool.get_queue_stats(),
        'performance_metrics': pool.get_performance_metrics(),
        'is_healthy': pool.is_healthy()
    }


def get_all_pool_status() -> Dict[str, Dict[str, Any]]:
    """Get status of all worker pools."""
    manager = get_queue_worker_manager()
    status = {}
    
    for pool_name in manager.get_pool_names():
        pool_status = get_pool_status(pool_name)
        if pool_status:
            status[pool_name] = pool_status
    
    return status


def clear_all_queues():
    """Clear all task queues."""
    manager = get_queue_worker_manager()
    manager.clear_all_queues()


def reset_all_stats():
    """Reset statistics for all worker pools."""
    manager = get_queue_worker_manager()
    manager.reset_all_stats()


def scale_pool(pool_name: str, new_worker_count: int):
    """Scale a specific worker pool."""
    manager = get_queue_worker_manager()
    manager.scale_pool(pool_name, new_worker_count)


def wait_for_completion(timeout: Optional[float] = None) -> bool:
    """Wait for all active tasks to complete."""
    manager = get_queue_worker_manager()
    return manager.wait_for_completion(timeout)


def is_system_healthy() -> bool:
    """Check if the worker system is healthy."""
    manager = get_queue_worker_manager()
    health = manager.health_check()
    return health.system_running and health.healthy_pools == health.total_pools


def get_health_summary() -> Dict[str, Any]:
    """Get a summary of system health."""
    manager = get_queue_worker_manager()
    health = manager.health_check()
    
    return {
        'system_running': health.system_running,
        'total_pools': health.total_pools,
        'healthy_pools': health.healthy_pools,
        'unhealthy_pools': health.total_pools - health.healthy_pools,
        'health_percentage': (health.healthy_pools / health.total_pools * 100) if health.total_pools > 0 else 0,
        'total_active_tasks': health.total_active_tasks,
        'total_queue_size': health.total_queue_size,
        'pool_health': health.pool_health
    }


def submit_priority_task(function: Callable, *args, priority: TaskPriority = TaskPriority.CRITICAL,
                        pool_name: Optional[str] = None, task_id: Optional[str] = None, **kwargs) -> Future:
    """Submit a high-priority task."""
    if pool_name:
        return submit_task_to_pool(pool_name, function, *args, priority=priority, task_id=task_id, **kwargs)
    else:
        # Default to tensor processing for high-priority tasks
        return submit_tensor_task(function, *args, priority=priority, task_id=task_id, **kwargs)


def submit_background_task(function: Callable, *args, pool_name: Optional[str] = None,
                          task_id: Optional[str] = None, **kwargs) -> Future:
    """Submit a background task (low priority)."""
    if pool_name:
        return submit_task_to_pool(pool_name, function, *args, priority=TaskPriority.BACKGROUND, task_id=task_id, **kwargs)
    else:
        # Default to batch processing for background tasks
        return submit_batch_task(function, *args, priority=TaskPriority.BACKGROUND, task_id=task_id, **kwargs)


def create_parallel_tasks(function: Callable, args_list: List[tuple], 
                         priority: TaskPriority = TaskPriority.NORMAL,
                         pool_name: str = "tensor_processing") -> List[Future]:
    """Create and submit multiple parallel tasks."""
    futures = []
    
    for i, args in enumerate(args_list):
        task_id = f"parallel_{int(time.time() * 1000)}_{i}"
        future = submit_task_to_pool(pool_name, function, *args, priority=priority, task_id=task_id)
        futures.append(future)
    
    return futures


def execute_parallel_tasks(function: Callable, args_list: List[tuple], 
                          priority: TaskPriority = TaskPriority.NORMAL,
                          pool_name: str = "tensor_processing",
                          timeout: Optional[float] = None) -> List[TaskResult]:
    """Execute multiple parallel tasks and wait for results."""
    futures = create_parallel_tasks(function, args_list, priority, pool_name)
    return wait_for_tasks(futures, timeout)


def get_task_result_summary(results: List[TaskResult]) -> Dict[str, Any]:
    """Get a summary of task results."""
    total_tasks = len(results)
    successful_tasks = sum(1 for r in results if r.success)
    failed_tasks = total_tasks - successful_tasks
    
    total_processing_time = sum(r.processing_time for r in results)
    avg_processing_time = total_processing_time / total_tasks if total_tasks > 0 else 0.0
    
    return {
        'total_tasks': total_tasks,
        'successful_tasks': successful_tasks,
        'failed_tasks': failed_tasks,
        'success_rate': successful_tasks / total_tasks if total_tasks > 0 else 0.0,
        'total_processing_time': total_processing_time,
        'avg_processing_time': avg_processing_time,
        'min_processing_time': min((r.processing_time for r in results), default=0.0),
        'max_processing_time': max((r.processing_time for r in results), default=0.0)
    }
