#!/usr/bin/env python3
"""
Individual Worker Pool Implementation
====================================

This module provides the implementation of individual worker pools.
It depends only on worker_types and priority_queue modules.
"""

import threading
import time
from typing import Dict, List, Optional, Union
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, Future

from worker_types import (
    Task, TaskResult, WorkerPoolConfig, WorkerPoolStats, WorkerType
)
from priority_queue import PriorityQueue, SimpleQueue
from logger import LoggerMixin


class WorkerPool(LoggerMixin):
    """Individual worker pool for processing tasks."""
    
    def __init__(self, config: WorkerPoolConfig):
        super().__init__()
        self.config = config
        self.executor: Optional[Union[ThreadPoolExecutor, ProcessPoolExecutor]] = None
        self.task_queue = PriorityQueue() if config.enable_priority_queue else SimpleQueue()
        self.running = False
        self.worker_threads: List[threading.Thread] = []
        self.active_tasks: Dict[str, Future] = {}
        self.completed_tasks: List[TaskResult] = []
        self.stats = WorkerPoolStats()
        self._lock = threading.Lock()
        self._shutdown_event = threading.Event()
        self._start_time = time.time()
    
    def start(self):
        """Start the worker pool."""
        if self.running:
            return
        
        self.log_info(f"🚀 Starting worker pool: {self.config.name}")
        
        # Initialize executor based on worker type
        if self.config.worker_type == WorkerType.THREAD:
            self.executor = ThreadPoolExecutor(max_workers=self.config.max_workers)
        elif self.config.worker_type == WorkerType.PROCESS:
            self.executor = ProcessPoolExecutor(max_workers=self.config.max_workers)
        else:
            # For CUDA workers, use threads but with CUDA context
            self.executor = ThreadPoolExecutor(max_workers=self.config.max_workers)
        
        self.running = True
        self._shutdown_event.clear()
        self._start_time = time.time()
        
        # Start worker threads
        for i in range(self.config.max_workers):
            worker_thread = threading.Thread(
                target=self._worker_loop,
                name=f"{self.config.name}-worker-{i}",
                daemon=True
            )
            worker_thread.start()
            self.worker_threads.append(worker_thread)
        
        self.log_info(f"✅ Worker pool {self.config.name} started with {self.config.max_workers} workers")
    
    def stop(self, timeout: float = 30.0):
        """Stop the worker pool gracefully."""
        if not self.running:
            return
        
        self.log_info(f"🛑 Stopping worker pool: {self.config.name}")
        
        self.running = False
        self._shutdown_event.set()
        
        # Wait for all tasks to complete
        if self.executor:
            self.executor.shutdown(wait=True, timeout=timeout)
        
        # Wait for worker threads to finish
        for thread in self.worker_threads:
            thread.join(timeout=5.0)
        
        self.worker_threads.clear()
        self.log_info(f"✅ Worker pool {self.config.name} stopped")
    
    def submit_task(self, task: Task) -> Future:
        """Submit a task to the worker pool."""
        if not self.running:
            raise RuntimeError(f"Worker pool {self.config.name} is not running")
        
        # Add task to queue
        self.task_queue.put(task)
        
        # Submit to executor
        future = self.executor.submit(self._process_task, task)
        
        with self._lock:
            self.active_tasks[task.id] = future
        
        return future
    
    def submit_batch(self, tasks: List[Task]) -> List[Future]:
        """Submit a batch of tasks."""
        futures = []
        for task in tasks:
            future = self.submit_task(task)
            futures.append(future)
        return futures
    
    def _worker_loop(self):
        """Main worker loop for processing tasks."""
        worker_id = threading.current_thread().name
        
        while self.running and not self._shutdown_event.is_set():
            try:
                # Get task from queue
                task = self.task_queue.get(timeout=1.0)
                
                if task is None:
                    continue
                
                # Process the task
                self._process_task(task)
                
            except Exception as e:
                self.log_error(f"Worker {worker_id} error: {e}")
    
    def _process_task(self, task: Task) -> TaskResult:
        """Process a single task."""
        start_time = time.time()
        worker_id = threading.current_thread().name
        
        try:
            # Execute the task
            result = task.function(*task.args, **task.kwargs)
            
            # Create successful result
            task_result = TaskResult(
                task_id=task.id,
                success=True,
                result=result,
                processing_time=time.time() - start_time,
                worker_id=worker_id
            )
            
        except Exception as e:
            # Handle task failure
            task_result = TaskResult(
                task_id=task.id,
                success=False,
                error=e,
                processing_time=time.time() - start_time,
                worker_id=worker_id
            )
            
            # Retry logic
            if task.retries < task.max_retries:
                task.retries += 1
                self.log_warning(f"Task {task.id} failed, retrying ({task.retries}/{task.max_retries}): {e}")
                time.sleep(0.1)  # Brief delay before retry
                return self._process_task(task)
            else:
                self.log_error(f"Task {task.id} failed after {task.max_retries} retries: {e}")
        
        # Update statistics
        self._update_stats(task_result)
        
        # Store completed task
        with self._lock:
            self.completed_tasks.append(task_result)
            if task.id in self.active_tasks:
                del self.active_tasks[task.id]
        
        return task_result
    
    def _update_stats(self, task_result: TaskResult):
        """Update worker pool statistics."""
        with self._lock:
            if task_result.success:
                self.stats.tasks_processed += 1
            else:
                self.stats.tasks_failed += 1
            
            self.stats.total_processing_time += task_result.processing_time
            
            total_tasks = self.stats.tasks_processed + self.stats.tasks_failed
            if total_tasks > 0:
                self.stats.avg_processing_time = self.stats.total_processing_time / total_tasks
            
            # Update active tasks count
            self.stats.active_tasks = len(self.active_tasks)
            self.stats.completed_tasks = len(self.completed_tasks)
            self.stats.queue_size = self.task_queue.size()
            self.stats.running = self.running
    
    def get_stats(self) -> WorkerPoolStats:
        """Get worker pool statistics."""
        with self._lock:
            # Update current stats
            self.stats.active_tasks = len(self.active_tasks)
            self.stats.completed_tasks = len(self.completed_tasks)
            self.stats.queue_size = self.task_queue.size()
            self.stats.running = self.running
            
            # Calculate worker utilization
            if self.config.max_workers > 0:
                self.stats.worker_utilization = self.stats.active_tasks / self.config.max_workers
            
            return WorkerPoolStats(
                tasks_processed=self.stats.tasks_processed,
                tasks_failed=self.stats.tasks_failed,
                total_processing_time=self.stats.total_processing_time,
                avg_processing_time=self.stats.avg_processing_time,
                worker_utilization=self.stats.worker_utilization,
                active_tasks=self.stats.active_tasks,
                completed_tasks=self.stats.completed_tasks,
                queue_size=self.stats.queue_size,
                running=self.stats.running
            )
    
    def get_queue_stats(self) -> Dict:
        """Get queue statistics."""
        return self.task_queue.get_stats()
    
    def get_detailed_queue_stats(self):
        """Get detailed queue statistics."""
        if hasattr(self.task_queue, 'get_detailed_stats'):
            return self.task_queue.get_detailed_stats()
        return self.task_queue.get_stats()
    
    def clear_queue(self):
        """Clear all tasks from the queue."""
        self.task_queue.clear()
        with self._lock:
            self.stats.queue_size = 0
    
    def get_active_task_ids(self) -> List[str]:
        """Get list of active task IDs."""
        with self._lock:
            return list(self.active_tasks.keys())
    
    def get_completed_task_results(self) -> List[TaskResult]:
        """Get list of completed task results."""
        with self._lock:
            return self.completed_tasks.copy()
    
    def get_uptime(self) -> float:
        """Get worker pool uptime in seconds."""
        if self.running:
            return time.time() - self._start_time
        return 0.0
    
    def is_healthy(self) -> bool:
        """Check if the worker pool is healthy."""
        if not self.running:
            return False
        
        # Check if executor is still valid
        if not self.executor:
            return False
        
        # Check if worker threads are still alive
        alive_threads = sum(1 for thread in self.worker_threads if thread.is_alive())
        if alive_threads == 0:
            return False
        
        # Check for excessive failures
        total_tasks = self.stats.tasks_processed + self.stats.tasks_failed
        if total_tasks > 10:  # Only check after some tasks have been processed
            failure_rate = self.stats.tasks_failed / total_tasks
            if failure_rate > 0.5:  # More than 50% failure rate
                return False
        
        return True
    
    def scale_workers(self, new_worker_count: int):
        """Scale the number of workers."""
        if not self.running:
            raise RuntimeError("Cannot scale workers when pool is not running")
        
        if new_worker_count < self.config.min_workers:
            new_worker_count = self.config.min_workers
        elif new_worker_count > self.config.max_workers_limit:
            new_worker_count = self.config.max_workers_limit
        
        current_workers = len(self.worker_threads)
        
        if new_worker_count > current_workers:
            # Scale up
            for i in range(current_workers, new_worker_count):
                worker_thread = threading.Thread(
                    target=self._worker_loop,
                    name=f"{self.config.name}-worker-{i}",
                    daemon=True
                )
                worker_thread.start()
                self.worker_threads.append(worker_thread)
            
            self.log_info(f"📈 Scaled up {self.config.name} to {new_worker_count} workers")
        
        elif new_worker_count < current_workers:
            # Scale down - this is more complex as we need to wait for workers to finish
            # For now, we'll just update the config and let natural attrition handle it
            self.log_info(f"📉 Scaling down {self.config.name} to {new_worker_count} workers (gradual)")
        
        self.config.max_workers = new_worker_count
    
    def get_config(self) -> WorkerPoolConfig:
        """Get the current configuration."""
        return self.config
    
    def update_config(self, new_config: WorkerPoolConfig):
        """Update the worker pool configuration."""
        if new_config.name != self.config.name:
            raise ValueError("Cannot change pool name")
        
        # Update configuration
        self.config = new_config
        
        # If running, we might need to restart to apply some changes
        if self.running:
            self.log_info(f"📝 Updated configuration for {self.config.name}")
    
    def reset_stats(self):
        """Reset all statistics."""
        with self._lock:
            self.stats = WorkerPoolStats()
            self.completed_tasks.clear()
            self._start_time = time.time()
    
    def get_performance_metrics(self) -> Dict:
        """Get detailed performance metrics."""
        stats = self.get_stats()
        uptime = self.get_uptime()
        
        return {
            'pool_name': self.config.name,
            'uptime_seconds': uptime,
            'tasks_per_second': stats.tasks_processed / uptime if uptime > 0 else 0,
            'avg_processing_time': stats.avg_processing_time,
            'worker_utilization': stats.worker_utilization,
            'queue_size': stats.queue_size,
            'active_tasks': stats.active_tasks,
            'completed_tasks': stats.completed_tasks,
            'failed_tasks': stats.tasks_failed,
            'success_rate': stats.tasks_processed / (stats.tasks_processed + stats.tasks_failed) if (stats.tasks_processed + stats.tasks_failed) > 0 else 1.0,
            'is_healthy': self.is_healthy()
        }
