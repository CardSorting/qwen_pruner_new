#!/usr/bin/env python3
"""
Worker Pool Coordinator
=======================

This module provides coordination between different worker pools for batching
and parallel processing. It manages task distribution, load balancing, and
resource optimization across multiple worker pools.
"""

import time
import threading
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
from queue_worker_manager import (
    get_queue_worker_manager,
    Task,
    TaskPriority,
    TaskResult,
    WorkerPool
)
from logger import LoggerMixin


@dataclass
class BatchJob:
    """Represents a batch job to be processed."""
    id: str
    tasks: List[Task]
    priority: TaskPriority = TaskPriority.NORMAL
    target_pool: Optional[str] = None
    batch_size: int = 10
    timeout: Optional[float] = None
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class LoadBalancingConfig:
    """Configuration for load balancing across worker pools."""
    enable_load_balancing: bool = True
    balance_interval: float = 5.0  # seconds
    max_queue_size_threshold: int = 100
    worker_utilization_threshold: float = 0.8
    enable_auto_scaling: bool = False
    scale_up_threshold: float = 0.9
    scale_down_threshold: float = 0.3


class WorkerPoolCoordinator(LoggerMixin):
    """Coordinates multiple worker pools for optimal task distribution."""
    
    def __init__(self, load_balancing_config: Optional[LoadBalancingConfig] = None):
        super().__init__()
        self.manager = get_queue_worker_manager()
        self.load_balancing_config = load_balancing_config or LoadBalancingConfig()
        self.running = False
        self._lock = threading.Lock()
        self._load_balancer_thread: Optional[threading.Thread] = None
        self._shutdown_event = threading.Event()
        
        # Task distribution statistics
        self.distribution_stats = {
            'total_tasks_distributed': 0,
            'tasks_by_pool': {},
            'load_balance_operations': 0,
            'auto_scale_operations': 0
        }
    
    def start(self):
        """Start the coordinator."""
        if self.running:
            return
        
        self.log_info("🚀 Starting worker pool coordinator...")
        self.running = True
        self._shutdown_event.clear()
        
        # Start load balancer if enabled
        if self.load_balancing_config.enable_load_balancing:
            self._start_load_balancer()
        
        self.log_info("✅ Worker pool coordinator started")
    
    def stop(self):
        """Stop the coordinator."""
        if not self.running:
            return
        
        self.log_info("🛑 Stopping worker pool coordinator...")
        self.running = False
        self._shutdown_event.set()
        
        # Stop load balancer
        if self._load_balancer_thread:
            self._load_balancer_thread.join(timeout=5.0)
        
        self.log_info("✅ Worker pool coordinator stopped")
    
    def distribute_batch_job(self, batch_job: BatchJob) -> List[TaskResult]:
        """Distribute a batch job across appropriate worker pools."""
        if not self.running:
            raise RuntimeError("Coordinator is not running")
        
        self.log_info(f"📦 Distributing batch job {batch_job.id} with {len(batch_job.tasks)} tasks")
        
        # Determine target pools for the batch
        target_pools = self._select_target_pools(batch_job)
        
        # Distribute tasks across pools
        results = []
        tasks_per_pool = self._calculate_tasks_per_pool(len(batch_job.tasks), len(target_pools))
        
        task_index = 0
        for pool_name, task_count in zip(target_pools, tasks_per_pool):
            pool_tasks = batch_job.tasks[task_index:task_index + task_count]
            
            if pool_tasks:
                pool_results = self._submit_tasks_to_pool(pool_name, pool_tasks, batch_job.priority)
                results.extend(pool_results)
                
                # Update statistics
                with self._lock:
                    self.distribution_stats['total_tasks_distributed'] += len(pool_tasks)
                    if pool_name not in self.distribution_stats['tasks_by_pool']:
                        self.distribution_stats['tasks_by_pool'][pool_name] = 0
                    self.distribution_stats['tasks_by_pool'][pool_name] += len(pool_tasks)
            
            task_index += task_count
        
        self.log_info(f"✅ Distributed {len(batch_job.tasks)} tasks across {len(target_pools)} pools")
        return results
    
    def distribute_parallel_tasks(self, tasks: List[Task], max_parallel: Optional[int] = None) -> List[TaskResult]:
        """Distribute tasks for parallel processing with load balancing."""
        if not tasks:
            return []
        
        if max_parallel is None:
            max_parallel = len(self.manager.worker_pools)
        
        # Create batch job
        batch_job = BatchJob(
            id=f"parallel_batch_{int(time.time() * 1000)}",
            tasks=tasks,
            priority=TaskPriority.NORMAL,
            batch_size=1  # Process tasks individually for maximum parallelism
        )
        
        return self.distribute_batch_job(batch_job)
    
    def submit_priority_task(self, task: Task, preferred_pool: Optional[str] = None) -> TaskResult:
        """Submit a high-priority task to the most appropriate pool."""
        if not self.running:
            raise RuntimeError("Coordinator is not running")
        
        # Select best pool for the task
        if preferred_pool:
            target_pool = preferred_pool
        else:
            target_pool = self._select_best_pool_for_task(task)
        
        # Submit to selected pool
        pool = self.manager.get_worker_pool(target_pool)
        if not pool:
            raise ValueError(f"Worker pool '{target_pool}' not found")
        
        future = pool.submit_task(task)
        result = future.result()
        
        # Update statistics
        with self._lock:
            self.distribution_stats['total_tasks_distributed'] += 1
            if target_pool not in self.distribution_stats['tasks_by_pool']:
                self.distribution_stats['tasks_by_pool'][target_pool] = 0
            self.distribution_stats['tasks_by_pool'][target_pool] += 1
        
        return result
    
    def _select_target_pools(self, batch_job: BatchJob) -> List[str]:
        """Select target pools for a batch job."""
        if batch_job.target_pool:
            return [batch_job.target_pool]
        
        # Get available pools
        available_pools = list(self.manager.worker_pools.keys())
        
        # Filter pools based on task characteristics
        suitable_pools = []
        for pool_name in available_pools:
            if self._is_pool_suitable_for_batch(pool_name, batch_job):
                suitable_pools.append(pool_name)
        
        # If no suitable pools found, use all available pools
        if not suitable_pools:
            suitable_pools = available_pools
        
        return suitable_pools
    
    def _is_pool_suitable_for_batch(self, pool_name: str, batch_job: BatchJob) -> bool:
        """Check if a pool is suitable for a batch job."""
        pool = self.manager.get_worker_pool(pool_name)
        if not pool:
            return False
        
        # Check pool capacity
        stats = pool.get_stats()
        if stats['active_tasks'] >= pool.config.max_workers * 2:
            return False
        
        # Check queue size
        queue_stats = pool.get_queue_stats()
        total_queue_size = sum(queue_stats.values()) if isinstance(queue_stats, dict) else queue_stats.get('total', 0)
        if total_queue_size > self.load_balancing_config.max_queue_size_threshold:
            return False
        
        return True
    
    def _calculate_tasks_per_pool(self, total_tasks: int, num_pools: int) -> List[int]:
        """Calculate how many tasks to assign to each pool."""
        if num_pools == 0:
            return []
        
        base_tasks = total_tasks // num_pools
        remainder = total_tasks % num_pools
        
        tasks_per_pool = [base_tasks] * num_pools
        
        # Distribute remainder tasks
        for i in range(remainder):
            tasks_per_pool[i] += 1
        
        return tasks_per_pool
    
    def _submit_tasks_to_pool(self, pool_name: str, tasks: List[Task], priority: TaskPriority) -> List[TaskResult]:
        """Submit tasks to a specific pool."""
        pool = self.manager.get_worker_pool(pool_name)
        if not pool:
            raise ValueError(f"Worker pool '{pool_name}' not found")
        
        # Submit tasks
        futures = pool.submit_batch(tasks)
        
        # Collect results
        results = []
        for future in futures:
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                # Create error result
                error_result = TaskResult(
                    task_id="unknown",
                    success=False,
                    error=e,
                    processing_time=0.0
                )
                results.append(error_result)
        
        return results
    
    def _select_best_pool_for_task(self, task: Task) -> str:
        """Select the best pool for a specific task."""
        available_pools = list(self.manager.worker_pools.keys())
        
        if not available_pools:
            raise RuntimeError("No worker pools available")
        
        # Simple round-robin for now, can be enhanced with more sophisticated logic
        # based on task characteristics, pool load, etc.
        return available_pools[0]
    
    def _start_load_balancer(self):
        """Start the load balancing thread."""
        self._load_balancer_thread = threading.Thread(
            target=self._load_balancer_loop,
            name="load-balancer",
            daemon=True
        )
        self._load_balancer_thread.start()
        self.log_info("⚖️ Load balancer started")
    
    def _load_balancer_loop(self):
        """Main load balancing loop."""
        while self.running and not self._shutdown_event.is_set():
            try:
                self._perform_load_balancing()
                time.sleep(self.load_balancing_config.balance_interval)
            except Exception as e:
                self.log_error(f"Load balancer error: {e}")
                time.sleep(1.0)
    
    def _perform_load_balancing(self):
        """Perform load balancing across worker pools."""
        with self._lock:
            self.distribution_stats['load_balance_operations'] += 1
        
        # Check each pool's load
        overloaded_pools = []
        underloaded_pools = []
        
        for pool_name, pool in self.manager.worker_pools.items():
            stats = pool.get_stats()
            queue_stats = pool.get_queue_stats()
            
            # Calculate load metrics
            active_tasks = stats['active_tasks']
            queue_size = sum(queue_stats.values()) if isinstance(queue_stats, dict) else queue_stats.get('total', 0)
            total_load = active_tasks + queue_size
            
            # Determine if pool is overloaded or underloaded
            max_capacity = pool.config.max_workers * 3  # Allow some queuing
            
            if total_load > max_capacity * self.load_balancing_config.worker_utilization_threshold:
                overloaded_pools.append((pool_name, total_load))
            elif total_load < max_capacity * 0.3:
                underloaded_pools.append((pool_name, total_load))
        
        # Log load balancing information
        if overloaded_pools or underloaded_pools:
            self.log_info(f"⚖️ Load balancing: {len(overloaded_pools)} overloaded, {len(underloaded_pools)} underloaded pools")
        
        # Perform auto-scaling if enabled
        if self.load_balancing_config.enable_auto_scaling:
            self._perform_auto_scaling(overloaded_pools, underloaded_pools)
    
    def _perform_auto_scaling(self, overloaded_pools: List[Tuple[str, int]], 
                            underloaded_pools: List[Tuple[str, int]]):
        """Perform auto-scaling of worker pools."""
        # Scale up overloaded pools
        for pool_name, load in overloaded_pools:
            pool = self.manager.get_worker_pool(pool_name)
            if pool and pool.config.max_workers < self.load_balancing_config.max_workers_limit:
                # Increase worker count
                new_worker_count = min(
                    pool.config.max_workers + 1,
                    self.load_balancing_config.max_workers_limit
                )
                pool.config.max_workers = new_worker_count
                
                with self._lock:
                    self.distribution_stats['auto_scale_operations'] += 1
                
                self.log_info(f"📈 Scaled up {pool_name} to {new_worker_count} workers")
        
        # Scale down underloaded pools
        for pool_name, load in underloaded_pools:
            pool = self.manager.get_worker_pool(pool_name)
            if pool and pool.config.max_workers > pool.config.min_workers:
                # Decrease worker count
                new_worker_count = max(
                    pool.config.max_workers - 1,
                    pool.config.min_workers
                )
                pool.config.max_workers = new_worker_count
                
                with self._lock:
                    self.distribution_stats['auto_scale_operations'] += 1
                
                self.log_info(f"📉 Scaled down {pool_name} to {new_worker_count} workers")
    
    def get_coordination_stats(self) -> Dict[str, Any]:
        """Get coordination statistics."""
        with self._lock:
            stats = self.distribution_stats.copy()
        
        # Add current pool status
        stats['pool_status'] = {}
        for pool_name, pool in self.manager.worker_pools.items():
            pool_stats = pool.get_stats()
            queue_stats = pool.get_queue_stats()
            stats['pool_status'][pool_name] = {
                'active_tasks': pool_stats['active_tasks'],
                'queue_size': sum(queue_stats.values()) if isinstance(queue_stats, dict) else queue_stats.get('total', 0),
                'max_workers': pool.config.max_workers,
                'running': pool_stats['running']
            }
        
        return stats
    
    def health_check(self) -> Dict[str, bool]:
        """Perform health check on coordination system."""
        health = {
            'coordinator_running': self.running,
            'load_balancer_running': self._load_balancer_thread is not None and self._load_balancer_thread.is_alive()
        }
        
        # Check pool health
        for pool_name, pool in self.manager.worker_pools.items():
            pool_stats = pool.get_stats()
            health[f'pool_{pool_name}'] = pool_stats['running']
        
        return health


# Global coordinator instance
_global_coordinator: Optional[WorkerPoolCoordinator] = None


def get_worker_pool_coordinator() -> WorkerPoolCoordinator:
    """Get the global worker pool coordinator instance."""
    global _global_coordinator
    if _global_coordinator is None:
        _global_coordinator = WorkerPoolCoordinator()
    return _global_coordinator


def start_coordinator():
    """Start the global coordinator."""
    coordinator = get_worker_pool_coordinator()
    coordinator.start()
    return coordinator


def stop_coordinator():
    """Stop the global coordinator."""
    global _global_coordinator
    if _global_coordinator:
        _global_coordinator.stop()


# Convenience functions for common coordination tasks
def distribute_tensor_batch(tensor_tasks: List[Task], priority: TaskPriority = TaskPriority.NORMAL) -> List[TaskResult]:
    """Distribute a batch of tensor processing tasks."""
    coordinator = get_worker_pool_coordinator()
    
    batch_job = BatchJob(
        id=f"tensor_batch_{int(time.time() * 1000)}",
        tasks=tensor_tasks,
        priority=priority,
        target_pool="tensor_processing"
    )
    
    return coordinator.distribute_batch_job(batch_job)


def distribute_parallel_batch(tasks: List[Task], max_parallel: Optional[int] = None) -> List[TaskResult]:
    """Distribute tasks for maximum parallel processing."""
    coordinator = get_worker_pool_coordinator()
    return coordinator.distribute_parallel_tasks(tasks, max_parallel)


def submit_high_priority_task(task: Task, preferred_pool: Optional[str] = None) -> TaskResult:
    """Submit a high-priority task with optimal pool selection."""
    coordinator = get_worker_pool_coordinator()
    return coordinator.submit_priority_task(task, preferred_pool)


if __name__ == "__main__":
    # Example usage
    import time
    
    def example_task(task_id: str, duration: float = 1.0):
        """Example task function."""
        print(f"Processing task {task_id} for {duration} seconds...")
        time.sleep(duration)
        return f"Completed {task_id}"
    
    # Initialize worker system and coordinator
    from worker_system_startup import initialize_worker_system
    
    if initialize_worker_system():
        coordinator = start_coordinator()
        
        try:
            # Create example tasks
            tasks = []
            for i in range(20):
                task = Task(
                    id=f"task_{i}",
                    function=example_task,
                    args=(f"task_{i}", 0.5),
                    priority=TaskPriority.NORMAL
                )
                tasks.append(task)
            
            # Distribute tasks
            print("Distributing tasks...")
            results = distribute_parallel_batch(tasks)
            
            print(f"Completed {len(results)} tasks")
            
            # Print coordination stats
            stats = coordinator.get_coordination_stats()
            print(f"Coordination stats: {stats}")
            
        finally:
            stop_coordinator()
            from worker_system_startup import shutdown_worker_system
            shutdown_worker_system()
    else:
        print("Failed to initialize worker system")
