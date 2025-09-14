#!/usr/bin/env python3
"""
Queue Worker Manager Core
========================

This module provides the core functionality for managing multiple worker pools.
It depends on worker_types, priority_queue, worker_pool_config, and worker_pool modules.
"""

import atexit
import threading
import time
from typing import Dict, List, Optional, Any
from concurrent.futures import Future

from worker_types import Task, TaskResult, WorkerPoolConfig, SystemHealth
from priority_queue import PriorityQueue
from worker_pool_config import get_config_manager, get_default_configs
from worker_pool import WorkerPool
from logger import LoggerMixin


class QueueWorkerManager(LoggerMixin):
    """Centralized manager for all queues and worker pools."""
    
    def __init__(self):
        super().__init__()
        self.worker_pools: Dict[str, WorkerPool] = {}
        self.global_task_queue = PriorityQueue()
        self.running = False
        self._lock = threading.Lock()
        self._shutdown_event = threading.Event()
        self._start_time = time.time()
        
        # Register cleanup on exit
        atexit.register(self.cleanup)
    
    def create_worker_pool(self, config: WorkerPoolConfig) -> WorkerPool:
        """Create a new worker pool."""
        if config.name in self.worker_pools:
            raise ValueError(f"Worker pool '{config.name}' already exists")
        
        worker_pool = WorkerPool(config)
        self.worker_pools[config.name] = worker_pool
        
        self.log_info(f"📦 Created worker pool: {config.name} ({config.worker_type.value}, {config.max_workers} workers)")
        return worker_pool
    
    def create_worker_pools_from_configs(self, configs: Dict[str, WorkerPoolConfig]):
        """Create multiple worker pools from configurations."""
        for name, config in configs.items():
            self.create_worker_pool(config)
    
    def start_all_worker_pools(self):
        """Start all worker pools."""
        self.log_info("🚀 Starting all worker pools...")
        
        for name, pool in self.worker_pools.items():
            pool.start()
        
        self.running = True
        self._start_time = time.time()
        self.log_info(f"✅ Started {len(self.worker_pools)} worker pools")
    
    def stop_all_worker_pools(self, timeout: float = 30.0):
        """Stop all worker pools."""
        self.log_info("🛑 Stopping all worker pools...")
        
        self.running = False
        self._shutdown_event.set()
        
        for name, pool in self.worker_pools.items():
            try:
                pool.stop(timeout)
            except Exception as e:
                self.log_error(f"Error stopping worker pool {name}: {e}")
        
        self.log_info("✅ All worker pools stopped")
    
    def get_worker_pool(self, name: str) -> Optional[WorkerPool]:
        """Get a worker pool by name."""
        return self.worker_pools.get(name)
    
    def submit_task(self, task: Task, pool_name: Optional[str] = None) -> Future:
        """Submit a task to a specific worker pool or the global queue."""
        if pool_name:
            pool = self.get_worker_pool(pool_name)
            if not pool:
                raise ValueError(f"Worker pool '{pool_name}' not found")
            return pool.submit_task(task)
        else:
            # Add to global queue for distribution
            self.global_task_queue.put(task)
            # For now, return a dummy future - in a full implementation,
            # this would be handled by a global task distributor
            return Future()
    
    def submit_batch(self, tasks: List[Task], pool_name: Optional[str] = None) -> List[Future]:
        """Submit a batch of tasks."""
        if pool_name:
            pool = self.get_worker_pool(pool_name)
            if not pool:
                raise ValueError(f"Worker pool '{pool_name}' not found")
            return pool.submit_batch(tasks)
        else:
            futures = []
            for task in tasks:
                future = self.submit_task(task)
                futures.append(future)
            return futures
    
    def get_all_stats(self) -> Dict[str, Dict]:
        """Get statistics from all worker pools."""
        stats = {}
        for name, pool in self.worker_pools.items():
            pool_stats = pool.get_stats()
            queue_stats = pool.get_queue_stats()
            
            stats[name] = {
                'pool_stats': {
                    'tasks_processed': pool_stats.tasks_processed,
                    'tasks_failed': pool_stats.tasks_failed,
                    'total_processing_time': pool_stats.total_processing_time,
                    'avg_processing_time': pool_stats.avg_processing_time,
                    'worker_utilization': pool_stats.worker_utilization,
                    'active_tasks': pool_stats.active_tasks,
                    'completed_tasks': pool_stats.completed_tasks,
                    'queue_size': pool_stats.queue_size,
                    'running': pool_stats.running
                },
                'queue_stats': queue_stats
            }
        
        stats['global'] = {
            'queue_stats': self.global_task_queue.get_stats(),
            'total_pools': len(self.worker_pools),
            'running': self.running,
            'uptime_seconds': time.time() - self._start_time
        }
        
        return stats
    
    def health_check(self) -> SystemHealth:
        """Perform health check on all worker pools."""
        healthy_pools = 0
        total_active_tasks = 0
        total_queue_size = 0
        pool_health = {}
        
        for name, pool in self.worker_pools.items():
            try:
                is_healthy = pool.is_healthy()
                pool_health[name] = is_healthy
                if is_healthy:
                    healthy_pools += 1
                
                stats = pool.get_stats()
                total_active_tasks += stats.active_tasks
                total_queue_size += stats.queue_size
                
            except Exception:
                pool_health[name] = False
        
        return SystemHealth(
            timestamp=time.time(),
            total_pools=len(self.worker_pools),
            healthy_pools=healthy_pools,
            total_active_tasks=total_active_tasks,
            total_queue_size=total_queue_size,
            system_running=self.running,
            pool_health=pool_health
        )
    
    def get_system_health(self) -> Dict[str, bool]:
        """Get system health as a simple dictionary."""
        health = self.health_check()
        result = {'global': health.system_running}
        result.update(health.pool_health)
        return result
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get a summary of system performance."""
        stats = self.get_all_stats()
        health = self.health_check()
        
        total_tasks_processed = 0
        total_tasks_failed = 0
        total_processing_time = 0.0
        total_active_tasks = 0
        total_queue_size = 0
        
        for pool_name, pool_stats in stats.items():
            if pool_name == 'global':
                continue
            
            pool_info = pool_stats['pool_stats']
            total_tasks_processed += pool_info['tasks_processed']
            total_tasks_failed += pool_info['tasks_failed']
            total_processing_time += pool_info['total_processing_time']
            total_active_tasks += pool_info['active_tasks']
            total_queue_size += pool_info['queue_size']
        
        uptime = time.time() - self._start_time
        
        return {
            'system_running': self.running,
            'uptime_seconds': uptime,
            'total_pools': len(self.worker_pools),
            'healthy_pools': health.healthy_pools,
            'total_tasks_processed': total_tasks_processed,
            'total_tasks_failed': total_tasks_failed,
            'total_processing_time': total_processing_time,
            'avg_processing_time': total_processing_time / (total_tasks_processed + total_tasks_failed) if (total_tasks_processed + total_tasks_failed) > 0 else 0.0,
            'tasks_per_second': total_tasks_processed / uptime if uptime > 0 else 0,
            'total_active_tasks': total_active_tasks,
            'total_queue_size': total_queue_size,
            'success_rate': total_tasks_processed / (total_tasks_processed + total_tasks_failed) if (total_tasks_processed + total_tasks_failed) > 0 else 1.0
        }
    
    def clear_all_queues(self):
        """Clear all task queues."""
        for pool in self.worker_pools.values():
            pool.clear_queue()
        self.global_task_queue.clear()
        self.log_info("🧹 Cleared all task queues")
    
    def reset_all_stats(self):
        """Reset statistics for all worker pools."""
        for pool in self.worker_pools.values():
            pool.reset_stats()
        self._start_time = time.time()
        self.log_info("📊 Reset all statistics")
    
    def scale_pool(self, pool_name: str, new_worker_count: int):
        """Scale a specific worker pool."""
        pool = self.get_worker_pool(pool_name)
        if not pool:
            raise ValueError(f"Worker pool '{pool_name}' not found")
        
        pool.scale_workers(new_worker_count)
        self.log_info(f"📈 Scaled {pool_name} to {new_worker_count} workers")
    
    def get_pool_performance_metrics(self, pool_name: str) -> Optional[Dict]:
        """Get detailed performance metrics for a specific pool."""
        pool = self.get_worker_pool(pool_name)
        if not pool:
            return None
        
        return pool.get_performance_metrics()
    
    def wait_for_completion(self, timeout: Optional[float] = None) -> bool:
        """Wait for all active tasks to complete."""
        start_time = time.time()
        
        while True:
            # Check timeout
            if timeout and (time.time() - start_time) > timeout:
                self.log_warning(f"Timeout reached ({timeout}s) while waiting for completion")
                return False
            
            # Check if all tasks are complete
            stats = self.get_all_stats()
            total_active = 0
            total_queue = 0
            
            for pool_name, pool_stats in stats.items():
                if pool_name == 'global':
                    continue
                
                total_active += pool_stats['pool_stats']['active_tasks']
                total_queue += pool_stats['pool_stats']['queue_size']
            
            if total_active == 0 and total_queue == 0:
                self.log_info("✅ All tasks completed")
                return True
            
            time.sleep(0.1)  # Brief pause before checking again
    
    def cleanup(self):
        """Cleanup all resources."""
        if self.running:
            self.stop_all_worker_pools()
    
    def get_uptime(self) -> float:
        """Get system uptime in seconds."""
        if self.running:
            return time.time() - self._start_time
        return 0.0
    
    def is_running(self) -> bool:
        """Check if the system is running."""
        return self.running
    
    def get_pool_names(self) -> List[str]:
        """Get list of all pool names."""
        return list(self.worker_pools.keys())
    
    def get_pool_count(self) -> int:
        """Get the number of worker pools."""
        return len(self.worker_pools)
    
    def remove_worker_pool(self, name: str):
        """Remove a worker pool."""
        if name not in self.worker_pools:
            raise ValueError(f"Worker pool '{name}' not found")
        
        pool = self.worker_pools[name]
        if pool.running:
            pool.stop()
        
        del self.worker_pools[name]
        self.log_info(f"🗑️ Removed worker pool: {name}")


# Global instance
_global_manager: Optional[QueueWorkerManager] = None


def get_queue_worker_manager() -> QueueWorkerManager:
    """Get the global queue worker manager instance."""
    global _global_manager
    if _global_manager is None:
        _global_manager = QueueWorkerManager()
    return _global_manager


def initialize_default_worker_pools() -> QueueWorkerManager:
    """Initialize default worker pools for the pruning system."""
    manager = get_queue_worker_manager()
    
    # Get default configurations
    configs = get_default_configs()
    
    # Create worker pools
    manager.create_worker_pools_from_configs(configs)
    
    return manager


def start_worker_system():
    """Start the entire worker system."""
    manager = get_queue_worker_manager()
    if not manager.running:
        manager.start_all_worker_pools()
    return manager


def stop_worker_system():
    """Stop the entire worker system."""
    manager = get_queue_worker_manager()
    if manager.running:
        manager.stop_all_worker_pools()


def cleanup_worker_system():
    """Cleanup the worker system."""
    global _global_manager
    if _global_manager:
        _global_manager.cleanup()
        _global_manager = None
