#!/usr/bin/env python3
"""
Worker System Startup Module
============================

This module provides startup and initialization functions for the queue and worker
system. It should be imported and called at the beginning of any script that needs
parallel processing capabilities.
"""

import os
import sys
import signal
import atexit
from typing import Optional, Dict, Any
from queue_worker_manager import (
    get_queue_worker_manager, 
    initialize_default_worker_pools,
    start_worker_system,
    stop_worker_system,
    TaskPriority
)
from logger import LoggerMixin


class WorkerSystemStartup(LoggerMixin):
    """Handles startup and shutdown of the worker system."""
    
    def __init__(self):
        super().__init__()
        self.manager = None
        self.initialized = False
        self._shutdown_registered = False
    
    def initialize(self, custom_configs: Optional[Dict[str, Any]] = None) -> bool:
        """Initialize the worker system with optional custom configurations."""
        try:
            self.log_info("🚀 Initializing worker system...")
            
            # Initialize default worker pools
            self.manager = initialize_default_worker_pools()
            
            # Apply custom configurations if provided
            if custom_configs:
                self._apply_custom_configs(custom_configs)
            
            # Start all worker pools
            start_worker_system()
            
            # Register shutdown handlers
            self._register_shutdown_handlers()
            
            self.initialized = True
            self.log_info("✅ Worker system initialized successfully")
            
            # Print system status
            self._print_system_status()
            
            return True
            
        except Exception as e:
            self.log_error(f"Failed to initialize worker system: {e}")
            return False
    
    def _apply_custom_configs(self, configs: Dict[str, Any]):
        """Apply custom configurations to worker pools."""
        for pool_name, config in configs.items():
            pool = self.manager.get_worker_pool(pool_name)
            if pool:
                # Update pool configuration
                if 'max_workers' in config:
                    pool.config.max_workers = config['max_workers']
                if 'batch_size' in config:
                    pool.config.batch_size = config['batch_size']
                if 'batch_timeout' in config:
                    pool.config.batch_timeout = config['batch_timeout']
                
                self.log_info(f"Applied custom config to {pool_name}: {config}")
    
    def _register_shutdown_handlers(self):
        """Register shutdown handlers for graceful cleanup."""
        if self._shutdown_registered:
            return
        
        # Register atexit handler
        atexit.register(self.shutdown)
        
        # Register signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        self._shutdown_registered = True
        self.log_info("📝 Registered shutdown handlers")
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        self.log_info(f"Received signal {signum}, shutting down worker system...")
        self.shutdown()
        sys.exit(0)
    
    def shutdown(self):
        """Shutdown the worker system gracefully."""
        if not self.initialized:
            return
        
        try:
            self.log_info("🛑 Shutting down worker system...")
            stop_worker_system()
            self.initialized = False
            self.log_info("✅ Worker system shutdown complete")
        except Exception as e:
            self.log_error(f"Error during worker system shutdown: {e}")
    
    def _print_system_status(self):
        """Print the current system status."""
        if not self.manager:
            return
        
        stats = self.manager.get_all_stats()
        health = self.manager.health_check()
        
        self.log_info("📊 Worker System Status:")
        self.log_info(f"  Total Pools: {stats['global']['total_pools']}")
        self.log_info(f"  System Running: {stats['global']['running']}")
        
        for pool_name, pool_stats in stats.items():
            if pool_name == 'global':
                continue
            
            pool_health = health.get(pool_name, False)
            status = "✅" if pool_health else "❌"
            self.log_info(f"  {status} {pool_name}: {pool_stats['pool_stats']['active_tasks']} active tasks")
    
    def get_manager(self):
        """Get the worker manager instance."""
        return self.manager
    
    def is_initialized(self) -> bool:
        """Check if the worker system is initialized."""
        return self.initialized


# Global startup instance
_startup_manager: Optional[WorkerSystemStartup] = None


def initialize_worker_system(custom_configs: Optional[Dict[str, Any]] = None) -> bool:
    """Initialize the global worker system."""
    global _startup_manager
    
    if _startup_manager is None:
        _startup_manager = WorkerSystemStartup()
    
    return _startup_manager.initialize(custom_configs)


def get_worker_manager():
    """Get the global worker manager."""
    global _startup_manager
    
    if _startup_manager is None or not _startup_manager.is_initialized():
        raise RuntimeError("Worker system not initialized. Call initialize_worker_system() first.")
    
    return _startup_manager.get_manager()


def shutdown_worker_system():
    """Shutdown the global worker system."""
    global _startup_manager
    
    if _startup_manager:
        _startup_manager.shutdown()


def is_worker_system_initialized() -> bool:
    """Check if the worker system is initialized."""
    global _startup_manager
    return _startup_manager is not None and _startup_manager.is_initialized()


# Environment-based configuration
def get_worker_config_from_env() -> Dict[str, Any]:
    """Get worker configuration from environment variables."""
    config = {}
    
    # Tensor processing config
    tensor_workers = os.getenv('TENSOR_WORKERS')
    if tensor_workers:
        config['tensor_processing'] = {'max_workers': int(tensor_workers)}
    
    # Batch processing config
    batch_workers = os.getenv('BATCH_WORKERS')
    if batch_workers:
        config['batch_processing'] = {'max_workers': int(batch_workers)}
    
    # Memory management config
    memory_workers = os.getenv('MEMORY_WORKERS')
    if memory_workers:
        config['memory_management'] = {'max_workers': int(memory_workers)}
    
    # CUDA processing config
    cuda_workers = os.getenv('CUDA_WORKERS')
    if cuda_workers:
        config['cuda_processing'] = {'max_workers': int(cuda_workers)}
    
    return config


# Auto-initialization for common use cases
def auto_initialize_worker_system() -> bool:
    """Automatically initialize the worker system with environment-based config."""
    env_config = get_worker_config_from_env()
    return initialize_worker_system(env_config)


# Context manager for worker system
class WorkerSystemContext:
    """Context manager for the worker system."""
    
    def __init__(self, custom_configs: Optional[Dict[str, Any]] = None):
        self.custom_configs = custom_configs
        self.initialized = False
    
    def __enter__(self):
        self.initialized = initialize_worker_system(self.custom_configs)
        if not self.initialized:
            raise RuntimeError("Failed to initialize worker system")
        return get_worker_manager()
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.initialized:
            shutdown_worker_system()


# Decorator for functions that need worker system
def requires_worker_system(func):
    """Decorator that ensures worker system is initialized before function execution."""
    def wrapper(*args, **kwargs):
        if not is_worker_system_initialized():
            auto_initialize_worker_system()
        return func(*args, **kwargs)
    return wrapper


if __name__ == "__main__":
    # Example usage
    import time
    
    def example_task(task_id: str, duration: float = 1.0):
        """Example task function."""
        print(f"Processing task {task_id} for {duration} seconds...")
        time.sleep(duration)
        return f"Completed {task_id}"
    
    # Initialize worker system
    if initialize_worker_system():
        print("✅ Worker system initialized")
        
        try:
            # Get manager and submit tasks
            manager = get_worker_manager()
            
            # Submit some tasks
            from queue_worker_manager import submit_tensor_task
            
            futures = []
            for i in range(5):
                future = submit_tensor_task(
                    example_task, 
                    f"task_{i}", 
                    0.5,
                    priority=TaskPriority.NORMAL
                )
                futures.append(future)
            
            # Wait for completion
            for future in futures:
                result = future.result()
                print(f"Task result: {result}")
            
            # Print final stats
            stats = manager.get_all_stats()
            print(f"\nFinal statistics: {stats}")
            
        finally:
            # Shutdown
            shutdown_worker_system()
            print("✅ Worker system shutdown complete")
    else:
        print("❌ Failed to initialize worker system")
