#!/usr/bin/env python3
"""
Worker Pool Configuration
========================

This module provides configuration management for worker pools.
It has no dependencies on other worker system modules.
"""

import os
from typing import Dict, Any, Optional
from worker_types import WorkerPoolConfig, WorkerType


class WorkerPoolConfigManager:
    """Manages worker pool configurations."""
    
    def __init__(self):
        self._configs: Dict[str, WorkerPoolConfig] = {}
        self._default_configs = self._create_default_configs()
    
    def _create_default_configs(self) -> Dict[str, WorkerPoolConfig]:
        """Create default worker pool configurations."""
        return {
            "tensor_processing": WorkerPoolConfig(
                name="tensor_processing",
                worker_type=WorkerType.THREAD,
                max_workers=4,
                enable_priority_queue=True,
                enable_batching=True,
                batch_size=10,
                batch_timeout=1.0,
                enable_monitoring=True,
                auto_scale=False,
                min_workers=1,
                max_workers_limit=16
            ),
            "batch_processing": WorkerPoolConfig(
                name="batch_processing",
                worker_type=WorkerType.THREAD,
                max_workers=8,
                enable_priority_queue=True,
                enable_batching=True,
                batch_size=20,
                batch_timeout=0.5,
                enable_monitoring=True,
                auto_scale=False,
                min_workers=1,
                max_workers_limit=24
            ),
            "memory_management": WorkerPoolConfig(
                name="memory_management",
                worker_type=WorkerType.THREAD,
                max_workers=2,
                enable_priority_queue=True,
                enable_batching=False,
                batch_size=1,
                batch_timeout=0.1,
                enable_monitoring=True,
                auto_scale=False,
                min_workers=1,
                max_workers_limit=4
            ),
            "cuda_processing": WorkerPoolConfig(
                name="cuda_processing",
                worker_type=WorkerType.CUDA,
                max_workers=2,
                enable_priority_queue=True,
                enable_batching=True,
                batch_size=5,
                batch_timeout=2.0,
                enable_monitoring=True,
                auto_scale=False,
                min_workers=1,
                max_workers_limit=8
            )
        }
    
    def get_config(self, name: str) -> Optional[WorkerPoolConfig]:
        """Get a worker pool configuration by name."""
        return self._configs.get(name) or self._default_configs.get(name)
    
    def set_config(self, config: WorkerPoolConfig):
        """Set a worker pool configuration."""
        self._configs[config.name] = config
    
    def get_all_configs(self) -> Dict[str, WorkerPoolConfig]:
        """Get all worker pool configurations."""
        all_configs = self._default_configs.copy()
        all_configs.update(self._configs)
        return all_configs
    
    def create_config_from_env(self) -> Dict[str, WorkerPoolConfig]:
        """Create configurations from environment variables."""
        configs = {}
        
        # Tensor processing config
        tensor_workers = os.getenv('TENSOR_WORKERS')
        if tensor_workers:
            config = self.get_config("tensor_processing")
            if config:
                config.max_workers = int(tensor_workers)
                configs["tensor_processing"] = config
        
        # Batch processing config
        batch_workers = os.getenv('BATCH_WORKERS')
        if batch_workers:
            config = self.get_config("batch_processing")
            if config:
                config.max_workers = int(batch_workers)
                configs["batch_processing"] = config
        
        # Memory management config
        memory_workers = os.getenv('MEMORY_WORKERS')
        if memory_workers:
            config = self.get_config("memory_management")
            if config:
                config.max_workers = int(memory_workers)
                configs["memory_management"] = config
        
        # CUDA processing config
        cuda_workers = os.getenv('CUDA_WORKERS')
        if cuda_workers:
            config = self.get_config("cuda_processing")
            if config:
                config.max_workers = int(cuda_workers)
                configs["cuda_processing"] = config
        
        return configs
    
    def create_config_from_dict(self, config_dict: Dict[str, Any]) -> Dict[str, WorkerPoolConfig]:
        """Create configurations from a dictionary."""
        configs = {}
        
        for pool_name, pool_config in config_dict.items():
            base_config = self.get_config(pool_name)
            if base_config:
                # Create a copy and update with provided values
                new_config = WorkerPoolConfig(
                    name=base_config.name,
                    worker_type=base_config.worker_type,
                    max_workers=pool_config.get('max_workers', base_config.max_workers),
                    enable_priority_queue=pool_config.get('enable_priority_queue', base_config.enable_priority_queue),
                    enable_batching=pool_config.get('enable_batching', base_config.enable_batching),
                    batch_size=pool_config.get('batch_size', base_config.batch_size),
                    batch_timeout=pool_config.get('batch_timeout', base_config.batch_timeout),
                    enable_monitoring=pool_config.get('enable_monitoring', base_config.enable_monitoring),
                    auto_scale=pool_config.get('auto_scale', base_config.auto_scale),
                    min_workers=pool_config.get('min_workers', base_config.min_workers),
                    max_workers_limit=pool_config.get('max_workers_limit', base_config.max_workers_limit)
                )
                configs[pool_name] = new_config
        
        return configs
    
    def validate_config(self, config: WorkerPoolConfig) -> bool:
        """Validate a worker pool configuration."""
        if not config.name:
            return False
        
        if config.max_workers < 1:
            return False
        
        if config.min_workers < 1:
            return False
        
        if config.min_workers > config.max_workers:
            return False
        
        if config.max_workers > config.max_workers_limit:
            return False
        
        if config.batch_size < 1:
            return False
        
        if config.batch_timeout < 0:
            return False
        
        return True
    
    def get_optimal_config(self, pool_name: str, system_resources: Optional[Dict[str, Any]] = None) -> WorkerPoolConfig:
        """Get an optimized configuration based on system resources."""
        base_config = self.get_config(pool_name)
        if not base_config:
            raise ValueError(f"Unknown pool name: {pool_name}")
        
        # Create a copy to modify
        optimal_config = WorkerPoolConfig(
            name=base_config.name,
            worker_type=base_config.worker_type,
            max_workers=base_config.max_workers,
            enable_priority_queue=base_config.enable_priority_queue,
            enable_batching=base_config.enable_batching,
            batch_size=base_config.batch_size,
            batch_timeout=base_config.batch_timeout,
            enable_monitoring=base_config.enable_monitoring,
            auto_scale=base_config.auto_scale,
            min_workers=base_config.min_workers,
            max_workers_limit=base_config.max_workers_limit
        )
        
        if system_resources:
            # Adjust based on available CPU cores
            cpu_cores = system_resources.get('cpu_cores', 4)
            if pool_name == "tensor_processing":
                optimal_config.max_workers = min(cpu_cores, optimal_config.max_workers)
            elif pool_name == "batch_processing":
                optimal_config.max_workers = min(cpu_cores * 2, optimal_config.max_workers)
            
            # Adjust based on available memory
            memory_gb = system_resources.get('memory_gb', 8)
            if memory_gb < 4:
                # Low memory system
                optimal_config.batch_size = max(1, optimal_config.batch_size // 2)
                optimal_config.max_workers = max(1, optimal_config.max_workers // 2)
            elif memory_gb > 16:
                # High memory system
                optimal_config.batch_size = min(optimal_config.batch_size * 2, 50)
                optimal_config.max_workers = min(optimal_config.max_workers * 2, optimal_config.max_workers_limit)
            
            # Adjust based on CUDA availability
            cuda_available = system_resources.get('cuda_available', False)
            if pool_name == "cuda_processing" and not cuda_available:
                optimal_config.max_workers = 0  # Disable CUDA pool if not available
        
        return optimal_config
    
    def reset_to_defaults(self):
        """Reset all configurations to defaults."""
        self._configs.clear()
    
    def export_configs(self) -> Dict[str, Dict[str, Any]]:
        """Export configurations as dictionaries."""
        configs = {}
        for name, config in self.get_all_configs().items():
            configs[name] = {
                'name': config.name,
                'worker_type': config.worker_type.value,
                'max_workers': config.max_workers,
                'enable_priority_queue': config.enable_priority_queue,
                'enable_batching': config.enable_batching,
                'batch_size': config.batch_size,
                'batch_timeout': config.batch_timeout,
                'enable_monitoring': config.enable_monitoring,
                'auto_scale': config.auto_scale,
                'min_workers': config.min_workers,
                'max_workers_limit': config.max_workers_limit
            }
        return configs


# Global configuration manager instance
_config_manager: Optional[WorkerPoolConfigManager] = None


def get_config_manager() -> WorkerPoolConfigManager:
    """Get the global configuration manager instance."""
    global _config_manager
    if _config_manager is None:
        _config_manager = WorkerPoolConfigManager()
    return _config_manager


def get_default_configs() -> Dict[str, WorkerPoolConfig]:
    """Get default worker pool configurations."""
    return get_config_manager().get_all_configs()


def create_configs_from_env() -> Dict[str, WorkerPoolConfig]:
    """Create configurations from environment variables."""
    return get_config_manager().create_config_from_env()


def create_configs_from_dict(config_dict: Dict[str, Any]) -> Dict[str, WorkerPoolConfig]:
    """Create configurations from a dictionary."""
    return get_config_manager().create_config_from_dict(config_dict)
