#!/usr/bin/env python3
"""
Optimization Configuration Module
================================

Centralized configuration management for all optimization components.
"""

from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class OptimizationConfig:
    """Main configuration for ultra-optimized pruning."""
    # Memory management
    memory_budget_gb: float = 24.0
    cleanup_interval: int = 500
    adaptive_batch_size: bool = True
    memory_warning_threshold: float = 0.95
    
    # Processing optimization
    enable_parallel_processing: bool = True
    max_workers: int = 12
    chunk_size_mb: int = 1000
    
    # Tensor processing features
    enable_vectorized_operations: bool = True
    enable_tensor_compression: bool = True
    enable_adaptive_chunking: bool = True
    enable_memory_pooling: bool = True
    
    # Performance tuning
    enable_fast_math: bool = True
    enable_cuda_optimizations: bool = True
    enable_tensor_cores: bool = True
    reduce_logging_overhead: bool = True
    
    # Aggressive limits
    max_operation_time: int = 900  # 15 minutes
    enable_aggressive_optimization: bool = True


@dataclass
class TensorProcessingConfig:
    """Configuration for tensor processing optimizations."""
    enable_vectorized_operations: bool = True
    enable_tensor_compression: bool = True
    enable_adaptive_chunking: bool = True
    enable_memory_pooling: bool = True
    enable_cuda_optimizations: bool = True
    max_chunk_size: int = 2000000  # 2M parameters
    min_chunk_size: int = 100000   # 100K parameters
    memory_pool_size: int = 10     # Number of pre-allocated chunks


@dataclass
class MemoryConfig:
    """Configuration for memory management."""
    memory_budget_gb: float = 24.0
    cleanup_interval: int = 500
    adaptive_batch_size: bool = True
    memory_warning_threshold: float = 0.95
    enable_aggressive_optimization: bool = True
    reduce_logging_overhead: bool = True


@dataclass
class BatchConfig:
    """Configuration for batch scheduling."""
    enable_parallel_processing: bool = True
    max_workers: int = 12
    chunk_size_mb: int = 1000
    enable_prefetching: bool = True


def create_optimized_config() -> OptimizationConfig:
    """Create ultra-optimized configuration for maximum speed."""
    return OptimizationConfig(
        # Ultra-aggressive memory limits for maximum speed
        memory_budget_gb=24.0,  # Very high memory budget
        cleanup_interval=500,   # Very infrequent cleanup
        adaptive_batch_size=True,  # Dynamic batch sizing
        
        # Enable all intense optimizations
        enable_parallel_processing=True,
        max_workers=12,  # More workers
        chunk_size_mb=1000,  # Larger chunks
        
        # Smart processing features
        enable_vectorized_operations=True,
        enable_adaptive_chunking=True,
        enable_memory_pooling=True,
        
        # Maximum performance tuning
        enable_fast_math=True,
        enable_cuda_optimizations=True,
        enable_tensor_cores=True,
        reduce_logging_overhead=True,
        
        # Aggressive limits for maximum speed
        max_operation_time=900,  # 15 minutes
        memory_warning_threshold=0.95,  # 95%
        enable_aggressive_optimization=True
    )


def create_balanced_config() -> OptimizationConfig:
    """Create balanced configuration for reliability and performance."""
    return OptimizationConfig(
        # Balanced memory limits
        memory_budget_gb=16.0,
        cleanup_interval=200,
        adaptive_batch_size=True,
        
        # Moderate optimizations
        enable_parallel_processing=True,
        max_workers=8,
        chunk_size_mb=500,
        
        # Core features
        enable_vectorized_operations=True,
        enable_adaptive_chunking=True,
        enable_memory_pooling=False,  # Disable for stability
        
        # Standard performance tuning
        enable_fast_math=True,
        enable_cuda_optimizations=True,
        enable_tensor_cores=False,  # Disable for compatibility
        reduce_logging_overhead=True,
        
        # Conservative limits
        max_operation_time=600,  # 10 minutes
        memory_warning_threshold=0.90,  # 90%
        enable_aggressive_optimization=False
    )


def create_conservative_config() -> OptimizationConfig:
    """Create conservative configuration for maximum stability."""
    return OptimizationConfig(
        # Conservative memory limits
        memory_budget_gb=8.0,
        cleanup_interval=100,
        adaptive_batch_size=False,
        
        # Minimal optimizations
        enable_parallel_processing=False,
        max_workers=4,
        chunk_size_mb=200,
        
        # Basic features only
        enable_vectorized_operations=True,
        enable_adaptive_chunking=False,
        enable_memory_pooling=False,
        
        # Conservative performance tuning
        enable_fast_math=False,
        enable_cuda_optimizations=False,
        enable_tensor_cores=False,
        reduce_logging_overhead=False,
        
        # Very conservative limits
        max_operation_time=300,  # 5 minutes
        memory_warning_threshold=0.80,  # 80%
        enable_aggressive_optimization=False
    )


def get_config_by_name(config_name: str) -> OptimizationConfig:
    """Get configuration by name."""
    configs = {
        'optimized': create_optimized_config,
        'balanced': create_balanced_config,
        'conservative': create_conservative_config
    }
    
    if config_name not in configs:
        raise ValueError(f"Unknown config name: {config_name}. Available: {list(configs.keys())}")
    
    return configs[config_name]()


def create_component_configs(main_config: OptimizationConfig) -> Dict[str, Any]:
    """Create component-specific configurations from main config."""
    return {
        'tensor_processing': TensorProcessingConfig(
            enable_vectorized_operations=main_config.enable_vectorized_operations,
            enable_tensor_compression=main_config.enable_tensor_compression,
            enable_adaptive_chunking=main_config.enable_adaptive_chunking,
            enable_memory_pooling=main_config.enable_memory_pooling,
            enable_cuda_optimizations=main_config.enable_cuda_optimizations,
            max_chunk_size=2000000,
            min_chunk_size=100000,
            memory_pool_size=10
        ),
        'memory': MemoryConfig(
            memory_budget_gb=main_config.memory_budget_gb,
            cleanup_interval=main_config.cleanup_interval,
            adaptive_batch_size=main_config.adaptive_batch_size,
            memory_warning_threshold=main_config.memory_warning_threshold,
            enable_aggressive_optimization=main_config.enable_aggressive_optimization,
            reduce_logging_overhead=main_config.reduce_logging_overhead
        ),
        'batch': BatchConfig(
            enable_parallel_processing=main_config.enable_parallel_processing,
            max_workers=main_config.max_workers,
            chunk_size_mb=main_config.chunk_size_mb,
            enable_prefetching=True
        )
    }
