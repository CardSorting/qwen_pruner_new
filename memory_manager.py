#!/usr/bin/env python3
"""
Smart Memory Management Module
=============================

Intelligent memory management with adaptive cleanup, batch sizing,
and memory pressure monitoring for optimal performance.
"""

import torch
import gc
import time
from typing import Dict, List, Optional
from dataclasses import dataclass
from contextlib import contextmanager
from logger import LoggerMixin


@dataclass
class MemoryConfig:
    """Configuration for memory management."""
    memory_budget_gb: float = 24.0
    cleanup_interval: int = 500
    adaptive_batch_size: bool = True
    memory_warning_threshold: float = 0.95
    enable_aggressive_optimization: bool = True
    reduce_logging_overhead: bool = True


class SmartMemoryManager(LoggerMixin):
    """Smart memory manager with adaptive strategies."""
    
    def __init__(self, config: MemoryConfig):
        super().__init__()
        self.config = config
        self.operation_count = 0
        self.last_cleanup = time.time()
        self.memory_history = []
        self.cleanup_stats = {
            'total_cleanups': 0,
            'forced_cleanups': 0,
            'avg_cleanup_time': 0.0,
            'memory_freed_gb': 0.0
        }
    
    def adaptive_batch_size(self, available_memory_gb: float) -> int:
        """Dynamically adjust batch size based on available memory and processing history."""
        if not self.config.adaptive_batch_size:
            return 100  # Default batch size
        
        # Base scaling from available memory
        base_batch_size = 100
        memory_factor = min(available_memory_gb / 8.0, 3.0)  # Cap at 3x
        
        # Adjust based on processing history
        if len(self.memory_history) > 5:
            # Analyze memory usage patterns
            recent_memory = self.memory_history[-5:]
            avg_memory = sum(recent_memory) / len(recent_memory)
            # Avoid division by zero
            if avg_memory > 0:
                memory_stability = 1.0 - (max(recent_memory) - min(recent_memory)) / avg_memory
            else:
                memory_stability = 0.5  # Default stability when avg_memory is 0
            
            # Increase batch size if memory usage is stable
            stability_factor = 0.5 + (memory_stability * 0.5)  # 0.5 to 1.0
            memory_factor *= stability_factor
        
        # Adjust based on current memory pressure
        if self.check_memory_pressure():
            memory_factor *= 0.7  # Reduce batch size under pressure
        
        adaptive_size = int(base_batch_size * memory_factor)
        
        # Ensure reasonable bounds
        return max(10, min(adaptive_size, 300))  # Between 10 and 300
    
    def smart_cleanup(self, force: bool = False):
        """Smart cleanup with intelligent scheduling."""
        current_time = time.time()
        
        # Intelligent cleanup decision based on multiple factors
        memory_pressure = self.check_memory_pressure()
        time_since_cleanup = current_time - self.last_cleanup
        operation_threshold = self.config.cleanup_interval
        
        # Adaptive cleanup interval based on memory usage patterns
        if self.config.enable_aggressive_optimization:
            # More aggressive cleanup in high-performance mode
            if memory_pressure:
                operation_threshold = max(10, self.config.cleanup_interval // 2)
            elif time_since_cleanup > 60:  # 1 minute
                operation_threshold = self.config.cleanup_interval * 2
        
        should_cleanup = (
            force or
            self.operation_count % operation_threshold == 0 or
            time_since_cleanup > 45 or  # 45 seconds
            memory_pressure
        )
        
        if should_cleanup:
            cleanup_start = time.time()
            self._perform_smart_cleanup(force)
            cleanup_time = time.time() - cleanup_start
            
            # Update cleanup statistics
            self._update_cleanup_stats(cleanup_time, force)
            self.last_cleanup = current_time
    
    def _perform_smart_cleanup(self, force: bool = False):
        """Perform smart cleanup with adaptive strategies."""
        # Record memory before cleanup
        memory_before = self._get_memory_usage()
        
        # Smart garbage collection based on memory pressure
        if self.check_memory_pressure() or force:
            # Aggressive cleanup under pressure
            for _ in range(3):
                gc.collect()
        else:
            # Light cleanup otherwise
            gc.collect()
        
        # Smart CUDA cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
            # Only synchronize if high memory pressure
            if self.check_memory_pressure():
                torch.cuda.synchronize()
        
        # Record memory after cleanup
        memory_after = self._get_memory_usage()
        memory_freed = memory_before - memory_after
        
        # Update memory history
        self.memory_history.append(memory_after)
        if len(self.memory_history) > 20:  # Keep last 20 measurements
            self.memory_history.pop(0)
        
        # Log cleanup results if not reducing overhead
        if not self.config.reduce_logging_overhead and memory_freed > 0.1:
            self.log_debug(f"Memory cleanup: {memory_freed:.2f}GB freed")
    
    def _update_cleanup_stats(self, cleanup_time: float, forced: bool):
        """Update cleanup statistics."""
        self.cleanup_stats['total_cleanups'] += 1
        if forced:
            self.cleanup_stats['forced_cleanups'] += 1
        
        # Update average cleanup time
        current_avg = self.cleanup_stats['avg_cleanup_time']
        total_cleanups = self.cleanup_stats['total_cleanups']
        new_avg = (current_avg * (total_cleanups - 1) + cleanup_time) / total_cleanups
        self.cleanup_stats['avg_cleanup_time'] = new_avg
    
    def check_memory_pressure(self) -> bool:
        """Check if memory pressure requires cleanup."""
        if not torch.cuda.is_available():
            return False
        
        try:
            allocated_gb = torch.cuda.memory_allocated(0) / (1024**3)
            return allocated_gb > self.config.memory_budget_gb * self.config.memory_warning_threshold
        except Exception:
            return False
    
    def _get_memory_usage(self) -> float:
        """Get current GPU memory usage."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated(0) / (1024**3)
        return 0.0
    
    @contextmanager
    def memory_context(self, operation_name: str):
        """Lightweight memory context for operations."""
        start_memory = self._get_memory_usage()
        
        try:
            yield
        finally:
            self.operation_count += 1
            # Smart cleanup only when needed
            self.smart_cleanup()
            
            if self.config.reduce_logging_overhead:
                # Only log every 100 operations to reduce overhead
                if self.operation_count % 100 == 0:
                    end_memory = self._get_memory_usage()
                    self.log_debug(f"Memory: {start_memory:.2f}GB -> {end_memory:.2f}GB")
    
    def get_memory_stats(self) -> Dict:
        """Get current memory statistics."""
        return {
            'current_usage_gb': self._get_memory_usage(),
            'memory_budget_gb': self.config.memory_budget_gb,
            'memory_pressure': self.check_memory_pressure(),
            'operation_count': self.operation_count,
            'cleanup_stats': self.cleanup_stats.copy(),
            'memory_history': self.memory_history.copy()
        }
    
    def reset_stats(self):
        """Reset memory management statistics."""
        self.operation_count = 0
        self.memory_history = []
        self.cleanup_stats = {
            'total_cleanups': 0,
            'forced_cleanups': 0,
            'avg_cleanup_time': 0.0,
            'memory_freed_gb': 0.0
        }
