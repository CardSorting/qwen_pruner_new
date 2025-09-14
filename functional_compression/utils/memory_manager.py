"""
Memory Manager
==============

Memory management utilities for the compression pipeline.
"""

import gc
import psutil
import torch
from contextlib import contextmanager
from typing import Optional

from .logger import get_logger


class MemoryManager:
    """
    Manages memory usage during compression operations.
    """
    
    def __init__(self, memory_budget_gb: float = 8.0):
        self.memory_budget_gb = memory_budget_gb
        self.logger = get_logger(__name__)
        
        # Convert to bytes
        self.memory_budget_bytes = memory_budget_gb * 1024 * 1024 * 1024
        
        self.logger.info(f"Memory Manager initialized with budget: {memory_budget_gb}GB")
    
    @contextmanager
    def memory_context(self, operation_name: str):
        """
        Context manager for memory-intensive operations.
        
        Args:
            operation_name: Name of the operation for logging
        """
        initial_memory = self.get_memory_usage()
        self.logger.info(f"Starting {operation_name} - Initial memory: {initial_memory:.2f}GB")
        
        try:
            yield
        finally:
            # Force garbage collection
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            final_memory = self.get_memory_usage()
            memory_delta = final_memory - initial_memory
            self.logger.info(f"Completed {operation_name} - Final memory: {final_memory:.2f}GB (Δ: {memory_delta:+.2f}GB)")
    
    def get_memory_usage(self) -> float:
        """Get current memory usage in GB."""
        process = psutil.Process()
        memory_info = process.memory_info()
        return memory_info.rss / (1024 * 1024 * 1024)
    
    def get_available_memory(self) -> float:
        """Get available system memory in GB."""
        memory = psutil.virtual_memory()
        return memory.available / (1024 * 1024 * 1024)
    
    def is_memory_available(self, required_gb: float) -> bool:
        """Check if required memory is available."""
        available = self.get_available_memory()
        return available >= required_gb
    
    def check_memory_budget(self) -> bool:
        """Check if current usage is within budget."""
        current_usage = self.get_memory_usage()
        return current_usage <= self.memory_budget_gb
    
    def force_cleanup(self):
        """Force memory cleanup."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self.logger.info("Forced memory cleanup completed")
    
    def get_memory_stats(self) -> dict:
        """Get comprehensive memory statistics."""
        process = psutil.Process()
        memory_info = process.memory_info()
        system_memory = psutil.virtual_memory()
        
        return {
            'process_memory_gb': memory_info.rss / (1024 * 1024 * 1024),
            'process_memory_percent': process.memory_percent(),
            'system_memory_total_gb': system_memory.total / (1024 * 1024 * 1024),
            'system_memory_available_gb': system_memory.available / (1024 * 1024 * 1024),
            'system_memory_percent': system_memory.percent,
            'memory_budget_gb': self.memory_budget_gb,
            'within_budget': self.check_memory_budget()
        }
