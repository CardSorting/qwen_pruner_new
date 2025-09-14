#!/usr/bin/env python3
"""
Memory Safety System
====================

Ultra-aggressive memory safety system for high-spec systems that still fail.
Provides comprehensive memory monitoring, cleanup, and leak prevention.

Usage:
    from memory_safety import UltraAggressiveMemorySafety
    
    memory_safety = UltraAggressiveMemorySafety(logger)
    
    with memory_safety.memory_context("operation_name"):
        # Perform memory-intensive operations
        pass
"""

import gc
import torch
import weakref
import sys
from contextlib import contextmanager
from typing import Optional, Callable, List


class UltraAggressiveMemorySafety:
    """Ultra-aggressive memory safety system for high-spec systems that still fail."""
    
    def __init__(self, logger):
        self.logger = logger
        self.tensor_registry = weakref.WeakSet()
        self.operation_contexts = []
        self.memory_threshold_gb = 2.0  # Ultra-conservative threshold
        self.cleanup_callbacks = []
        self.memory_budget_gb = 1.5  # Strict memory budget
        self.emergency_mode = False
        self.cleanup_interval = 10  # Cleanup every 10 operations
        self.max_tensor_size_mb = 100  # Maximum tensor size in MB
        self.streaming_mode = True  # Enable streaming by default
        
    def register_tensor(self, tensor: torch.Tensor, name: str = "") -> bool:
        """Register a tensor for automatic cleanup tracking with size limits."""
        if isinstance(tensor, torch.Tensor):
            # Check tensor size and reject if too large
            tensor_size_mb = tensor.numel() * tensor.element_size() / (1024 * 1024)
            if tensor_size_mb > self.max_tensor_size_mb:
                self.logger.log_warning(f"Tensor {name} too large ({tensor_size_mb:.1f}MB), forcing cleanup")
                self.emergency_cleanup()
                return False
            
            self.tensor_registry.add(tensor)
            if name:
                self.logger.log_debug(f"Registered tensor: {name} (shape: {tensor.shape}, {tensor_size_mb:.1f}MB)")
            return True
        return False
    
    def check_memory_pressure(self) -> bool:
        """Ultra-aggressive memory pressure checking."""
        if not torch.cuda.is_available():
            return False
            
        try:
            allocated_gb = torch.cuda.memory_allocated(0) / (1024**3)
            cached_gb = torch.cuda.memory_reserved(0) / (1024**3)
            total_gb = allocated_gb + cached_gb
            
            # Multiple pressure thresholds
            if total_gb > self.memory_budget_gb:
                self.emergency_mode = True
                self.logger.log_warning(f"EMERGENCY MODE: {total_gb:.2f}GB > {self.memory_budget_gb}GB budget")
                return True
            elif total_gb > self.memory_threshold_gb:
                self.logger.log_warning(f"High memory pressure: {total_gb:.2f}GB")
                return True
            return False
        except Exception:
            return True  # Assume pressure if we can't check
    
    def emergency_cleanup(self):
        """Ultra-aggressive emergency memory cleanup."""
        self.logger.log_warning("🚨 ULTRA-AGGRESSIVE EMERGENCY CLEANUP 🚨")
        
        # Clear tensor registry immediately
        self.tensor_registry.clear()
        
        # Multiple aggressive garbage collection passes
        for i in range(10):  # More aggressive than before
            collected = gc.collect()
            if collected == 0 and i > 3:
                break
        
        # Ultra-aggressive CUDA cleanup
        if torch.cuda.is_available():
            # Clear all caches
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
            # Force IPC collection
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
            
            # Reset peak memory stats
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
            
            # Force memory defragmentation
            try:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:
                pass
        
        # Clear Python caches
        try:
            # Clear only torch-related modules to avoid breaking the system
            modules_to_clear = [name for name in list(sys.modules.keys()) 
                              if 'torch' in name or 'cuda' in name]
            for module_name in modules_to_clear:
                try:
                    del sys.modules[module_name]
                except Exception:
                    pass
        except Exception:
            pass
        
        # Run cleanup callbacks
        for callback in self.cleanup_callbacks:
            try:
                callback()
            except Exception as e:
                self.logger.log_debug(f"Cleanup callback error: {e}")
        
        # Force final cleanup
        self._nuclear_cleanup()
    
    def _nuclear_cleanup(self):
        """Nuclear-level cleanup for extreme memory pressure."""
        self.logger.log_warning("☢️ NUCLEAR CLEANUP INITIATED ☢️")
        
        # Clear everything
        self.tensor_registry.clear()
        
        # Force all garbage collection
        for _ in range(20):
            gc.collect()
        
        # Nuclear CUDA cleanup
        if torch.cuda.is_available():
            for _ in range(5):
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        
        # Clear all Python caches
        try:
            for module_name in list(sys.modules.keys()):
                if 'torch' in module_name or 'cuda' in module_name:
                    try:
                        del sys.modules[module_name]
                    except Exception:
                        pass
        except Exception:
            pass
    
    @contextmanager
    def memory_context(self, operation_name: str):
        """Ultra-aggressive context manager for memory-safe operations."""
        start_memory = self._get_memory_usage()
        self.logger.log_debug(f"🔒 Starting {operation_name} - Memory: {start_memory:.2f}GB")
        
        # Pre-emptive cleanup
        if start_memory > self.memory_threshold_gb:
            self.emergency_cleanup()
        
        try:
            yield self
        finally:
            # Always cleanup after operation
            self._cleanup_operation_context()
            end_memory = self._get_memory_usage()
            self.logger.log_debug(f"🔓 Completed {operation_name} - Memory: {start_memory:.2f}GB -> {end_memory:.2f}GB")
            
            # Post-operation cleanup if memory increased
            if end_memory > start_memory + 0.5:  # If memory increased by >500MB
                self.logger.log_warning(f"Memory increased during {operation_name}, forcing cleanup")
                self.emergency_cleanup()
    
    def _get_memory_usage(self) -> float:
        """Get current GPU memory usage in GB."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated(0) / (1024**3)
        return 0.0
    
    def _cleanup_operation_context(self):
        """Ultra-aggressive cleanup after an operation completes."""
        # Clear any temporary tensors
        self.tensor_registry.clear()
        
        # Aggressive cleanup
        for _ in range(3):
            gc.collect()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # Check if we need emergency cleanup
        if self.check_memory_pressure():
            self.emergency_cleanup()
    
    def add_cleanup_callback(self, callback: Callable):
        """Add a callback function to be called during emergency cleanup."""
        self.cleanup_callbacks.append(callback)
    
    def remove_cleanup_callback(self, callback: Callable):
        """Remove a cleanup callback."""
        if callback in self.cleanup_callbacks:
            self.cleanup_callbacks.remove(callback)
    
    def set_memory_budget(self, budget_gb: float):
        """Set the memory budget for emergency cleanup triggers."""
        self.memory_budget_gb = budget_gb
        self.logger.log_info(f"Memory budget set to {budget_gb:.2f}GB")
    
    def set_memory_threshold(self, threshold_gb: float):
        """Set the memory threshold for pre-emptive cleanup."""
        self.memory_threshold_gb = threshold_gb
        self.logger.log_info(f"Memory threshold set to {threshold_gb:.2f}GB")
    
    def get_memory_stats(self) -> dict:
        """Get current memory statistics."""
        stats = {
            'memory_usage_gb': self._get_memory_usage(),
            'memory_budget_gb': self.memory_budget_gb,
            'memory_threshold_gb': self.memory_threshold_gb,
            'emergency_mode': self.emergency_mode,
            'registered_tensors': len(self.tensor_registry)
        }
        
        if torch.cuda.is_available():
            stats.update({
                'allocated_gb': torch.cuda.memory_allocated(0) / (1024**3),
                'cached_gb': torch.cuda.memory_reserved(0) / (1024**3),
                'max_allocated_gb': torch.cuda.max_memory_allocated(0) / (1024**3)
            })
        
        return stats
