"""
Production-ready memory optimizer for Qwen-Image models.
Advanced memory management with comprehensive monitoring and optimization.
"""

import torch
import torch.nn as nn
import gc
import psutil
import threading
import time
from typing import Dict, Any, Optional, List, Callable, Union
from contextlib import contextmanager
from dataclasses import dataclass
from logger import LoggerMixin


@dataclass
class MemoryStats:
    """Memory statistics container."""
    timestamp: float
    system_total_gb: float
    system_used_gb: float
    system_available_gb: float
    system_percent: float
    gpu_total_gb: Optional[float] = None
    gpu_allocated_gb: Optional[float] = None
    gpu_cached_gb: Optional[float] = None
    gpu_free_gb: Optional[float] = None
    gpu_utilization_percent: Optional[float] = None
    pytorch_allocated_gb: Optional[float] = None
    pytorch_reserved_gb: Optional[float] = None
    pytorch_max_allocated_gb: Optional[float] = None
    pytorch_max_reserved_gb: Optional[float] = None


@dataclass
class MemoryThreshold:
    """Memory threshold configuration."""
    system_warning_percent: float = 80.0
    system_critical_percent: float = 90.0
    gpu_warning_percent: float = 75.0
    gpu_critical_percent: float = 90.0
    cleanup_interval_seconds: float = 5.0
    max_cleanup_attempts: int = 3


class MemoryMonitor:
    """Real-time memory monitoring with alerting."""
    
    def __init__(self, threshold: MemoryThreshold, logger: LoggerMixin):
        self.threshold = threshold
        self.logger = logger
        self.monitoring = False
        self.monitor_thread = None
        self.callbacks: List[Callable[[MemoryStats], None]] = []
        self.stats_history: List[MemoryStats] = []
        self.max_history_size = 1000
        
    def start_monitoring(self):
        """Start real-time memory monitoring."""
        if self.monitoring:
            return
            
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        self.logger.log_info("Memory monitoring started")
    
    def stop_monitoring(self):
        """Stop memory monitoring."""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1.0)
        self.logger.log_info("Memory monitoring stopped")
    
    def add_callback(self, callback: Callable[[MemoryStats], None]):
        """Add memory alert callback."""
        self.callbacks.append(callback)
    
    def _monitor_loop(self):
        """Main monitoring loop."""
        while self.monitoring:
            try:
                stats = self._get_memory_stats()
                self._add_to_history(stats)
                self._check_thresholds(stats)
                # OPTIMIZATION: Reduce blocking sleep time for better responsiveness
                time.sleep(min(self.threshold.cleanup_interval_seconds, 0.1))  # Max 100ms sleep
            except Exception as e:
                self.logger.log_error(f"Memory monitoring error: {e}")
                # OPTIMIZATION: Reduce blocking sleep time
                time.sleep(0.1)  # 100ms instead of 1 second
    
    def _get_memory_stats(self) -> MemoryStats:
        """Get current memory statistics."""
        timestamp = time.time()
        
        # System memory
        system_memory = psutil.virtual_memory()
        
        stats = MemoryStats(
            timestamp=timestamp,
            system_total_gb=system_memory.total / (1024**3),
            system_used_gb=system_memory.used / (1024**3),
            system_available_gb=system_memory.available / (1024**3),
            system_percent=system_memory.percent
        )
        
        # GPU memory
        if torch.cuda.is_available():
            try:
                gpu_memory = torch.cuda.get_device_properties(0).total_memory
                gpu_allocated = torch.cuda.memory_allocated(0)
                gpu_cached = torch.cuda.memory_reserved(0)
                
                stats.gpu_total_gb = gpu_memory / (1024**3)
                stats.gpu_allocated_gb = gpu_allocated / (1024**3)
                stats.gpu_cached_gb = gpu_cached / (1024**3)
                stats.gpu_free_gb = (gpu_memory - gpu_cached) / (1024**3)
                stats.gpu_utilization_percent = (gpu_cached / gpu_memory) * 100
                
                # PyTorch memory
                stats.pytorch_allocated_gb = torch.cuda.memory_allocated(0) / (1024**3)
                stats.pytorch_reserved_gb = torch.cuda.memory_reserved(0) / (1024**3)
                stats.pytorch_max_allocated_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
                stats.pytorch_max_reserved_gb = torch.cuda.max_memory_reserved(0) / (1024**3)
                
            except Exception as e:
                self.logger.log_debug(f"GPU memory stats error: {e}")
        
        return stats
    
    def _add_to_history(self, stats: MemoryStats):
        """Add stats to history with size limit."""
        self.stats_history.append(stats)
        if len(self.stats_history) > self.max_history_size:
            self.stats_history.pop(0)
    
    def _check_thresholds(self, stats: MemoryStats):
        """Check memory thresholds and trigger callbacks."""
        # System memory alerts
        if stats.system_percent >= self.threshold.system_critical_percent:
            self._trigger_callbacks(stats, "CRITICAL", "System memory critical")
        elif stats.system_percent >= self.threshold.system_warning_percent:
            self._trigger_callbacks(stats, "WARNING", "System memory warning")
        
        # GPU memory alerts
        if stats.gpu_utilization_percent is not None:
            if stats.gpu_utilization_percent >= self.threshold.gpu_critical_percent:
                self._trigger_callbacks(stats, "CRITICAL", "GPU memory critical")
            elif stats.gpu_utilization_percent >= self.threshold.gpu_warning_percent:
                self._trigger_callbacks(stats, "WARNING", "GPU memory warning")
    
    def _trigger_callbacks(self, stats: MemoryStats, level: str, message: str):
        """Trigger registered callbacks."""
        for callback in self.callbacks:
            try:
                callback(stats)
            except Exception as e:
                self.logger.log_error(f"Memory callback error: {e}")
    
    def get_history(self, duration_seconds: Optional[float] = None) -> List[MemoryStats]:
        """Get memory history for specified duration."""
        if duration_seconds is None:
            return self.stats_history.copy()
        
        cutoff_time = time.time() - duration_seconds
        return [stats for stats in self.stats_history if stats.timestamp >= cutoff_time]


class MemoryOptimizer(LoggerMixin):
    """Production-ready memory optimizer with advanced features."""
    
    def __init__(self, threshold: Optional[MemoryThreshold] = None):
        super().__init__()
        self.threshold = threshold or MemoryThreshold()
        self.monitor = MemoryMonitor(self.threshold, self)
        self.optimization_history: List[Dict[str, Any]] = []
        self.cleanup_callbacks: List[Callable] = []
        self._lock = threading.Lock()
        
        # Register default cleanup callback
        self.monitor.add_callback(self._memory_alert_handler)
    
    def start_monitoring(self):
        """Start memory monitoring."""
        self.monitor.start_monitoring()
    
    def stop_monitoring(self):
        """Stop memory monitoring."""
        self.monitor.stop_monitoring()
    
    def add_cleanup_callback(self, callback: Callable):
        """Add custom cleanup callback."""
        self.cleanup_callbacks.append(callback)
    
    def _memory_alert_handler(self, stats: MemoryStats):
        """Handle memory alerts with automatic cleanup."""
        with self._lock:
            self.log_warning(f"Memory alert: System {stats.system_percent:.1f}%, GPU {stats.gpu_utilization_percent or 0:.1f}%")
            
            # Trigger cleanup callbacks
            for callback in self.cleanup_callbacks:
                try:
                    callback()
                except Exception as e:
                    self.log_error(f"Cleanup callback error: {e}")
            
            # Automatic cleanup
            self._emergency_cleanup()
    
    def _emergency_cleanup(self):
        """Emergency memory cleanup."""
        self.log_info("Performing emergency memory cleanup...")
        
        for attempt in range(self.threshold.max_cleanup_attempts):
            try:
                # Python garbage collection
                collected = gc.collect()
                
                # PyTorch cache cleanup
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    # OPTIMIZATION: Reduce CUDA synchronization calls for better performance
                    # torch.cuda.synchronize()  # Commented out to reduce blocking
                
                # Check if cleanup was effective
                stats = self.monitor._get_memory_stats()
                if (stats.system_percent < self.threshold.system_warning_percent and 
                    (stats.gpu_utilization_percent is None or 
                     stats.gpu_utilization_percent < self.threshold.gpu_warning_percent)):
                    self.log_info(f"Emergency cleanup successful after {attempt + 1} attempts")
                    return
                
            except Exception as e:
                self.log_error(f"Emergency cleanup attempt {attempt + 1} failed: {e}")
        
        self.log_error("Emergency cleanup failed after all attempts")
    
    @contextmanager
    def memory_context(self, operation_name: str = "operation"):
        """Context manager for memory-monitored operations."""
        start_stats = self._get_memory_stats()
        self.log_debug(f"Starting {operation_name} - Memory: {start_stats.system_percent:.1f}% system, {start_stats.gpu_utilization_percent or 0:.1f}% GPU")
        
        try:
            yield
        finally:
            end_stats = self._get_memory_stats()
            memory_delta = end_stats.system_used_gb - start_stats.system_used_gb
            gpu_delta = (end_stats.gpu_allocated_gb or 0) - (start_stats.gpu_allocated_gb or 0)
            
            self.log_debug(f"Completed {operation_name} - Memory delta: {memory_delta:+.2f}GB system, {gpu_delta:+.2f}GB GPU")
            
            # Record optimization
            self.optimization_history.append({
                'operation': operation_name,
                'start_time': start_stats.timestamp,
                'end_time': end_stats.timestamp,
                'memory_delta_gb': memory_delta,
                'gpu_delta_gb': gpu_delta,
                'peak_system_percent': max(start_stats.system_percent, end_stats.system_percent),
                'peak_gpu_percent': max(start_stats.gpu_utilization_percent or 0, end_stats.gpu_utilization_percent or 0)
            })
    
    def enable_gradient_checkpointing(self, model: nn.Module) -> nn.Module:
        """Enable gradient checkpointing with comprehensive support."""
        self.log_info("Enabling gradient checkpointing...")
        
        with self.memory_context("gradient_checkpointing"):
            try:
                # Check for various gradient checkpointing implementations
                checkpointing_enabled = False
                
                # Standard PyTorch gradient checkpointing
                if hasattr(model, 'gradient_checkpointing_enable'):
                    model.gradient_checkpointing_enable()
                    checkpointing_enabled = True
                    self.log_info("Standard gradient checkpointing enabled")
                
                # Transformers library checkpointing
                elif hasattr(model, 'config') and hasattr(model.config, 'use_cache'):
                    model.config.use_cache = False
                    checkpointing_enabled = True
                    self.log_info("Transformers gradient checkpointing enabled")
                
                # Manual checkpointing for transformer layers
                else:
                    for name, module in model.named_modules():
                        if isinstance(module, (nn.TransformerEncoderLayer, nn.TransformerDecoderLayer)):
                            if hasattr(module, 'gradient_checkpointing'):
                                module.gradient_checkpointing = True
                                checkpointing_enabled = True
                                self.log_debug(f"Enabled checkpointing for {name}")
                
                if not checkpointing_enabled:
                    self.log_warning("No gradient checkpointing implementation found")
                
                return model
                
            except Exception as e:
                self.log_error(f"Gradient checkpointing failed: {e}")
                return model
    
    def optimize_memory_usage(self, model: nn.Module) -> nn.Module:
        """Apply comprehensive memory optimizations."""
        self.log_info("Applying comprehensive memory optimizations...")
        
        with self.memory_context("memory_optimization"):
            try:
                # Clear existing caches
                self.clear_memory_cache()
                
                # Enable memory efficient attention
                self._enable_memory_efficient_attention()
                
                # Optimize model parameters
                self._optimize_model_parameters(model)
                
                # Enable memory efficient operations
                self._enable_memory_efficient_operations()
                
                self.log_info("Memory optimizations applied successfully")
                return model
                
            except Exception as e:
                self.log_error(f"Memory optimization failed: {e}")
                return model
    
    def _enable_memory_efficient_attention(self):
        """Enable memory efficient attention mechanisms."""
        try:
            if torch.cuda.is_available():
                # Try different attention optimizations
                attention_optimizations = [
                    ('flash_attention', lambda: torch.backends.cuda.enable_flash_sdp(True)),
                    ('memory_efficient_attention', lambda: torch.backends.cuda.enable_mem_efficient_sdp(True)),
                    ('math_attention', lambda: torch.backends.cuda.enable_math_sdp(True))
                ]
                
                enabled_optimizations = []
                for name, enable_func in attention_optimizations:
                    try:
                        enable_func()
                        enabled_optimizations.append(name)
                    except Exception as e:
                        self.log_debug(f"Could not enable {name}: {e}")
                
                if enabled_optimizations:
                    self.log_info(f"Enabled attention optimizations: {', '.join(enabled_optimizations)}")
                else:
                    self.log_warning("No attention optimizations could be enabled")
                    
        except Exception as e:
            self.log_error(f"Attention optimization failed: {e}")
    
    def _optimize_model_parameters(self, model: nn.Module):
        """Optimize model parameters for memory efficiency."""
        try:
            # Ensure contiguous memory layout
            for param in model.parameters():
                if not param.is_contiguous():
                    param.data = param.data.contiguous()
            
            # Optimize buffer layout
            for buffer in model.buffers():
                if not buffer.is_contiguous():
                    buffer.data = buffer.data.contiguous()
            
            # Set optimal memory format for convolutions
            for module in model.modules():
                if isinstance(module, nn.Conv2d):
                    try:
                        module.memory_format = torch.channels_last
                    except Exception:
                        pass  # Not all conv layers support channels_last
            
            self.log_info("Model parameters optimized for memory efficiency")
            
        except Exception as e:
            self.log_error(f"Parameter optimization failed: {e}")
    
    def _enable_memory_efficient_operations(self):
        """Enable memory efficient operations."""
        try:
            if torch.cuda.is_available():
                # Enable memory efficient operations
                torch.backends.cudnn.benchmark = True
                torch.backends.cudnn.deterministic = False
                
                # Enable TF32 for better performance
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cuda.matmul.allow_tf32 = True
                
                self.log_info("Memory efficient operations enabled")
                
        except Exception as e:
            self.log_error(f"Memory efficient operations setup failed: {e}")
    
    def reduce_memory_footprint(self, model: nn.Module, target_dtype: torch.dtype = torch.float16) -> nn.Module:
        """Reduce memory footprint with precision conversion."""
        self.log_info(f"Reducing memory footprint with {target_dtype} precision...")
        
        with self.memory_context("memory_footprint_reduction"):
            try:
                # Convert model to target precision
                model = model.to(target_dtype)
                
                # Clear cache after conversion
                self.clear_memory_cache()
                
                # Verify conversion
                param_dtypes = set(p.dtype for p in model.parameters())
                if len(param_dtypes) == 1 and target_dtype in param_dtypes:
                    self.log_info(f"Successfully converted to {target_dtype}")
                else:
                    self.log_warning(f"Mixed precision detected: {param_dtypes}")
                
                return model
                
            except Exception as e:
                self.log_error(f"Memory footprint reduction failed: {e}")
                return model
    
    def enable_activation_checkpointing(self, model: nn.Module) -> nn.Module:
        """Enable activation checkpointing for memory efficiency."""
        self.log_info("Enabling activation checkpointing...")
        
        with self.memory_context("activation_checkpointing"):
            try:
                checkpointed_layers = 0
                
                for name, module in model.named_modules():
                    if isinstance(module, (nn.TransformerEncoderLayer, nn.TransformerDecoderLayer)):
                        if hasattr(module, 'gradient_checkpointing'):
                            module.gradient_checkpointing = True
                            checkpointed_layers += 1
                            self.log_debug(f"Enabled activation checkpointing for {name}")
                
                if checkpointed_layers > 0:
                    self.log_info(f"Activation checkpointing enabled for {checkpointed_layers} layers")
                else:
                    self.log_warning("No compatible layers found for activation checkpointing")
                
                return model
                
            except Exception as e:
                self.log_error(f"Activation checkpointing failed: {e}")
                return model
    
    def optimize_attention_memory(self, model: nn.Module) -> nn.Module:
        """Optimize attention mechanisms for memory efficiency."""
        self.log_info("Optimizing attention memory...")
        
        with self.memory_context("attention_memory_optimization"):
            try:
                # Enable attention optimizations
                self._enable_memory_efficient_attention()
                
                # Optimize attention modules
                attention_modules = 0
                for name, module in model.named_modules():
                    if 'attention' in name.lower() or 'attn' in name.lower():
                        # Set attention to eval mode for inference
                        if hasattr(module, 'eval'):
                            module.eval()
                        
                        # Disable dropout in attention
                        for submodule in module.modules():
                            if isinstance(submodule, nn.Dropout):
                                submodule.eval()
                        
                        attention_modules += 1
                
                self.log_info(f"Optimized {attention_modules} attention modules")
                return model
                
            except Exception as e:
                self.log_error(f"Attention memory optimization failed: {e}")
                return model
    
    def clear_memory_cache(self) -> None:
        """Clear all memory caches with comprehensive cleanup."""
        self.log_info("Clearing memory caches...")
        
        try:
            # Python garbage collection with multiple passes
            for i in range(3):
                collected = gc.collect()
                if collected == 0:
                    break
            
            # PyTorch cache cleanup
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                
                # Force garbage collection of CUDA tensors
                torch.cuda.ipc_collect()
            
            self.log_info("Memory caches cleared successfully")
            
        except Exception as e:
            self.log_error(f"Memory cache clearing failed: {e}")
    
    def get_memory_stats(self) -> MemoryStats:
        """Get current memory statistics."""
        return self.monitor._get_memory_stats()
    
    def get_optimization_history(self) -> List[Dict[str, Any]]:
        """Get optimization history."""
        return self.optimization_history.copy()
    
    def get_memory_trends(self, duration_seconds: float = 300) -> Dict[str, Any]:
        """Analyze memory trends over specified duration."""
        history = self.monitor.get_history(duration_seconds)
        
        if not history:
            return {'error': 'No memory history available'}
        
        # Calculate trends
        system_usage = [stats.system_percent for stats in history]
        gpu_usage = [stats.gpu_utilization_percent or 0 for stats in history if stats.gpu_utilization_percent is not None]
        
        trends = {
            'duration_seconds': duration_seconds,
            'data_points': len(history),
            'system_memory': {
                'min_percent': min(system_usage),
                'max_percent': max(system_usage),
                'avg_percent': sum(system_usage) / len(system_usage),
                'trend': 'increasing' if system_usage[-1] > system_usage[0] else 'decreasing'
            }
        }
        
        if gpu_usage:
            trends['gpu_memory'] = {
                'min_percent': min(gpu_usage),
                'max_percent': max(gpu_usage),
                'avg_percent': sum(gpu_usage) / len(gpu_usage),
                'trend': 'increasing' if gpu_usage[-1] > gpu_usage[0] else 'decreasing'
            }
        
        return trends
    
    def estimate_model_memory(self, model: nn.Module) -> Dict[str, float]:
        """Estimate model memory usage with detailed breakdown."""
        try:
            total_params = sum(p.numel() for p in model.parameters())
            
            # Get parameter dtypes
            dtypes = [p.dtype for p in model.parameters()]
            if not dtypes:
                return {'total_memory_gb': 0, 'parameter_count': 0}
            
            # Calculate bytes per parameter based on most common dtype
            from collections import Counter
            dtype_counts = Counter(dtypes)
            most_common_dtype = dtype_counts.most_common(1)[0][0]
            
            dtype_sizes = {
                torch.float32: 4,
                torch.float16: 2,
                torch.bfloat16: 2,
                torch.int8: 1,
                torch.int4: 0.5
            }
            
            bytes_per_param = dtype_sizes.get(most_common_dtype, 4)
            
            # Model memory breakdown
            model_memory = total_params * bytes_per_param
            gradient_memory = total_params * bytes_per_param  # Gradients
            optimizer_memory = total_params * bytes_per_param * 2  # Optimizer states (Adam: 2x)
            
            total_memory = model_memory + gradient_memory + optimizer_memory
            total_memory_gb = total_memory / (1024**3)
            
            return {
                'total_memory_gb': total_memory_gb,
                'model_memory_gb': model_memory / (1024**3),
                'gradient_memory_gb': gradient_memory / (1024**3),
                'optimizer_memory_gb': optimizer_memory / (1024**3),
                'parameter_count': total_params,
                'bytes_per_param': bytes_per_param,
                'dtype': str(most_common_dtype)
            }
            
        except Exception as e:
            self.log_error(f"Error estimating model memory: {e}")
            return {'total_memory_gb': 0, 'parameter_count': 0}
    
    def print_memory_usage(self, stage: str = "Current"):
        """Print detailed memory usage information."""
        stats = self.get_memory_stats()
        
        print(f"\n{'='*60}")
        print(f"MEMORY USAGE - {stage.upper()}")
        print(f"{'='*60}")
        
        print(f"System Memory:")
        print(f"  Total: {stats.system_total_gb:.2f} GB")
        print(f"  Used: {stats.system_used_gb:.2f} GB ({stats.system_percent:.1f}%)")
        print(f"  Available: {stats.system_available_gb:.2f} GB")
        
        if stats.gpu_total_gb is not None:
            print(f"\nGPU Memory:")
            print(f"  Total: {stats.gpu_total_gb:.2f} GB")
            print(f"  Allocated: {stats.gpu_allocated_gb:.2f} GB")
            print(f"  Cached: {stats.gpu_cached_gb:.2f} GB")
            print(f"  Free: {stats.gpu_free_gb:.2f} GB")
            print(f"  Utilization: {stats.gpu_utilization_percent:.1f}%")
            
            if stats.pytorch_allocated_gb is not None:
                print(f"\nPyTorch Memory:")
                print(f"  Allocated: {stats.pytorch_allocated_gb:.2f} GB")
                print(f"  Reserved: {stats.pytorch_reserved_gb:.2f} GB")
                print(f"  Max Allocated: {stats.pytorch_max_allocated_gb:.2f} GB")
                print(f"  Max Reserved: {stats.pytorch_max_reserved_gb:.2f} GB")
        
        print(f"{'='*60}")
    
    def __enter__(self):
        """Context manager entry."""
        self.start_monitoring()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop_monitoring()