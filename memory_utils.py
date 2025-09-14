"""
Memory utilities for Qwen-Image pruning system.
Memory monitoring and estimation functionality.
"""

import torch
import psutil
import gc
from typing import Dict, List, Optional, Any
import time

from logger import LoggerMixin


class MemoryUtils(LoggerMixin):
    """Memory monitoring and management utilities."""
    
    def __init__(self):
        super().__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage statistics."""
        memory_info = {}
        
        # System memory
        system_memory = psutil.virtual_memory()
        memory_info['system_total_gb'] = system_memory.total / (1024**3)
        memory_info['system_used_gb'] = system_memory.used / (1024**3)
        memory_info['system_available_gb'] = system_memory.available / (1024**3)
        memory_info['system_percent'] = system_memory.percent
        
        # GPU memory (if available)
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory
            gpu_allocated = torch.cuda.memory_allocated(0)
            gpu_cached = torch.cuda.memory_reserved(0)
            
            memory_info['gpu_total_gb'] = gpu_memory / (1024**3)
            memory_info['gpu_allocated_gb'] = gpu_allocated / (1024**3)
            memory_info['gpu_cached_gb'] = gpu_cached / (1024**3)
            memory_info['gpu_free_gb'] = (gpu_memory - gpu_cached) / (1024**3)
            memory_info['gpu_utilization_percent'] = (gpu_cached / gpu_memory) * 100
        
        return memory_info
    
    def estimate_model_memory(self, model: torch.nn.Module, dtype: torch.dtype = torch.float32) -> float:
        """Estimate memory usage of a model."""
        total_params = sum(p.numel() for p in model.parameters())
        
        # Calculate bytes per parameter based on dtype
        if dtype == torch.float32:
            bytes_per_param = 4
        elif dtype == torch.float16:
            bytes_per_param = 2
        elif dtype == torch.bfloat16:
            bytes_per_param = 2
        elif dtype == torch.int8:
            bytes_per_param = 1
        else:
            bytes_per_param = 4  # Default to float32
        
        # Model memory (parameters + gradients + optimizer states)
        model_memory = total_params * bytes_per_param * 3  # 3x for parameters, gradients, optimizer
        
        # Convert to GB
        model_memory_gb = model_memory / (1024**3)
        
        return model_memory_gb
    
    def estimate_inference_memory(self, model: torch.nn.Module, batch_size: int = 1, 
                                 sequence_length: int = 512, image_size: int = 512) -> float:
        """Estimate memory usage during inference."""
        # This is a simplified estimation
        # In practice, you'd need to consider the actual model architecture
        
        # Base model memory
        model_memory = self.estimate_model_memory(model)
        
        # Activation memory (rough estimation)
        # This is highly dependent on model architecture
        activation_memory = batch_size * sequence_length * 1024 * 4 / (1024**3)  # Rough estimate
        
        # Total inference memory
        total_memory = model_memory + activation_memory
        
        return total_memory
    
    def print_memory_usage(self, stage: str = "Current"):
        """Print current memory usage."""
        memory_info = self.get_memory_usage()
        
        print(f"\n{'='*50}")
        print(f"MEMORY USAGE - {stage.upper()}")
        print(f"{'='*50}")
        
        print(f"System Memory:")
        print(f"  Total: {memory_info['system_total_gb']:.2f} GB")
        print(f"  Used: {memory_info['system_used_gb']:.2f} GB ({memory_info['system_percent']:.1f}%)")
        print(f"  Available: {memory_info['system_available_gb']:.2f} GB")
        
        if 'gpu_total_gb' in memory_info:
            print(f"\nGPU Memory:")
            print(f"  Total: {memory_info['gpu_total_gb']:.2f} GB")
            print(f"  Allocated: {memory_info['gpu_allocated_gb']:.2f} GB")
            print(f"  Cached: {memory_info['gpu_cached_gb']:.2f} GB")
            print(f"  Free: {memory_info['gpu_free_gb']:.2f} GB")
            print(f"  Utilization: {memory_info['gpu_utilization_percent']:.1f}%")
        
        print(f"{'='*50}")
    
    def cleanup_memory(self):
        """Clean up memory and free unused resources."""
        self.log_info("Cleaning up memory...")
        
        # Python garbage collection
        gc.collect()
        
        # PyTorch cache cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            # OPTIMIZATION: Reduce CUDA synchronization calls for better performance
            # torch.cuda.synchronize()  # Commented out to reduce blocking
        
        self.log_info("Memory cleanup completed")
    
    def monitor_memory_usage(self, duration_seconds: int = 60, interval_seconds: int = 5) -> List[Dict[str, float]]:
        """Monitor memory usage over time."""
        self.log_info(f"Monitoring memory usage for {duration_seconds} seconds...")
        
        memory_history = []
        start_time = time.time()
        
        while time.time() - start_time < duration_seconds:
            memory_info = self.get_memory_usage()
            memory_info['timestamp'] = time.time() - start_time
            memory_history.append(memory_info)
            
            # OPTIMIZATION: Reduce blocking sleep time for better responsiveness
            time.sleep(min(interval_seconds, 0.05))  # Max 50ms sleep
        
        self.log_info("Memory monitoring completed")
        return memory_history
    
    def get_memory_recommendations(self, target_memory_gb: float, 
                                  current_memory_gb: float) -> List[str]:
        """Get memory optimization recommendations."""
        recommendations = []
        
        reduction_ratio = target_memory_gb / current_memory_gb
        
        if reduction_ratio > 0.8:
            recommendations.append("Small memory reduction needed - consider light pruning")
        elif reduction_ratio > 0.6:
            recommendations.append("Moderate memory reduction needed - use balanced pruning")
        elif reduction_ratio > 0.4:
            recommendations.append("Large memory reduction needed - use aggressive pruning")
        else:
            recommendations.append("Very large memory reduction needed - use memory-optimized pruning")
        
        if reduction_ratio < 0.5:
            recommendations.append("Consider using mixed precision (float16/bfloat16) to reduce memory if needed")
            recommendations.append("Consider gradient checkpointing to reduce activation memory")
        
        if reduction_ratio < 0.3:
            recommendations.append("Consider model quantization for extreme memory reduction")
            recommendations.append("Consider using CPU offloading for very large models")
        
        return recommendations
    
    def check_memory_constraints(self, model: torch.nn.Module, 
                                available_memory_gb: float) -> Dict[str, Any]:
        """Check if model fits within memory constraints."""
        model_memory = self.estimate_model_memory(model)
        
        # Add some buffer for activations and other overhead
        required_memory = model_memory * 1.5
        
        fits_in_memory = required_memory <= available_memory_gb
        
        return {
            'model_memory_gb': model_memory,
            'required_memory_gb': required_memory,
            'available_memory_gb': available_memory_gb,
            'fits_in_memory': fits_in_memory,
            'memory_margin_gb': available_memory_gb - required_memory,
            'memory_utilization_percent': (required_memory / available_memory_gb) * 100
        }
    
    def optimize_memory_usage(self, model: torch.nn.Module) -> torch.nn.Module:
        """Apply memory optimizations to the model."""
        self.log_info("Applying memory optimizations...")
        
        # Convert to half precision if not already
        if not any(p.dtype in [torch.float16, torch.bfloat16] for p in model.parameters()):
            model = model.half()
            self.log_info("Converted model to half precision")
        
        # Enable gradient checkpointing if available
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
            self.log_info("Enabled gradient checkpointing")
        
        return model
