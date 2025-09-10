"""
General utilities for Qwen-Image pruning system.
Common helper functions and utilities.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Any, Tuple, Union
import time
import os
import json
from datetime import datetime

from logger import LoggerMixin


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Count parameters in different components of the model."""
    param_counts = {
        'total': 0,
        'trainable': 0,
        'non_trainable': 0,
        'by_component': {}
    }
    
    # Count total parameters
    for param in model.parameters():
        param_counts['total'] += param.numel()
        if param.requires_grad:
            param_counts['trainable'] += param.numel()
        else:
            param_counts['non_trainable'] += param.numel()
    
    # Count by component
    for name, module in model.named_modules():
        if any(comp in name.lower() for comp in ['text_encoder', 'transformer', 'vae', 'unet']):
            component_params = sum(p.numel() for p in module.parameters())
            param_counts['by_component'][name] = component_params
    
    return param_counts


def estimate_model_size(model: torch.nn.Module, dtype: torch.dtype = torch.float32) -> Dict[str, float]:
    """Estimate model size in different units."""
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
    
    total_bytes = total_params * bytes_per_param
    
    return {
        'parameters': total_params,
        'bytes': total_bytes,
        'kilobytes': total_bytes / 1024,
        'megabytes': total_bytes / (1024**2),
        'gigabytes': total_bytes / (1024**3),
        'dtype': str(dtype),
        'bytes_per_param': bytes_per_param
    }


def format_number(num: Union[int, float]) -> str:
    """Format large numbers in human-readable format."""
    if num >= 1e9:
        return f"{num/1e9:.2f}B"
    elif num >= 1e6:
        return f"{num/1e6:.2f}M"
    elif num >= 1e3:
        return f"{num/1e3:.2f}K"
    else:
        return str(num)


def format_memory(memory_bytes: float) -> str:
    """Format memory size in human-readable format."""
    if memory_bytes >= 1024**3:
        return f"{memory_bytes/(1024**3):.2f} GB"
    elif memory_bytes >= 1024**2:
        return f"{memory_bytes/(1024**2):.2f} MB"
    elif memory_bytes >= 1024:
        return f"{memory_bytes/1024:.2f} KB"
    else:
        return f"{memory_bytes:.2f} B"


def create_progress_bar(current: int, total: int, width: int = 50) -> str:
    """Create a text-based progress bar."""
    if total == 0:
        return "[" + "=" * width + "] 100%"
    
    progress = current / total
    filled = int(width * progress)
    bar = "=" * filled + "-" * (width - filled)
    percentage = int(progress * 100)
    
    return f"[{bar}] {percentage}%"


def time_function(func):
    """Decorator to time function execution."""
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        print(f"{func.__name__} executed in {execution_time:.2f} seconds")
        return result
    return wrapper


class Timer:
    """Context manager for timing code blocks."""
    
    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        execution_time = self.end_time - self.start_time
        print(f"{self.name} completed in {execution_time:.2f} seconds")
    
    @property
    def elapsed_time(self) -> float:
        """Get elapsed time in seconds."""
        if self.start_time is None:
            return 0.0
        end_time = self.end_time or time.time()
        return end_time - self.start_time


def save_json(data: Dict[str, Any], filepath: str) -> bool:
    """Save data to JSON file."""
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        return True
    except Exception as e:
        print(f"Error saving JSON to {filepath}: {e}")
        return False


def load_json(filepath: str) -> Optional[Dict[str, Any]]:
    """Load data from JSON file."""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading JSON from {filepath}: {e}")
        return None


def ensure_directory(path: str) -> bool:
    """Ensure directory exists, create if it doesn't."""
    try:
        os.makedirs(path, exist_ok=True)
        return True
    except Exception as e:
        print(f"Error creating directory {path}: {e}")
        return False


def get_timestamp() -> str:
    """Get current timestamp in ISO format."""
    return datetime.now().isoformat()


def validate_file_path(filepath: str) -> bool:
    """Validate if file path exists and is accessible."""
    return os.path.exists(filepath) and os.access(filepath, os.R_OK)


def validate_directory_path(dirpath: str) -> bool:
    """Validate if directory path exists and is accessible."""
    return os.path.exists(dirpath) and os.path.isdir(dirpath) and os.access(dirpath, os.R_OK)


def find_files_with_extension(directory: str, extension: str) -> List[str]:
    """Find all files with specific extension in directory."""
    files = []
    try:
        for root, dirs, filenames in os.walk(directory):
            for filename in filenames:
                if filename.endswith(extension):
                    files.append(os.path.join(root, filename))
    except Exception as e:
        print(f"Error finding files: {e}")
    
    return files


def calculate_sparsity(tensor: torch.Tensor) -> float:
    """Calculate sparsity of a tensor (fraction of zero elements)."""
    if tensor.numel() == 0:
        return 0.0
    
    zero_elements = (tensor == 0).sum().item()
    total_elements = tensor.numel()
    
    return zero_elements / total_elements


def calculate_compression_ratio(original_size: int, compressed_size: int) -> float:
    """Calculate compression ratio."""
    if compressed_size == 0:
        return float('inf')
    
    return original_size / compressed_size


def calculate_compression_percentage(original_size: int, compressed_size: int) -> float:
    """Calculate compression percentage."""
    if original_size == 0:
        return 0.0
    
    return (1.0 - compressed_size / original_size) * 100


class Statistics:
    """Simple statistics calculator."""
    
    def __init__(self):
        self.values = []
    
    def add(self, value: float):
        """Add a value to the statistics."""
        self.values.append(value)
    
    def mean(self) -> float:
        """Calculate mean."""
        return sum(self.values) / len(self.values) if self.values else 0.0
    
    def median(self) -> float:
        """Calculate median."""
        if not self.values:
            return 0.0
        
        sorted_values = sorted(self.values)
        n = len(sorted_values)
        
        if n % 2 == 0:
            return (sorted_values[n//2 - 1] + sorted_values[n//2]) / 2
        else:
            return sorted_values[n//2]
    
    def std(self) -> float:
        """Calculate standard deviation."""
        if len(self.values) < 2:
            return 0.0
        
        mean_val = self.mean()
        variance = sum((x - mean_val) ** 2 for x in self.values) / (len(self.values) - 1)
        return variance ** 0.5
    
    def min(self) -> float:
        """Get minimum value."""
        return min(self.values) if self.values else 0.0
    
    def max(self) -> float:
        """Get maximum value."""
        return max(self.values) if self.values else 0.0
    
    def count(self) -> int:
        """Get count of values."""
        return len(self.values)
    
    def reset(self):
        """Reset statistics."""
        self.values.clear()
    
    def summary(self) -> Dict[str, float]:
        """Get summary statistics."""
        return {
            'count': self.count(),
            'mean': self.mean(),
            'median': self.median(),
            'std': self.std(),
            'min': self.min(),
            'max': self.max()
        }
