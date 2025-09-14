#!/usr/bin/env python3
"""
Simplified Batch Scheduler
=========================

Flattened batch scheduling without complex pipeline overhead.
Focuses on efficient batch creation and processing coordination.
"""

import queue
import time
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import torch
from logger import LoggerMixin


@dataclass
class BatchConfig:
    """Configuration for batch scheduling."""
    enable_parallel_processing: bool = True
    max_workers: int = 12
    chunk_size_mb: int = 1000
    enable_prefetching: bool = True


class SimpleBatchScheduler(LoggerMixin):
    """Simplified batch scheduler for efficient processing."""
    
    def __init__(self, config: BatchConfig):
        super().__init__()
        self.config = config
        self.batch_stats = {
            'total_batches': 0,
            'completed_batches': 0,
            'avg_batch_time': 0.0,
            'total_processing_time': 0.0,
            'throughput_tensors_per_sec': 0.0
        }
    
    def create_smart_batches(self, component_keys: List[str], state_dict: Dict, 
                           batch_size: int) -> List[List[Tuple[str, torch.Tensor]]]:
        """Create intelligent batches based on tensor characteristics."""
        batches = []
        current_batch = []
        current_batch_memory = 0
        
        for key in component_keys:
            if key in state_dict:
                tensor = state_dict[key]
                tensor_memory = tensor.numel() * tensor.element_size() / (1024 * 1024)  # MB
                
                # Check if adding this tensor would exceed batch limits
                if (len(current_batch) >= batch_size or 
                    current_batch_memory + tensor_memory > self.config.chunk_size_mb):
                    # Start new batch
                    if current_batch:
                        batches.append(current_batch)
                    current_batch = [(key, tensor)]
                    current_batch_memory = tensor_memory
                else:
                    # Add to current batch
                    current_batch.append((key, tensor))
                    current_batch_memory += tensor_memory
        
        # Add final batch
        if current_batch:
            batches.append(current_batch)
        
        return batches
    
    def update_batch_stats(self, batch_count: int, processing_time: float, 
                          total_tensors: int):
        """Update batch processing statistics."""
        self.batch_stats['completed_batches'] += batch_count
        self.batch_stats['total_processing_time'] += processing_time
        
        # Update average batch time
        if self.batch_stats['completed_batches'] > 0:
            self.batch_stats['avg_batch_time'] = (
                self.batch_stats['total_processing_time'] / 
                self.batch_stats['completed_batches']
            )
        
        # Update throughput
        if processing_time > 0:
            self.batch_stats['throughput_tensors_per_sec'] = total_tensors / processing_time
    
    def get_batch_stats(self) -> Dict:
        """Get current batch statistics."""
        return self.batch_stats.copy()
    
    def reset_stats(self):
        """Reset batch statistics."""
        self.batch_stats = {
            'total_batches': 0,
            'completed_batches': 0,
            'avg_batch_time': 0.0,
            'total_processing_time': 0.0,
            'throughput_tensors_per_sec': 0.0
        }
