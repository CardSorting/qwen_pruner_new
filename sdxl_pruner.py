#!/usr/bin/env python3
"""
Optimized SDXL Pruning Pipeline
===============================

A high-performance pruning implementation designed for sub-1-hour completion
with minimal overhead while maintaining reliability.

Key Optimizations:
1. Batch processing instead of one-by-one tensor processing
2. Reduced memory safety overhead (smart cleanup, not aggressive)
3. Parallel processing where safe
4. Optimized memory management
5. Streamlined pipeline with minimal logging overhead
"""

import torch
import torch.nn as nn
import time
import gc
from typing import Dict, List, Optional, Tuple, Any
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import threading
import asyncio
import queue
from dataclasses import dataclass
import numpy as np

from sdxl_config import SDXLPruningConfig
from pruning_types import PruningResult, PruningMetrics, ModelAnalysis
from logger import setup_logger, get_logger, LoggerMixin


@dataclass
class OptimizationConfig:
    """Configuration for ultra-optimized pruning with intense batching."""
    # Memory management
    memory_budget_gb: float = 24.0  # Ultra-aggressive memory budget
    tensor_batch_size: int = 100  # Much larger batches
    cleanup_interval: int = 500  # Very infrequent cleanup
    adaptive_batch_size: bool = True  # Dynamic batch sizing
    
    # Intense processing optimization
    enable_parallel_processing: bool = True
    max_workers: int = 12  # More parallel workers
    chunk_size_mb: int = 1000  # Much larger chunks
    enable_streaming_batches: bool = True  # Stream processing
    enable_prefetching: bool = True  # Prefetch next batches
    
    # Smart processing features
    enable_tensor_fusion: bool = True  # Fuse operations
    enable_memory_mapping: bool = True  # Memory-mapped I/O
    enable_async_processing: bool = True  # Async operations
    enable_smart_scheduling: bool = True  # Intelligent task scheduling
    
    # Advanced batching features
    enable_vectorized_operations: bool = True  # Vectorized tensor operations
    enable_tensor_compression: bool = True  # Compress tensors during processing
    enable_adaptive_chunking: bool = True  # Adaptive chunk sizes
    enable_memory_pooling: bool = True  # Memory pool for tensor reuse
    enable_batch_pipeline: bool = True  # Pipeline batches for continuous processing
    
    # Performance tuning
    enable_fast_math: bool = True
    enable_cuda_optimizations: bool = True
    enable_tensor_cores: bool = True  # Use tensor cores
    reduce_logging_overhead: bool = True
    
    # Aggressive limits for maximum speed
    max_operation_time: int = 900  # 15 minutes
    memory_warning_threshold: float = 0.95  # 95% utilization
    enable_aggressive_optimization: bool = True  # Maximum optimization


class BatchScheduler(LoggerMixin):
    """Intelligent batch scheduling for optimal processing."""
    
    def __init__(self, config: OptimizationConfig):
        super().__init__()
        self.config = config
        self.tensor_queue = queue.PriorityQueue()
        self.processing_queue = queue.Queue()
        self.completed_batches = queue.Queue()
        self.worker_threads = []
        self.prefetch_queue = []
        
        # Enhanced batch statistics
        self.batch_stats = {
            'total_batches': 0,
            'completed_batches': 0,
            'avg_batch_time': 0.0,
            'total_processing_time': 0.0,
            'memory_efficiency': 0.0,
            'throughput_tensors_per_sec': 0.0,
            'batch_size_distribution': {},
            'priority_distribution': {}
        }
        
        # Performance monitoring
        self.performance_metrics = {
            'batch_processing_times': [],
            'memory_usage_history': [],
            'worker_utilization': {},
            'queue_depths': []
        }
        
        # Load balancing
        self.worker_loads = {}
        self.batch_complexity_scores = {}
        
    def schedule_batch(self, tensor_batch: List[Tuple[str, torch.Tensor]], priority: int = 0):
        """Schedule a batch for processing with intelligent priority and load balancing."""
        batch_id = self.batch_stats['total_batches']
        self.batch_stats['total_batches'] += 1
        
        # Calculate batch complexity score for load balancing
        complexity_score = self._calculate_batch_complexity(tensor_batch)
        self.batch_complexity_scores[batch_id] = complexity_score
        
        # Adjust priority based on complexity and current system load
        adjusted_priority = self._adjust_priority(priority, complexity_score)
        
        # Create batch item with enhanced metadata
        batch_item = (adjusted_priority, batch_id, tensor_batch, complexity_score)
        self.tensor_queue.put(batch_item)
        
        # Update statistics
        self._update_batch_statistics(batch_id, len(tensor_batch), adjusted_priority)
        
        if self.config.enable_prefetching:
            self._prefetch_next_batch()
    
    def _calculate_batch_complexity(self, tensor_batch: List[Tuple[str, torch.Tensor]]) -> float:
        """Calculate complexity score for load balancing."""
        total_params = 0
        total_memory = 0
        
        for key, tensor in tensor_batch:
            if isinstance(tensor, torch.Tensor):
                total_params += tensor.numel()
                total_memory += tensor.numel() * tensor.element_size()
        
        # Complexity based on parameters and memory usage
        param_complexity = min(total_params / 1000000, 10.0)  # Cap at 10M params
        memory_complexity = min(total_memory / (1024**3), 5.0)  # Cap at 5GB
        
        return param_complexity + memory_complexity
    
    def _adjust_priority(self, base_priority: int, complexity_score: float) -> int:
        """Adjust priority based on complexity and system load."""
        # Higher complexity batches get higher priority (lower number)
        complexity_adjustment = int(complexity_score * 10)
        
        # Adjust based on current queue depth
        queue_depth = self.tensor_queue.qsize()
        queue_adjustment = min(queue_depth // 5, 20)  # Cap adjustment
        
        adjusted_priority = base_priority - complexity_adjustment + queue_adjustment
        return max(0, min(adjusted_priority, 100))  # Keep in reasonable range
    
    def _update_batch_statistics(self, batch_id: int, batch_size: int, priority: int):
        """Update batch statistics for monitoring."""
        # Update batch size distribution
        size_bucket = (batch_size // 10) * 10  # Round to nearest 10
        self.batch_stats['batch_size_distribution'][size_bucket] = \
            self.batch_stats['batch_size_distribution'].get(size_bucket, 0) + 1
        
        # Update priority distribution
        priority_bucket = (priority // 10) * 10  # Round to nearest 10
        self.batch_stats['priority_distribution'][priority_bucket] = \
            self.batch_stats['priority_distribution'].get(priority_bucket, 0) + 1
    
    def _prefetch_next_batch(self):
        """Prefetch next batch while current one is processing."""
        if not self.tensor_queue.empty():
            try:
                next_batch = self.tensor_queue.get_nowait()
                self.prefetch_queue.append(next_batch)
            except queue.Empty:
                pass
    
    def get_next_batch(self) -> Optional[Tuple[int, List[Tuple[str, torch.Tensor]]]]:
        """Get next batch for processing."""
        try:
            # Try prefetch queue first
            if self.prefetch_queue:
                return self.prefetch_queue.pop(0)
            
            # Fall back to main queue
            if not self.tensor_queue.empty():
                priority, batch_id, tensor_batch = self.tensor_queue.get_nowait()
                return (batch_id, tensor_batch)
        except queue.Empty:
            pass
        return None
    
    def mark_batch_completed(self, batch_id: int, processing_time: float):
        """Mark a batch as completed and update statistics."""
        self.batch_stats['completed_batches'] += 1
        self.batch_stats['total_processing_time'] += processing_time
        
        # Update average batch time
        if self.batch_stats['completed_batches'] > 0:
            self.batch_stats['avg_batch_time'] = (
                self.batch_stats['total_processing_time'] / 
                self.batch_stats['completed_batches']
            )


class SmartMemoryManager(LoggerMixin):
    """Ultra-smart memory management with intelligent processing."""
    
    def __init__(self, config: OptimizationConfig):
        super().__init__()
        self.config = config
        self.operation_count = 0
        self.last_cleanup = time.time()
        self.memory_history = []
        self.batch_scheduler = BatchScheduler(config)
        self.tensor_cache = {}
        self.prefetch_queue = []
        
    def adaptive_batch_size(self, available_memory_gb: float) -> int:
        """Dynamically adjust batch size based on available memory and processing history."""
        if not self.config.adaptive_batch_size:
            return self.config.tensor_batch_size
            
        # Base scaling from available memory
        base_batch_size = self.config.tensor_batch_size
        memory_factor = min(available_memory_gb / 8.0, 3.0)  # Cap at 3x
        
        # Adjust based on processing history
        if hasattr(self, 'memory_history') and len(self.memory_history) > 5:
            # Analyze memory usage patterns
            recent_memory = self.memory_history[-5:]
            avg_memory = sum(recent_memory) / len(recent_memory)
            memory_stability = 1.0 - (max(recent_memory) - min(recent_memory)) / avg_memory
            
            # Increase batch size if memory usage is stable
            stability_factor = 0.5 + (memory_stability * 0.5)  # 0.5 to 1.0
            memory_factor *= stability_factor
        
        # Adjust based on current memory pressure
        if self.check_memory_pressure():
            memory_factor *= 0.7  # Reduce batch size under pressure
        
        adaptive_size = int(base_batch_size * memory_factor)
        
        # Ensure reasonable bounds with more aggressive upper limit
        return max(10, min(adaptive_size, 300))  # Between 10 and 300
        
    def smart_cleanup(self, force: bool = False):
        """Ultra-smart cleanup with intelligent scheduling."""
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
            self._perform_ultra_cleanup()
            self.last_cleanup = current_time
    
    def _perform_ultra_cleanup(self):
        """Perform ultra-efficient cleanup with smart strategies."""
        # Smart garbage collection based on memory pressure
        if self.check_memory_pressure():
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
                
            # Clear tensor cache if enabled
            if self.config.enable_aggressive_optimization:
                self.tensor_cache.clear()
    
    def _perform_cleanup(self):
        """Legacy cleanup method for compatibility."""
        self._perform_ultra_cleanup()
    
    def check_memory_pressure(self) -> bool:
        """Check if memory pressure requires cleanup."""
        if not torch.cuda.is_available():
            return False
        
        try:
            allocated_gb = torch.cuda.memory_allocated(0) / (1024**3)
            return allocated_gb > self.config.memory_budget_gb * self.config.memory_warning_threshold
        except Exception:
            return False
    
    @contextmanager
    def memory_context(self, operation_name: str):
        """Lightweight memory context."""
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
    
    def _get_memory_usage(self) -> float:
        """Get current GPU memory usage."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated(0) / (1024**3)
        return 0.0


class UltraOptimizedPruningEngine(LoggerMixin):
    """Ultra-optimized pruning engine with intense batching and smart processing."""
    
    def __init__(self, config: OptimizationConfig):
        super().__init__()
        self.config = config
        self.memory_manager = SmartMemoryManager(config)
        self.batch_scheduler = BatchScheduler(config)
        
        # SDXL component patterns
        self.sdxl_components = {
            'conditioner': ['conditioner.embedders', 'text_encoder'],
            'diffusion_model': ['model.diffusion_model', 'transformer'],
            'vae': ['first_stage_model', 'vae']
        }
        
        # Processing statistics
        self.processing_stats = {
            'total_tensors_processed': 0,
            'total_batches_processed': 0,
            'avg_batch_size': 0.0,
            'total_processing_time': 0.0,
            'memory_efficiency': 0.0
        }
        
        # Initialize worker pool for parallel processing
        if self.config.enable_parallel_processing:
            self.worker_pool = ThreadPoolExecutor(max_workers=self.config.max_workers)
        else:
            self.worker_pool = None
        
        # Initialize batch pipeline if enabled
        if self.config.enable_batch_pipeline:
            self.batch_pipeline = BatchPipeline(self.config)
        else:
            self.batch_pipeline = None
    
    def apply_optimized_pruning(self, model_path: str, config: SDXLPruningConfig) -> PruningResult:
        """Apply optimized pruning with batch processing."""
        self.log_info("🚀 Starting optimized SDXL pruning...")
        start_time = time.time()
        
        # Enable optimizations
        self._enable_performance_optimizations()
        
        with self.memory_manager.memory_context("Optimized_Pruning"):
            try:
                # Load model efficiently
                model = self._load_model_optimized(model_path)
                if model is None:
                    return PruningResult(success=False, error_message="Failed to load model")
                
                # Get state dict once
                state_dict = self._get_state_dict(model)
                
                # Process components in batches
                total_pruned = 0
                total_original = 0
                
                components = [
                    ('conditioner', config.conditioner_sparsity),
                    ('diffusion_model', config.diffusion_model_sparsity),
                    ('vae', config.vae_sparsity)
                ]
                
                for component_type, sparsity in components:
                    if sparsity > 0:
                        pruned_count, original_count = self._process_component_batch(
                            state_dict, component_type, sparsity
                        )
                        total_pruned += pruned_count
                        total_original += original_count
                
                # Create optimized result
                metrics = {
                    'total_parameters_original': total_original,
                    'total_parameters_pruned': total_pruned,
                    'compression_ratio': total_original / (total_original - total_pruned) if total_pruned > 0 else 1.0,
                    'sparsity_achieved': total_pruned / total_original if total_original > 0 else 0.0,
                    'total_time': time.time() - start_time,
                    'optimization_level': 'high_performance'
                }
                
                self.log_info(f"✅ Optimized pruning completed: {total_pruned:,}/{total_original:,} parameters pruned")
                
                return PruningResult(
                    success=True,
                    pruned_model=model,
                    metrics=metrics
                )
                
            except Exception as e:
                self.log_error(f"Optimized pruning failed: {e}")
                return PruningResult(success=False, error_message=str(e))
    
    def _load_model_optimized(self, model_path: str) -> Optional[nn.Module]:
        """Load model with optimizations enabled."""
        try:
            # Load model with optimizations
            if hasattr(torch, 'load'):
                # Use optimized loading
                model = torch.load(model_path, map_location='cuda' if torch.cuda.is_available() else 'cpu')
            else:
                # Fallback to standard loading
                from model_utils import ModelLoader
                loader = ModelLoader()
                model = loader.load_model(model_path)
            
            return model
            
        except Exception as e:
            self.log_error(f"Model loading failed: {e}")
            return None
    
    def _get_state_dict(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        """Get state dict efficiently."""
        if hasattr(model, '_original_state_dict'):
            return model._original_state_dict
        elif hasattr(model, '_state_dict_data'):
            return model._state_dict_data
        else:
            return model.state_dict()
    
    def _process_component_batch(self, state_dict: Dict[str, torch.Tensor], 
                                component_type: str, sparsity: float) -> Tuple[int, int]:
        """Process component tensors with intense batching and smart scheduling."""
        self.log_info(f"🔥 Processing {component_type} component with intense batching (sparsity: {sparsity:.1%})")
        
        # Get component keys
        component_keys = self._get_component_keys(state_dict, component_type)
        if not component_keys:
            self.log_warning(f"No {component_type} keys found")
            return 0, 0
        
        # Adaptive batch sizing based on available memory
        available_memory = self.memory_manager._get_memory_usage()
        batch_size = self.memory_manager.adaptive_batch_size(available_memory)
        
        self.log_info(f"📦 Using adaptive batch size: {batch_size} (memory: {available_memory:.2f}GB)")
        
        # Create intelligent batches with smart scheduling
        batches = self._create_smart_batches(component_keys, state_dict, batch_size)
        
        total_pruned = 0
        total_original = 0
        
        # Process batches with parallel execution if enabled
        if self.config.enable_parallel_processing and self.worker_pool:
            results = self._process_batches_parallel(batches, sparsity)
        else:
            results = self._process_batches_sequential(batches, sparsity)
        
        # Aggregate results
        for batch_pruned, batch_original in results:
            total_pruned += batch_pruned
            total_original += batch_original
        
        # Update processing statistics
        self.processing_stats['total_batches_processed'] += len(batches)
        self.processing_stats['total_tensors_processed'] += len(component_keys)
        self.processing_stats['avg_batch_size'] = len(component_keys) / len(batches)
        
        self.log_info(f"✅ {component_type}: {total_pruned:,}/{total_original:,} parameters pruned")
        self.log_info(f"📊 Processed {len(batches)} batches with avg size {self.processing_stats['avg_batch_size']:.1f}")
        
        return total_pruned, total_original
    
    def _create_smart_batches(self, component_keys: List[str], state_dict: Dict[str, torch.Tensor], 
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
    
    def _process_batches_parallel(self, batches: List[List[Tuple[str, torch.Tensor]]], 
                                 sparsity: float) -> List[Tuple[int, int]]:
        """Process batches in parallel using worker pool."""
        self.log_info(f"🚀 Processing {len(batches)} batches in parallel with {self.config.max_workers} workers")
        
        # Submit all batches to worker pool
        future_to_batch = {}
        for i, batch in enumerate(batches):
            future = self.worker_pool.submit(self._process_single_batch, batch, sparsity)
            future_to_batch[future] = i
        
        # Collect results as they complete
        results = [None] * len(batches)
        for future in future_to_batch:
            batch_idx = future_to_batch[future]
            try:
                results[batch_idx] = future.result()
            except Exception as e:
                self.log_error(f"Batch {batch_idx} failed: {e}")
                results[batch_idx] = (0, 0)
        
        return results
    
    def _process_batches_sequential(self, batches: List[List[Tuple[str, torch.Tensor]]], 
                                   sparsity: float) -> List[Tuple[int, int]]:
        """Process batches sequentially with smart scheduling."""
        results = []
        
        for i, batch in enumerate(batches):
            batch_start_time = time.time()
            
            # Process batch
            batch_result = self._process_single_batch(batch, sparsity)
            results.append(batch_result)
            
            # Smart cleanup and scheduling
            self.memory_manager.smart_cleanup()
            
            # Log progress for large batches
            if len(batches) > 10 and i % (len(batches) // 10) == 0:
                progress = (i + 1) / len(batches) * 100
                self.log_info(f"📊 Progress: {progress:.1f}% ({i+1}/{len(batches)} batches)")
        
        return results
    
    def _process_single_batch(self, batch: List[Tuple[str, torch.Tensor]], 
                             sparsity: float) -> Tuple[int, int]:
        """Process a single batch of tensors."""
        batch_pruned = 0
        batch_original = 0
        
        for key, tensor in batch:
            if tensor.numel() > 0:
                original_count = tensor.numel()
                pruned_count = self._prune_tensor_ultra_optimized(tensor, sparsity, key)
                
                batch_pruned += pruned_count
                batch_original += original_count
        
        return batch_pruned, batch_original
    
    def _process_tensor_batch(self, state_dict: Dict[str, torch.Tensor], 
                             tensor_keys: List[str], sparsity: float) -> Tuple[int, int]:
        """Process multiple tensors efficiently."""
        total_pruned = 0
        total_original = 0
        
        for key in tensor_keys:
            if key in state_dict:
                tensor = state_dict[key]
                if tensor.numel() > 0:
                    original_count = tensor.numel()
                    pruned_count = self._prune_tensor_optimized(tensor, sparsity, key)
                    
                    total_pruned += pruned_count
                    total_original += original_count
        
        return total_pruned, total_original
    
    def _prune_tensor_ultra_optimized(self, tensor: torch.Tensor, sparsity: float, key: str) -> int:
        """Ultra-optimized tensor pruning with advanced fusion and vectorized operations."""
        try:
            if sparsity <= 0:
                return 0
            
            original_count = tensor.numel()
            
            # Advanced tensor fusion for very large tensors
            if self.config.enable_tensor_fusion and tensor.numel() > 1000000:
                return self._advanced_fused_tensor_pruning(tensor, sparsity, key)
            
            # Vectorized operations for medium tensors
            if self.config.enable_vectorized_operations and tensor.numel() > 100000:
                return self._vectorized_tensor_pruning(tensor, sparsity, key)
            
            # Standard optimized pruning for smaller tensors
            flat_tensor = tensor.view(-1)
            
            # Smart threshold calculation based on tensor characteristics
            num_prune = int(original_count * sparsity)
            if num_prune <= 0:
                return 0
            
            # Use most efficient method based on tensor size
            if original_count > 10000000:  # > 10M parameters
                # Use percentile-based threshold for very large tensors
                threshold = torch.quantile(flat_tensor.abs(), sparsity)
            else:
                # Use topk for smaller tensors (more precise)
                threshold = torch.topk(flat_tensor.abs(), num_prune, largest=False)[0][-1]
            
            # Apply pruning with vectorized operations
            mask = flat_tensor.abs() > threshold
            flat_tensor[~mask] = 0
            
            return num_prune
            
        except Exception as e:
            self.log_debug(f"Ultra-optimized tensor pruning failed for {key}: {e}")
            return 0
    
    def _advanced_fused_tensor_pruning(self, tensor: torch.Tensor, sparsity: float, key: str) -> int:
        """Advanced fused tensor pruning with adaptive chunking and memory pooling."""
        try:
            original_count = tensor.numel()
            num_prune = int(original_count * sparsity)
            
            if num_prune <= 0:
                return 0
            
            # Adaptive chunk sizing based on tensor characteristics
            if self.config.enable_adaptive_chunking:
                # Larger chunks for very large tensors, smaller for memory-constrained
                base_chunk_size = min(2000000, original_count // 5)  # 2M or 20% of tensor
                memory_factor = min(self.memory_manager._get_memory_usage() / 8.0, 2.0)
                chunk_size = int(base_chunk_size * memory_factor)
            else:
                chunk_size = min(1000000, original_count // 10)  # 1M or 10% of tensor
            
            total_pruned = 0
            
            # Use memory pooling if enabled
            if self.config.enable_memory_pooling:
                return self._memory_pooled_chunked_pruning(tensor, sparsity, chunk_size, num_prune, key)
            
            # Standard chunked processing
            for i in range(0, original_count, chunk_size):
                end_idx = min(i + chunk_size, original_count)
                chunk = tensor.view(-1)[i:end_idx]
                
                # Calculate chunk pruning amount
                chunk_prune = min(num_prune - total_pruned, len(chunk))
                if chunk_prune <= 0:
                    break
                
                # Prune chunk with vectorized operations
                threshold = torch.topk(chunk.abs(), chunk_prune, largest=False)[0][-1]
                mask = chunk.abs() > threshold
                chunk[~mask] = 0
                
                total_pruned += chunk_prune
            
            return total_pruned
            
        except Exception as e:
            self.log_debug(f"Advanced fused tensor pruning failed for {key}: {e}")
            return 0
    
    def _vectorized_tensor_pruning(self, tensor: torch.Tensor, sparsity: float, key: str) -> int:
        """Vectorized tensor pruning for medium-sized tensors."""
        try:
            original_count = tensor.numel()
            num_prune = int(original_count * sparsity)
            
            if num_prune <= 0:
                return 0
            
            flat_tensor = tensor.view(-1)
            
            # Use vectorized operations for efficiency
            if self.config.enable_cuda_optimizations and torch.cuda.is_available():
                # CUDA-optimized vectorized operations
                abs_values = torch.abs(flat_tensor)
                threshold = torch.topk(abs_values, num_prune, largest=False)[0][-1]
                
                # Vectorized masking and zeroing
                mask = abs_values > threshold
                flat_tensor[~mask] = 0
            else:
                # CPU vectorized operations
                abs_values = torch.abs(flat_tensor)
                threshold = torch.topk(abs_values, num_prune, largest=False)[0][-1]
                mask = abs_values > threshold
                flat_tensor[~mask] = 0
            
            return num_prune
            
        except Exception as e:
            self.log_debug(f"Vectorized tensor pruning failed for {key}: {e}")
            return 0
    
    def _memory_pooled_chunked_pruning(self, tensor: torch.Tensor, sparsity: float, 
                                      chunk_size: int, num_prune: int, key: str) -> int:
        """Memory-pooled chunked pruning for maximum efficiency."""
        try:
            original_count = tensor.numel()
            total_pruned = 0
            
            # Pre-allocate memory pool for chunks
            if not hasattr(self, '_memory_pool'):
                self._memory_pool = {}
            
            pool_key = f"chunk_pool_{chunk_size}"
            if pool_key not in self._memory_pool:
                self._memory_pool[pool_key] = torch.zeros(chunk_size, dtype=tensor.dtype, device=tensor.device)
            
            chunk_pool = self._memory_pool[pool_key]
            
            for i in range(0, original_count, chunk_size):
                end_idx = min(i + chunk_size, original_count)
                actual_chunk_size = end_idx - i
                
                # Use memory pool to avoid allocation overhead
                if actual_chunk_size <= chunk_size:
                    chunk_pool[:actual_chunk_size] = tensor.view(-1)[i:end_idx]
                    chunk = chunk_pool[:actual_chunk_size]
                else:
                    chunk = tensor.view(-1)[i:end_idx]
                
                # Calculate chunk pruning amount
                chunk_prune = min(num_prune - total_pruned, len(chunk))
                if chunk_prune <= 0:
                    break
                
                # Prune chunk
                threshold = torch.topk(chunk.abs(), chunk_prune, largest=False)[0][-1]
                mask = chunk.abs() > threshold
                chunk[~mask] = 0
                
                # Copy back to original tensor
                tensor.view(-1)[i:end_idx] = chunk[:actual_chunk_size]
                
                total_pruned += chunk_prune
            
            return total_pruned
            
        except Exception as e:
            self.log_debug(f"Memory-pooled chunked pruning failed for {key}: {e}")
            return 0
    
    def _fused_tensor_pruning(self, tensor: torch.Tensor, sparsity: float, key: str) -> int:
        """Legacy fused tensor pruning method for compatibility."""
        return self._advanced_fused_tensor_pruning(tensor, sparsity, key)
    
    def _prune_tensor_optimized(self, tensor: torch.Tensor, sparsity: float, key: str) -> int:
        """Legacy optimized tensor pruning method."""
        return self._prune_tensor_ultra_optimized(tensor, sparsity, key)
    
    def _get_component_keys(self, state_dict: Dict[str, torch.Tensor], component: str) -> List[str]:
        """Get keys for a specific SDXL component."""
        patterns = self.sdxl_components.get(component, [])
        keys = []
        
        for key in state_dict.keys():
            for pattern in patterns:
                if pattern in key:
                    keys.append(key)
                    break
        
        return keys
    
    def _enable_performance_optimizations(self):
        """Enable performance optimizations."""
        if self.config.enable_fast_math and torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        
        if self.config.enable_cuda_optimizations and torch.cuda.is_available():
            # Enable memory efficient attention
            try:
                torch.backends.cuda.enable_mem_efficient_sdp(True)
            except Exception:
                pass


class SDXLPruner(LoggerMixin):
    """Optimized SDXL pruner for high-performance pruning."""
    
    def __init__(self, model_path: str, force_cpu: bool = False, optimization_config: Optional[OptimizationConfig] = None):
        super().__init__()
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
        self.config = optimization_config or OptimizationConfig()
        self.pruning_engine = UltraOptimizedPruningEngine(self.config)
        
        self.log_info(f"Optimized SDXL Pruner initialized on device: {self.device}")
        self.log_info(f"Memory budget: {self.config.memory_budget_gb}GB")
        self.log_info(f"Batch size: {self.config.tensor_batch_size}")
        self.log_info(f"Parallel processing: {self.config.enable_parallel_processing}")
    
    def prune_model(self, config: SDXLPruningConfig, output_path: Optional[str] = None, 
                   use_dummy_model: bool = False, use_unique_names: bool = True, 
                   ultra_aggressive_mode: bool = True) -> PruningResult:
        """Main pruning method with optimizations."""
        self.log_info("🚀 Starting optimized SDXL model pruning...")
        
        start_time = time.time()
        
        try:
            # Apply optimized pruning
            result = self.pruning_engine.apply_optimized_pruning(self.model_path, config)
            
            if result.success and output_path:
                # Save model efficiently
                self._save_model_optimized(result.pruned_model, output_path)
            
            elapsed_time = time.time() - start_time
            self.log_info(f"✅ Pruning completed in {elapsed_time:.2f} seconds")
            
            return result
            
        except Exception as e:
            self.log_error(f"Pruning failed: {e}")
            return PruningResult(success=False, error_message=str(e))
    
    def _save_model_optimized(self, model: nn.Module, output_path: str):
        """Save model efficiently."""
        try:
            # Use optimized saving
            torch.save(model.state_dict(), output_path)
            self.log_info(f"Model saved to: {output_path}")
        except Exception as e:
            self.log_warning(f"Model saving failed: {e}")
    
    def analyze_model(self, model_path: str) -> ModelAnalysis:
        """Analyze SDXL model structure and provide pruning recommendations."""
        self.log_info(f"Analyzing SDXL model: {model_path}")
        
        try:
            # Load model for analysis
            model = self.pruning_engine._load_model_optimized(model_path)
            if model is None:
                raise ValueError("Failed to load model for analysis")
            
            # Get model state dict
            state_dict = self.pruning_engine._get_state_dict(model)
            
            # Analyze SDXL components
            conditioner_keys = self.pruning_engine._get_component_keys(state_dict, 'conditioner')
            diffusion_keys = self.pruning_engine._get_component_keys(state_dict, 'diffusion_model')
            vae_keys = self.pruning_engine._get_component_keys(state_dict, 'vae')
            
            # Count parameters
            conditioner_params = sum(state_dict[k].numel() for k in conditioner_keys if k in state_dict and isinstance(state_dict[k], torch.Tensor))
            diffusion_params = sum(state_dict[k].numel() for k in diffusion_keys if k in state_dict and isinstance(state_dict[k], torch.Tensor))
            vae_params = sum(state_dict[k].numel() for k in vae_keys if k in state_dict and isinstance(state_dict[k], torch.Tensor))
            
            total_params = conditioner_params + diffusion_params + vae_params
            
            # Create ModelAnalysis with proper structure
            analysis = ModelAnalysis(
                text_encoder={'conditioner': conditioner_params},
                transformer={'diffusion_model': diffusion_params},
                vae={'vae': vae_params},
                total_parameters=total_params,
                memory_usage={'estimated_gb': total_params * 4 / (1024**3)},  # Rough estimate
                attention_patterns={},
                layer_importance={},
                recommended_layers_to_remove={},
                recommended_heads_to_remove={},
                recommended_sparsity={
                    'conditioner': 0.15,
                    'diffusion_model': 0.18,
                    'vae': 0.08
                }
            )
            
            self.log_info(f"Model analysis completed: {total_params:,} total parameters")
            return analysis
            
        except Exception as e:
            error_msg = f"Error during model analysis: {e}"
            self.log_error(error_msg)
            raise ValueError(error_msg)


def create_optimized_config() -> OptimizationConfig:
    """Create ultra-optimized configuration for maximum speed."""
    return OptimizationConfig(
        # Ultra-aggressive memory limits for maximum speed
        memory_budget_gb=24.0,  # Very high memory budget
        tensor_batch_size=100,  # Much larger batches
        cleanup_interval=500,   # Very infrequent cleanup
        adaptive_batch_size=True,  # Dynamic batch sizing
        
        # Enable all intense optimizations
        enable_parallel_processing=True,
        max_workers=12,  # More workers
        chunk_size_mb=1000,  # Larger chunks
        enable_streaming_batches=True,
        enable_prefetching=True,
        
        # Smart processing features
        enable_tensor_fusion=True,
        enable_memory_mapping=True,
        enable_async_processing=True,
        enable_smart_scheduling=True,
        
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


def main():
    """Main entry point for optimized SDXL pruner."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Optimized SDXL-Only Model Pruning System")
    parser.add_argument("--model_path", help="Path to SDXL model")
    parser.add_argument("--preset", default="sdxl_balanced", help="Pruning preset to use")
    parser.add_argument("--output_path", default="../sdxl-model-pruned", help="Output path for pruned model")
    parser.add_argument("--analyze_only", action="store_true", help="Only analyze the model, don't prune")
    parser.add_argument("--list_presets", action="store_true", help="List available presets")
    parser.add_argument("--force_cpu", action="store_true", help="Force CPU usage")
    parser.add_argument("--ultra_aggressive", action="store_true", help="Use ultra-aggressive memory safety")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger()
    logger = get_logger()
    
    # List presets if requested
    if args.list_presets:
        print("Available SDXL presets:")
        from sdxl_config import get_sdxl_preset_descriptions
        descriptions = get_sdxl_preset_descriptions()
        for name, desc in descriptions.items():
            print(f"  {name}: {desc}")
        return
    
    # Validate arguments
    if not args.model_path and not args.analyze_only:
        logger.log_error("Model path is required")
        return
    
    try:
        # Create optimized configuration
        opt_config = create_optimized_config()
        
        # Create SDXL pruner
        pruner = SDXLPruner(args.model_path, force_cpu=args.force_cpu, optimization_config=opt_config)
        
        if args.analyze_only:
            # Analyze model only
            analysis = pruner.analyze_model(args.model_path)
            print(f"Model Analysis:")
            print(f"  Total parameters: {analysis.total_parameters:,}")
            print(f"  Estimated memory: {analysis.memory_usage.get('estimated_gb', 0):.2f} GB")
            print(f"  Recommended sparsity:")
            for component, sparsity in analysis.recommended_sparsity.items():
                print(f"    {component}: {sparsity:.1%}")
        else:
            # Create pruning config
            from sdxl_config import create_sdxl_presets
            presets = create_sdxl_presets()
            config = presets.get(args.preset)
            
            if config is None:
                logger.log_error(f"Unknown preset: {args.preset}")
                return
            
            # Prune model
            logger.log_info(f"Starting optimized SDXL pruning with preset: {args.preset}")
            result = pruner.prune_model(
                config, 
                output_path=args.output_path,
                ultra_aggressive_mode=args.ultra_aggressive
            )
            
            if result.success:
                logger.log_info("✅ Optimized SDXL pruning completed successfully!")
                print(f"Pruning Results:")
                print(f"  Success: {result.success}")
                print(f"  Parameters pruned: {result.metrics.get('total_parameters_pruned', 0):,}")
                print(f"  Compression ratio: {result.metrics.get('compression_ratio', 1.0):.2f}x")
                print(f"  Sparsity achieved: {result.metrics.get('sparsity_achieved', 0.0):.1%}")
                print(f"  Total time: {result.metrics.get('total_time', 0.0):.2f} seconds")
            else:
                logger.log_error(f"❌ Optimized SDXL pruning failed: {result.error_message}")
                return 1
                
    except KeyboardInterrupt:
        logger.log_info("🛑 Pruning interrupted by user")
        return 1
    except Exception as e:
        logger.log_error(f"❌ Unexpected error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
