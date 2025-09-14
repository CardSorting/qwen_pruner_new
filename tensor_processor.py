#!/usr/bin/env python3
"""
Advanced Tensor Processing Module
================================

Optimized tensor processing with vectorized operations, memory pooling,
and adaptive chunking for maximum performance.
"""

import torch
import time
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from logger import LoggerMixin


@dataclass
class TensorProcessingConfig:
    """Configuration for tensor processing optimizations."""
    enable_vectorized_operations: bool = True
    enable_tensor_compression: bool = True
    enable_adaptive_chunking: bool = True
    enable_memory_pooling: bool = True
    enable_cuda_optimizations: bool = True
    
    # Aggressive chunking settings
    enable_aggressive_chunking: bool = True
    enable_dynamic_chunk_sizing: bool = True
    enable_parallel_chunk_processing: bool = True
    enable_chunk_prefetching: bool = True
    
    # Chunk size limits (more aggressive)
    max_chunk_size: int = 5000000  # 5M parameters (increased from 2M)
    min_chunk_size: int = 50000    # 50K parameters (reduced from 100K)
    ultra_small_chunk_size: int = 10000  # 10K for very small tensors
    memory_pool_size: int = 20     # More pre-allocated chunks
    
    # Aggressive scaling factors
    memory_pressure_chunk_reduction: float = 0.3  # Reduce chunks by 70% under pressure
    high_memory_chunk_boost: float = 2.0  # Double chunk size with high memory
    parallel_chunk_workers: int = 4  # Workers for parallel chunk processing


class TensorProcessor(LoggerMixin):
    """Advanced tensor processor with optimized operations."""
    
    def __init__(self, config: TensorProcessingConfig):
        super().__init__()
        self.config = config
        self.memory_pool = {}
        self.processing_stats = {
            'tensors_processed': 0,
            'total_parameters_processed': 0,
            'avg_processing_time': 0.0,
            'memory_efficiency': 0.0,
            'chunk_utilization': 0.0
        }
        
        # Initialize memory pools if enabled
        if self.config.enable_memory_pooling:
            self._initialize_memory_pools()
    
    def _initialize_memory_pools(self):
        """Initialize memory pools for different tensor sizes with aggressive chunking."""
        if not torch.cuda.is_available():
            return
        
        # Create pools for aggressive chunk sizes
        pool_sizes = [
            self.config.ultra_small_chunk_size,  # 10K
            self.config.min_chunk_size,          # 50K
            self.config.min_chunk_size * 2,      # 100K
            self.config.min_chunk_size * 5,      # 250K
            self.config.min_chunk_size * 10,     # 500K
            self.config.min_chunk_size * 20,     # 1M
            self.config.min_chunk_size * 50,     # 2.5M
            self.config.max_chunk_size           # 5M
        ]
        
        for size in pool_sizes:
            pool_key = f"pool_{size}"
            self.memory_pool[pool_key] = []
            
            # Pre-allocate more chunks for aggressive processing
            pool_size = self.config.memory_pool_size
            for _ in range(pool_size):
                chunk = torch.zeros(size, dtype=torch.float32, device='cuda')
                self.memory_pool[pool_key].append(chunk)
        
        self.log_info(f"Initialized aggressive memory pools for sizes: {pool_sizes}")
        self.log_info(f"Total pre-allocated chunks: {sum(len(pool) for pool in self.memory_pool.values())}")
    
    def process_tensor_batch(self, tensor_batch: List[Tuple[str, torch.Tensor]], 
                           sparsity: float) -> Tuple[int, int]:
        """Process a batch of tensors with optimized operations."""
        batch_start_time = time.time()
        total_pruned = 0
        total_original = 0
        
        for key, tensor in tensor_batch:
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0:
                original_count = tensor.numel()
                pruned_count = self.prune_tensor_optimized(tensor, sparsity, key)
                
                total_pruned += pruned_count
                total_original += original_count
        
        # Update statistics
        processing_time = time.time() - batch_start_time
        self._update_processing_stats(len(tensor_batch), total_original, processing_time)
        
        return total_pruned, total_original
    
    def prune_tensor_optimized(self, tensor: torch.Tensor, sparsity: float, key: str) -> int:
        """Optimized tensor pruning with adaptive strategies."""
        try:
            if sparsity <= 0:
                return 0
            
            original_count = tensor.numel()
            num_prune = int(original_count * sparsity)
            
            if num_prune <= 0:
                return 0
            
            # Choose processing strategy based on tensor size with aggressive chunking
            if original_count > self.config.max_chunk_size:  # > 5M parameters
                return self._process_ultra_large_tensor(tensor, sparsity, num_prune, key)
            elif original_count > 1000000:  # > 1M parameters
                return self._process_large_tensor(tensor, sparsity, num_prune, key)
            elif original_count > 100000:  # > 100K parameters
                return self._process_medium_tensor(tensor, sparsity, num_prune, key)
            elif original_count > self.config.ultra_small_chunk_size:  # > 10K parameters
                return self._process_small_tensor(tensor, sparsity, num_prune, key)
            else:
                return self._process_tiny_tensor(tensor, sparsity, num_prune, key)
                
        except Exception as e:
            self.log_debug(f"Tensor pruning failed for {key}: {e}")
            return 0
    
    def _process_ultra_large_tensor(self, tensor: torch.Tensor, sparsity: float, 
                                   num_prune: int, key: str) -> int:
        """Process ultra-large tensors with aggressive parallel chunking."""
        if self.config.enable_aggressive_chunking and self.config.enable_parallel_chunk_processing:
            return self._aggressive_parallel_chunked_pruning(tensor, sparsity, num_prune, key)
        elif self.config.enable_adaptive_chunking:
            return self._adaptive_chunked_pruning(tensor, sparsity, num_prune, key)
        else:
            return self._standard_chunked_pruning(tensor, sparsity, num_prune, key)
    
    def _process_large_tensor(self, tensor: torch.Tensor, sparsity: float, 
                            num_prune: int, key: str) -> int:
        """Process large tensors with aggressive chunked operations."""
        if self.config.enable_aggressive_chunking:
            return self._aggressive_chunked_pruning(tensor, sparsity, num_prune, key)
        elif self.config.enable_adaptive_chunking:
            return self._adaptive_chunked_pruning(tensor, sparsity, num_prune, key)
        else:
            return self._standard_chunked_pruning(tensor, sparsity, num_prune, key)
    
    def _process_medium_tensor(self, tensor: torch.Tensor, sparsity: float, 
                             num_prune: int, key: str) -> int:
        """Process medium tensors with vectorized operations."""
        if self.config.enable_vectorized_operations:
            return self._vectorized_pruning(tensor, sparsity, num_prune, key)
        else:
            return self._standard_pruning(tensor, sparsity, num_prune, key)
    
    def _process_small_tensor(self, tensor: torch.Tensor, sparsity: float, 
                            num_prune: int, key: str) -> int:
        """Process small tensors with standard operations."""
        return self._standard_pruning(tensor, sparsity, num_prune, key)
    
    def _process_tiny_tensor(self, tensor: torch.Tensor, sparsity: float, 
                           num_prune: int, key: str) -> int:
        """Process tiny tensors with ultra-fast operations."""
        # For very small tensors, use direct processing without chunking
        flat_tensor = tensor.view(-1)
        abs_values = torch.abs(flat_tensor)
        threshold = torch.topk(abs_values, num_prune, largest=False)[0][-1]
        mask = abs_values > threshold
        flat_tensor[~mask] = 0
        return num_prune
    
    def _adaptive_chunked_pruning(self, tensor: torch.Tensor, sparsity: float, 
                                 num_prune: int, key: str) -> int:
        """Adaptive chunked pruning with memory pooling."""
        original_count = tensor.numel()
        flat_tensor = tensor.view(-1)
        
        # Calculate optimal chunk size based on tensor characteristics
        optimal_chunk_size = self._calculate_optimal_chunk_size(original_count)
        
        total_pruned = 0
        
        for i in range(0, original_count, optimal_chunk_size):
            end_idx = min(i + optimal_chunk_size, original_count)
            chunk_size = end_idx - i
            
            # Use memory pool if available
            if self.config.enable_memory_pooling:
                chunk = self._get_pooled_chunk(chunk_size)
                if chunk is not None:
                    chunk[:chunk_size] = flat_tensor[i:end_idx]
                    chunk_pruned = self._prune_chunk(chunk[:chunk_size], sparsity, num_prune - total_pruned)
                    flat_tensor[i:end_idx] = chunk[:chunk_size]
                    self._return_pooled_chunk(chunk)
                else:
                    # Fallback to direct processing
                    chunk = flat_tensor[i:end_idx]
                    chunk_pruned = self._prune_chunk(chunk, sparsity, num_prune - total_pruned)
            else:
                # Direct processing without pooling
                chunk = flat_tensor[i:end_idx]
                chunk_pruned = self._prune_chunk(chunk, sparsity, num_prune - total_pruned)
            
            total_pruned += chunk_pruned
            
            if total_pruned >= num_prune:
                break
        
        return total_pruned
    
    def _vectorized_pruning(self, tensor: torch.Tensor, sparsity: float, 
                           num_prune: int, key: str) -> int:
        """Vectorized pruning for medium tensors."""
        flat_tensor = tensor.view(-1)
        
        # Use most efficient threshold calculation
        if self.config.enable_cuda_optimizations and torch.cuda.is_available():
            # CUDA-optimized operations
            abs_values = torch.abs(flat_tensor)
            threshold = torch.topk(abs_values, num_prune, largest=False)[0][-1]
            mask = abs_values > threshold
            flat_tensor[~mask] = 0
        else:
            # CPU vectorized operations
            abs_values = torch.abs(flat_tensor)
            threshold = torch.topk(abs_values, num_prune, largest=False)[0][-1]
            mask = abs_values > threshold
            flat_tensor[~mask] = 0
        
        return num_prune
    
    def _standard_pruning(self, tensor: torch.Tensor, sparsity: float, 
                         num_prune: int, key: str) -> int:
        """Standard pruning for small tensors."""
        flat_tensor = tensor.view(-1)
        
        # Simple threshold-based pruning
        abs_values = torch.abs(flat_tensor)
        threshold = torch.topk(abs_values, num_prune, largest=False)[0][-1]
        mask = abs_values > threshold
        flat_tensor[~mask] = 0
        
        return num_prune
    
    def _standard_chunked_pruning(self, tensor: torch.Tensor, sparsity: float, 
                                 num_prune: int, key: str) -> int:
        """Standard chunked pruning without memory pooling."""
        original_count = tensor.numel()
        flat_tensor = tensor.view(-1)
        chunk_size = min(self.config.max_chunk_size, original_count // 10)
        
        total_pruned = 0
        
        for i in range(0, original_count, chunk_size):
            end_idx = min(i + chunk_size, original_count)
            chunk = flat_tensor[i:end_idx]
            
            chunk_pruned = self._prune_chunk(chunk, sparsity, num_prune - total_pruned)
            total_pruned += chunk_pruned
            
            if total_pruned >= num_prune:
                break
        
        return total_pruned
    
    def _prune_chunk(self, chunk: torch.Tensor, sparsity: float, max_prune: int) -> int:
        """Prune a single chunk of tensor data."""
        chunk_size = len(chunk)
        chunk_prune = min(max_prune, int(chunk_size * sparsity))
        
        if chunk_prune <= 0:
            return 0
        
        # Use topk for precise pruning
        threshold = torch.topk(chunk.abs(), chunk_prune, largest=False)[0][-1]
        mask = chunk.abs() > threshold
        chunk[~mask] = 0
        
        return chunk_prune
    
    def _prune_chunk_aggressive(self, chunk: torch.Tensor, sparsity: float, max_prune: int) -> int:
        """Aggressive chunk pruning with optimized operations."""
        chunk_size = len(chunk)
        chunk_prune = min(max_prune, int(chunk_size * sparsity))
        
        if chunk_prune <= 0:
            return 0
        
        # Use more efficient operations for aggressive pruning
        if self.config.enable_cuda_optimizations and torch.cuda.is_available():
            # CUDA-optimized aggressive pruning
            abs_values = torch.abs(chunk)
            threshold = torch.topk(abs_values, chunk_prune, largest=False)[0][-1]
            mask = abs_values > threshold
            chunk[~mask] = 0
        else:
            # CPU aggressive pruning
            abs_values = torch.abs(chunk)
            threshold = torch.topk(abs_values, chunk_prune, largest=False)[0][-1]
            mask = abs_values > threshold
            chunk[~mask] = 0
        
        return chunk_prune
    
    def _aggressive_chunked_pruning(self, tensor: torch.Tensor, sparsity: float, 
                                   num_prune: int, key: str) -> int:
        """Aggressive chunked pruning with dynamic sizing and memory pressure adaptation."""
        original_count = tensor.numel()
        flat_tensor = tensor.view(-1)
        
        # Calculate ultra-aggressive chunk size
        chunk_size = self._calculate_aggressive_chunk_size(original_count)
        
        total_pruned = 0
        
        for i in range(0, original_count, chunk_size):
            end_idx = min(i + chunk_size, original_count)
            chunk_size_actual = end_idx - i
            
            # Use memory pool if available
            if self.config.enable_memory_pooling:
                chunk = self._get_pooled_chunk(chunk_size_actual)
                if chunk is not None:
                    chunk[:chunk_size_actual] = flat_tensor[i:end_idx]
                    chunk_pruned = self._prune_chunk_aggressive(chunk[:chunk_size_actual], sparsity, num_prune - total_pruned)
                    flat_tensor[i:end_idx] = chunk[:chunk_size_actual]
                    self._return_pooled_chunk(chunk)
                else:
                    # Fallback to direct processing
                    chunk = flat_tensor[i:end_idx]
                    chunk_pruned = self._prune_chunk_aggressive(chunk, sparsity, num_prune - total_pruned)
            else:
                # Direct processing without pooling
                chunk = flat_tensor[i:end_idx]
                chunk_pruned = self._prune_chunk_aggressive(chunk, sparsity, num_prune - total_pruned)
            
            total_pruned += chunk_pruned
            
            if total_pruned >= num_prune:
                break
        
        return total_pruned
    
    def _aggressive_parallel_chunked_pruning(self, tensor: torch.Tensor, sparsity: float, 
                                           num_prune: int, key: str) -> int:
        """Ultra-aggressive parallel chunked pruning for very large tensors."""
        original_count = tensor.numel()
        flat_tensor = tensor.view(-1)
        
        # Calculate optimal chunk size for parallel processing
        chunk_size = self._calculate_parallel_chunk_size(original_count)
        
        # Create chunks for parallel processing
        chunks = []
        chunk_indices = []
        
        for i in range(0, original_count, chunk_size):
            end_idx = min(i + chunk_size, original_count)
            chunk = flat_tensor[i:end_idx].clone()  # Clone for parallel safety
            chunks.append(chunk)
            chunk_indices.append((i, end_idx))
        
        # Process chunks in parallel if enabled
        if self.config.enable_parallel_chunk_processing and len(chunks) > 1:
            total_pruned = self._process_chunks_parallel(chunks, sparsity, num_prune, flat_tensor, chunk_indices)
        else:
            # Fallback to sequential processing
            total_pruned = 0
            for i, chunk in enumerate(chunks):
                start_idx, end_idx = chunk_indices[i]
                chunk_pruned = self._prune_chunk_aggressive(chunk, sparsity, num_prune - total_pruned)
                flat_tensor[start_idx:end_idx] = chunk
                total_pruned += chunk_pruned
                
                if total_pruned >= num_prune:
                    break
        
        return total_pruned
    
    def _process_chunks_parallel(self, chunks: List[torch.Tensor], sparsity: float, 
                                num_prune: int, flat_tensor: torch.Tensor, 
                                chunk_indices: List[Tuple[int, int]]) -> int:
        """Process chunks in parallel using thread pool."""
        from concurrent.futures import ThreadPoolExecutor
        
        total_pruned = 0
        remaining_prune = num_prune
        
        # Process chunks in batches to avoid overwhelming the system
        batch_size = self.config.parallel_chunk_workers
        
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i + batch_size]
            batch_indices = chunk_indices[i:i + batch_size]
            
            with ThreadPoolExecutor(max_workers=min(batch_size, self.config.parallel_chunk_workers)) as executor:
                # Submit chunk processing tasks
                future_to_chunk = {}
                for j, chunk in enumerate(batch_chunks):
                    chunk_prune = min(remaining_prune, int(chunk.numel() * sparsity))
                    future = executor.submit(self._prune_chunk_aggressive, chunk, sparsity, chunk_prune)
                    future_to_chunk[future] = (j, chunk, batch_indices[j])
                
                # Collect results
                for future in future_to_chunk:
                    j, chunk, (start_idx, end_idx) = future_to_chunk[future]
                    try:
                        chunk_pruned = future.result()
                        flat_tensor[start_idx:end_idx] = chunk
                        total_pruned += chunk_pruned
                        remaining_prune -= chunk_pruned
                    except Exception as e:
                        self.log_debug(f"Parallel chunk processing failed: {e}")
            
            if remaining_prune <= 0:
                break
        
        return total_pruned
    
    def _calculate_aggressive_chunk_size(self, tensor_size: int) -> int:
        """Calculate aggressive chunk size based on tensor characteristics and memory pressure."""
        # Base aggressive chunk size
        base_size = min(self.config.max_chunk_size, tensor_size // 3)  # More aggressive than 5
        
        # Adjust based on available memory
        if torch.cuda.is_available():
            try:
                allocated = torch.cuda.memory_allocated(0)
                total = torch.cuda.get_device_properties(0).total_memory
                memory_ratio = allocated / total
                
                # More aggressive scaling based on memory
                if memory_ratio > 0.9:  # Very high memory pressure
                    base_size = int(base_size * self.config.memory_pressure_chunk_reduction)
                elif memory_ratio > 0.7:  # High memory pressure
                    base_size = int(base_size * 0.5)
                elif memory_ratio < 0.3:  # Low memory usage
                    base_size = int(base_size * self.config.high_memory_chunk_boost)
            except Exception:
                pass
        
        return max(self.config.min_chunk_size, base_size)
    
    def _calculate_parallel_chunk_size(self, tensor_size: int) -> int:
        """Calculate optimal chunk size for parallel processing."""
        # For parallel processing, use smaller chunks to maximize parallelism
        base_size = min(self.config.max_chunk_size // 2, tensor_size // 10)
        
        # Adjust based on number of workers
        worker_factor = max(1, self.config.parallel_chunk_workers)
        parallel_size = base_size // worker_factor
        
        return max(self.config.min_chunk_size, parallel_size)
    
    def _calculate_optimal_chunk_size(self, tensor_size: int) -> int:
        """Calculate optimal chunk size based on tensor characteristics."""
        # Base chunk size
        base_size = min(self.config.max_chunk_size, tensor_size // 5)
        
        # Adjust based on available memory
        if torch.cuda.is_available():
            try:
                allocated = torch.cuda.memory_allocated(0)
                total = torch.cuda.get_device_properties(0).total_memory
                memory_ratio = allocated / total
                
                # Reduce chunk size if memory is tight
                if memory_ratio > 0.8:
                    base_size = int(base_size * 0.5)
                elif memory_ratio > 0.6:
                    base_size = int(base_size * 0.7)
            except Exception:
                pass
        
        return max(self.config.min_chunk_size, base_size)
    
    def _get_pooled_chunk(self, size: int) -> Optional[torch.Tensor]:
        """Get a chunk from the memory pool."""
        if not self.config.enable_memory_pooling:
            return None
        
        # Find appropriate pool
        for pool_size in sorted(self.memory_pool.keys(), key=lambda x: int(x.split('_')[1])):
            if int(pool_size.split('_')[1]) >= size:
                pool = self.memory_pool[pool_size]
                if pool:
                    return pool.pop()
        
        return None
    
    def _return_pooled_chunk(self, chunk: torch.Tensor):
        """Return a chunk to the memory pool."""
        if not self.config.enable_memory_pooling:
            return
        
        size = chunk.numel()
        pool_key = f"pool_{size}"
        
        if pool_key in self.memory_pool:
            pool = self.memory_pool[pool_key]
            if len(pool) < self.config.memory_pool_size:
                pool.append(chunk)
    
    def _update_processing_stats(self, batch_size: int, total_params: int, processing_time: float):
        """Update processing statistics."""
        self.processing_stats['tensors_processed'] += batch_size
        self.processing_stats['total_parameters_processed'] += total_params
        
        # Update average processing time
        current_avg = self.processing_stats['avg_processing_time']
        total_processed = self.processing_stats['tensors_processed']
        new_avg = (current_avg * (total_processed - batch_size) + processing_time) / total_processed
        self.processing_stats['avg_processing_time'] = new_avg
        
        # Calculate memory efficiency
        if processing_time > 0:
            self.processing_stats['memory_efficiency'] = total_params / (processing_time * 1024**2)  # params per MB/s
    
    def get_processing_stats(self) -> Dict:
        """Get current processing statistics."""
        return self.processing_stats.copy()
    
    def reset_stats(self):
        """Reset processing statistics."""
        self.processing_stats = {
            'tensors_processed': 0,
            'total_parameters_processed': 0,
            'avg_processing_time': 0.0,
            'memory_efficiency': 0.0,
            'chunk_utilization': 0.0
        }
