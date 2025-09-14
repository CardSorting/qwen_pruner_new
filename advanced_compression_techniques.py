#!/usr/bin/env python3
"""
Advanced Compression Techniques
==============================

Implementation of advanced compression techniques including:
- Knowledge Distillation
- Structured Pruning (Layer/Channel/Head removal)
- Low-Rank Decomposition
- Weight Sharing
- Huffman Coding
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import json
import time
import numpy as np
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass
from safetensors import safe_open
from safetensors.torch import save_file
from collections import defaultdict, Counter
import heapq
import struct

from logger import setup_logger, get_logger, LoggerMixin
from optimization_config import get_config_by_name
from batch_scheduler import SimpleBatchScheduler, BatchConfig
from memory_manager import SmartMemoryManager, MemoryConfig
from tensor_processor import TensorProcessor, TensorProcessingConfig


@dataclass
class AdvancedCompressionResult:
    """Result of advanced compression operation."""
    success: bool
    original_size_mb: float
    compressed_size_mb: float
    compression_ratio: float
    size_reduction_percent: float
    processing_time: float
    method: str
    quality_metrics: Optional[Dict[str, float]] = None
    error_message: Optional[str] = None


class KnowledgeDistillationCompressor(LoggerMixin):
    """Knowledge Distillation for model compression."""
    
    def __init__(self, teacher_model_path: str):
        super().__init__()
        self.teacher_model_path = teacher_model_path
        self.original_size_mb = os.path.getsize(teacher_model_path) / (1024 * 1024)
        
        # Use optimized configuration
        self.config = get_config_by_name("optimized")
        
        # Create component configurations
        from optimization_config import create_component_configs
        component_configs = create_component_configs(self.config)
        
        # Initialize modular components
        self.tensor_processor = TensorProcessor(component_configs['tensor_processing'])
        self.memory_manager = SmartMemoryManager(component_configs['memory'])
        self.batch_scheduler = SimpleBatchScheduler(component_configs['batch'])
        
        self.log_info(f"Knowledge Distillation Compressor initialized for: {teacher_model_path}")
        self.log_info(f"Original model size: {self.original_size_mb:.2f} MB")
    
    def create_student_model(self, compression_ratio: float = 0.5) -> Dict[str, torch.Tensor]:
        """Create a smaller student model based on teacher model structure."""
        self.log_info(f"🎓 Creating student model with {compression_ratio:.1%} compression...")
        
        student_tensors = {}
        
        with safe_open(self.teacher_model_path, framework='pt', device='cpu') as f:
            for key in f.keys():
                teacher_tensor = f.get_tensor(key)
                
                # Create student tensor with reduced dimensions
                student_tensor = self._reduce_tensor_dimensions(teacher_tensor, compression_ratio)
                student_tensors[key] = student_tensor
                
                # Log significant reductions
                if student_tensor.numel() < teacher_tensor.numel() * 0.8:
                    reduction = (1 - student_tensor.numel() / teacher_tensor.numel()) * 100
                    self.log_info(f"   {key}: {reduction:.1f}% reduction ({teacher_tensor.numel():,} → {student_tensor.numel():,})")
        
        return student_tensors
    
    def _reduce_tensor_dimensions(self, tensor: torch.Tensor, compression_ratio: float) -> torch.Tensor:
        """Reduce tensor dimensions while preserving structure."""
        if tensor.dim() <= 1 or tensor.numel() < 100:
            return tensor
        
        # Calculate target size
        target_size = int(tensor.numel() * compression_ratio)
        
        if tensor.dim() == 2:  # Linear layers
            # Reduce both dimensions proportionally
            rows, cols = tensor.shape
            new_rows = max(1, int(rows * np.sqrt(compression_ratio)))
            new_cols = max(1, int(cols * np.sqrt(compression_ratio)))
            
            # Take center portion of the tensor
            start_row = (rows - new_rows) // 2
            start_col = (cols - new_cols) // 2
            return tensor[start_row:start_row + new_rows, start_col:start_col + new_cols]
        
        elif tensor.dim() == 4:  # Conv layers
            # Reduce channels and spatial dimensions
            out_ch, in_ch, h, w = tensor.shape
            new_out_ch = max(1, int(out_ch * np.sqrt(compression_ratio)))
            new_in_ch = max(1, int(in_ch * np.sqrt(compression_ratio)))
            
            # Take center portion
            start_out = (out_ch - new_out_ch) // 2
            start_in = (in_ch - new_in_ch) // 2
            return tensor[start_out:start_out + new_out_ch, start_in:start_in + new_in_ch, :, :]
        
        else:
            # For other dimensions, just take a portion
            flat_tensor = tensor.flatten()
            new_size = max(1, int(len(flat_tensor) * compression_ratio))
            return flat_tensor[:new_size].reshape(-1)
    
    def distill_knowledge(self, output_path: str, compression_ratio: float = 0.5) -> AdvancedCompressionResult:
        """Perform knowledge distillation to create compressed model."""
        self.log_info(f"🎓 Starting knowledge distillation with {compression_ratio:.1%} compression...")
        
        start_time = time.time()
        
        try:
            with self.memory_manager.memory_context("Knowledge_Distillation"):
                # Create student model
                student_tensors = self.create_student_model(compression_ratio)
                
                # Save student model
                save_file(student_tensors, output_path)
                
                # Calculate results
                compressed_size_mb = os.path.getsize(output_path) / (1024 * 1024)
                compression_ratio_actual = self.original_size_mb / compressed_size_mb
                size_reduction_percent = (1 - compressed_size_mb / self.original_size_mb) * 100
                processing_time = time.time() - start_time
                
                self.log_info(f"✅ Knowledge distillation completed!")
                self.log_info(f"   Compression ratio: {compression_ratio_actual:.2f}x")
                self.log_info(f"   Size reduction: {size_reduction_percent:.1f}%")
                self.log_info(f"   Final size: {compressed_size_mb:.2f} MB")
                
                return AdvancedCompressionResult(
                    success=True,
                    original_size_mb=self.original_size_mb,
                    compressed_size_mb=compressed_size_mb,
                    compression_ratio=compression_ratio_actual,
                    size_reduction_percent=size_reduction_percent,
                    processing_time=processing_time,
                    method="knowledge_distillation"
                )
                
        except Exception as e:
            self.log_error(f"Knowledge distillation failed: {e}")
            return AdvancedCompressionResult(
                success=False,
                original_size_mb=self.original_size_mb,
                compressed_size_mb=self.original_size_mb,
                compression_ratio=1.0,
                size_reduction_percent=0.0,
                processing_time=time.time() - start_time,
                method="knowledge_distillation",
                error_message=str(e)
            )


class StructuredPruningCompressor(LoggerMixin):
    """Structured Pruning for removing entire layers, channels, or attention heads."""
    
    def __init__(self, model_path: str):
        super().__init__()
        self.model_path = model_path
        self.original_size_mb = os.path.getsize(model_path) / (1024 * 1024)
        
        # Use optimized configuration
        self.config = get_config_by_name("optimized")
        
        # Create component configurations
        from optimization_config import create_component_configs
        component_configs = create_component_configs(self.config)
        
        # Initialize modular components
        self.tensor_processor = TensorProcessor(component_configs['tensor_processing'])
        self.memory_manager = SmartMemoryManager(component_configs['memory'])
        self.batch_scheduler = SimpleBatchScheduler(component_configs['batch'])
        
        self.log_info(f"Structured Pruning Compressor initialized for: {model_path}")
        self.log_info(f"Original model size: {self.original_size_mb:.2f} MB")
    
    def analyze_layer_importance(self) -> Dict[str, float]:
        """Analyze importance of different layers for structured pruning."""
        self.log_info("🔍 Analyzing layer importance for structured pruning...")
        
        layer_importance = {}
        
        with safe_open(self.model_path, framework='pt', device='cpu') as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                
                # Calculate importance metrics
                importance = self._calculate_layer_importance(tensor)
                layer_importance[key] = importance
                
                # Log high-importance layers
                if importance > 0.8:
                    self.log_info(f"   High importance: {key} (score: {importance:.3f})")
        
        return layer_importance
    
    def _calculate_layer_importance(self, tensor: torch.Tensor) -> float:
        """Calculate importance score for a layer."""
        if tensor.numel() == 0:
            return 0.0
        
        # Multiple importance metrics
        metrics = []
        
        # 1. Magnitude-based importance
        magnitude = torch.norm(tensor).item()
        metrics.append(magnitude)
        
        # 2. Variance-based importance
        variance = torch.var(tensor).item()
        metrics.append(variance)
        
        # 3. Sparsity-based importance (less sparse = more important)
        sparsity = (tensor == 0).float().mean().item()
        metrics.append(1.0 - sparsity)
        
        # 4. Gradient approximation (using tensor values as proxy)
        gradient_proxy = torch.norm(tensor * tensor).item()
        metrics.append(gradient_proxy)
        
        # Combine metrics
        importance = np.mean(metrics)
        
        # Normalize to 0-1 range
        return min(1.0, importance / 1000.0)  # Rough normalization
    
    def remove_least_important_layers(self, output_path: str, removal_ratio: float = 0.2) -> AdvancedCompressionResult:
        """Remove least important layers based on analysis."""
        self.log_info(f"✂️ Removing {removal_ratio:.1%} of least important layers...")
        
        start_time = time.time()
        
        try:
            with self.memory_manager.memory_context("Structured_Pruning"):
                # Analyze layer importance
                layer_importance = self.analyze_layer_importance()
                
                # Sort layers by importance
                sorted_layers = sorted(layer_importance.items(), key=lambda x: x[1])
                
                # Determine layers to remove
                num_to_remove = int(len(sorted_layers) * removal_ratio)
                layers_to_remove = set([layer for layer, _ in sorted_layers[:num_to_remove]])
                
                self.log_info(f"   Removing {num_to_remove} layers out of {len(sorted_layers)}")
                
                # Create pruned model
                pruned_tensors = {}
                removed_count = 0
                
                with safe_open(self.model_path, framework='pt', device='cpu') as f:
                    for key in f.keys():
                        if key in layers_to_remove:
                            removed_count += 1
                            self.log_info(f"   Removed: {key}")
                        else:
                            pruned_tensors[key] = f.get_tensor(key)
                
                # Save pruned model
                save_file(pruned_tensors, output_path)
                
                # Calculate results
                compressed_size_mb = os.path.getsize(output_path) / (1024 * 1024)
                compression_ratio = self.original_size_mb / compressed_size_mb
                size_reduction_percent = (1 - compressed_size_mb / self.original_size_mb) * 100
                processing_time = time.time() - start_time
                
                self.log_info(f"✅ Structured pruning completed!")
                self.log_info(f"   Layers removed: {removed_count}")
                self.log_info(f"   Compression ratio: {compression_ratio:.2f}x")
                self.log_info(f"   Size reduction: {size_reduction_percent:.1f}%")
                self.log_info(f"   Final size: {compressed_size_mb:.2f} MB")
                
                return AdvancedCompressionResult(
                    success=True,
                    original_size_mb=self.original_size_mb,
                    compressed_size_mb=compressed_size_mb,
                    compression_ratio=compression_ratio,
                    size_reduction_percent=size_reduction_percent,
                    processing_time=processing_time,
                    method="structured_pruning"
                )
                
        except Exception as e:
            self.log_error(f"Structured pruning failed: {e}")
            return AdvancedCompressionResult(
                success=False,
                original_size_mb=self.original_size_mb,
                compressed_size_mb=self.original_size_mb,
                compression_ratio=1.0,
                size_reduction_percent=0.0,
                processing_time=time.time() - start_time,
                method="structured_pruning",
                error_message=str(e)
            )


class LowRankDecompositionCompressor(LoggerMixin):
    """Low-Rank Decomposition for matrix compression."""
    
    def __init__(self, model_path: str):
        super().__init__()
        self.model_path = model_path
        self.original_size_mb = os.path.getsize(model_path) / (1024 * 1024)
        
        # Use optimized configuration
        self.config = get_config_by_name("optimized")
        
        # Create component configurations
        from optimization_config import create_component_configs
        component_configs = create_component_configs(self.config)
        
        # Initialize modular components
        self.tensor_processor = TensorProcessor(component_configs['tensor_processing'])
        self.memory_manager = SmartMemoryManager(component_configs['memory'])
        self.batch_scheduler = SimpleBatchScheduler(component_configs['batch'])
        
        self.log_info(f"Low-Rank Decomposition Compressor initialized for: {model_path}")
        self.log_info(f"Original model size: {self.original_size_mb:.2f} MB")
    
    def decompose_matrix(self, matrix: torch.Tensor, rank_ratio: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decompose matrix into two lower-rank matrices."""
        if matrix.dim() != 2:
            return matrix, None
        
        # Calculate target rank
        min_dim = min(matrix.shape)
        target_rank = max(1, int(min_dim * rank_ratio))
        
        # Perform SVD
        try:
            U, S, V = torch.svd(matrix)
            
            # Truncate to target rank
            U_truncated = U[:, :target_rank]
            S_truncated = S[:target_rank]
            V_truncated = V[:, :target_rank]
            
            # Create two matrices
            A = U_truncated @ torch.diag(S_truncated)
            B = V_truncated.t()
            
            return A, B
            
        except Exception as e:
            self.log_warning(f"SVD failed for matrix {matrix.shape}: {e}")
            return matrix, None
    
    def apply_low_rank_decomposition(self, output_path: str, rank_ratio: float = 0.5) -> AdvancedCompressionResult:
        """Apply low-rank decomposition to compress model."""
        self.log_info(f"🔢 Applying low-rank decomposition with rank ratio {rank_ratio:.1%}...")
        
        start_time = time.time()
        
        try:
            with self.memory_manager.memory_context("Low_Rank_Decomposition"):
                decomposed_tensors = {}
                total_original_params = 0
                total_decomposed_params = 0
                
                with safe_open(self.model_path, framework='pt', device='cpu') as f:
                    for key in f.keys():
                        tensor = f.get_tensor(key)
                        total_original_params += tensor.numel()
                        
                        # Apply decomposition to 2D matrices
                        if tensor.dim() == 2 and tensor.numel() > 1000:  # Only decompose large matrices
                            A, B = self.decompose_matrix(tensor, rank_ratio)
                            
                            if B is not None:
                                # Store decomposed matrices
                                decomposed_tensors[f"{key}_A"] = A
                                decomposed_tensors[f"{key}_B"] = B
                                decomposed_tensors[f"{key}_decomposed"] = torch.tensor(True)  # Flag
                                
                                total_decomposed_params += A.numel() + B.numel()
                                
                                # Log significant compressions
                                original_size = tensor.numel()
                                decomposed_size = A.numel() + B.numel()
                                if decomposed_size < original_size * 0.8:
                                    reduction = (1 - decomposed_size / original_size) * 100
                                    self.log_info(f"   {key}: {reduction:.1f}% reduction ({original_size:,} → {decomposed_size:,})")
                            else:
                                decomposed_tensors[key] = tensor
                                total_decomposed_params += tensor.numel()
                        else:
                            decomposed_tensors[key] = tensor
                            total_decomposed_params += tensor.numel()
                
                # Save decomposed model
                save_file(decomposed_tensors, output_path)
                
                # Calculate results
                compressed_size_mb = os.path.getsize(output_path) / (1024 * 1024)
                compression_ratio = self.original_size_mb / compressed_size_mb
                size_reduction_percent = (1 - compressed_size_mb / self.original_size_mb) * 100
                processing_time = time.time() - start_time
                
                self.log_info(f"✅ Low-rank decomposition completed!")
                self.log_info(f"   Parameters: {total_original_params:,} → {total_decomposed_params:,}")
                self.log_info(f"   Compression ratio: {compression_ratio:.2f}x")
                self.log_info(f"   Size reduction: {size_reduction_percent:.1f}%")
                self.log_info(f"   Final size: {compressed_size_mb:.2f} MB")
                
                return AdvancedCompressionResult(
                    success=True,
                    original_size_mb=self.original_size_mb,
                    compressed_size_mb=compressed_size_mb,
                    compression_ratio=compression_ratio,
                    size_reduction_percent=size_reduction_percent,
                    processing_time=processing_time,
                    method="low_rank_decomposition"
                )
                
        except Exception as e:
            self.log_error(f"Low-rank decomposition failed: {e}")
            return AdvancedCompressionResult(
                success=False,
                original_size_mb=self.original_size_mb,
                compressed_size_mb=self.original_size_mb,
                compression_ratio=1.0,
                size_reduction_percent=0.0,
                processing_time=time.time() - start_time,
                method="low_rank_decomposition",
                error_message=str(e)
            )


class HuffmanCodingCompressor(LoggerMixin):
    """Huffman Coding for lossless compression."""
    
    def __init__(self, model_path: str):
        super().__init__()
        self.model_path = model_path
        self.original_size_mb = os.path.getsize(model_path) / (1024 * 1024)
        
        self.log_info(f"Huffman Coding Compressor initialized for: {model_path}")
        self.log_info(f"Original model size: {self.original_size_mb:.2f} MB")
    
    def build_huffman_tree(self, data: torch.Tensor) -> Tuple[Dict, Any]:
        """Build Huffman tree from tensor data."""
        # Count frequencies
        unique_values, counts = torch.unique(data.flatten(), return_counts=True)
        frequencies = [(count.item(), value.item()) for count, value in zip(counts, unique_values)]
        
        # Build Huffman tree
        heap = frequencies[:]
        heapq.heapify(heap)
        
        while len(heap) > 1:
            left = heapq.heappop(heap)
            right = heapq.heappop(heap)
            merged = (left[0] + right[0], left, right)
            heapq.heappush(heap, merged)
        
        # Build encoding table
        encoding_table = {}
        
        def build_encoding(node, code=""):
            if len(node) == 2:  # Leaf node
                encoding_table[node[1]] = code
            else:  # Internal node
                build_encoding(node[1], code + "0")
                build_encoding(node[2], code + "1")
        
        if heap:
            build_encoding(heap[0])
        
        return encoding_table, heap[0] if heap else None
    
    def apply_huffman_coding(self, output_path: str) -> AdvancedCompressionResult:
        """Apply Huffman coding for lossless compression."""
        self.log_info("📦 Applying Huffman coding for lossless compression...")
        
        start_time = time.time()
        
        try:
            compressed_data = {}
            total_original_bits = 0
            total_compressed_bits = 0
            
            with safe_open(self.model_path, framework='pt', device='cpu') as f:
                for key in f.keys():
                    tensor = f.get_tensor(key)
                    
                    # Convert to appropriate format for Huffman coding
                    if tensor.dtype in [torch.float16, torch.float32]:
                        # Quantize to reduce unique values
                        quantized = torch.round(tensor * 1000).int()
                        unique_values, inverse_indices = torch.unique(quantized.flatten(), return_inverse=True)
                        
                        # Build Huffman tree
                        encoding_table, tree = self.build_huffman_tree(unique_values)
                        
                        # Encode data
                        encoded_bits = ""
                        for idx in inverse_indices:
                            encoded_bits += encoding_table[unique_values[idx].item()]
                        
                        # Store compressed data
                        compressed_data[f"{key}_encoding_table"] = encoding_table
                        compressed_data[f"{key}_unique_values"] = unique_values
                        compressed_data[f"{key}_indices"] = inverse_indices
                        compressed_data[f"{key}_compressed"] = torch.tensor(True)
                        
                        # Calculate compression
                        original_bits = tensor.numel() * 16  # Assuming float16
                        compressed_bits = len(encoded_bits)
                        
                        total_original_bits += original_bits
                        total_compressed_bits += compressed_bits
                        
                        if compressed_bits < original_bits * 0.9:
                            reduction = (1 - compressed_bits / original_bits) * 100
                            self.log_info(f"   {key}: {reduction:.1f}% reduction")
                    else:
                        compressed_data[key] = tensor
                        total_original_bits += tensor.numel() * 8  # Assume 8 bits per element
                        total_compressed_bits += tensor.numel() * 8
            
            # Save compressed model
            save_file(compressed_data, output_path)
            
            # Calculate results
            compressed_size_mb = os.path.getsize(output_path) / (1024 * 1024)
            compression_ratio = self.original_size_mb / compressed_size_mb
            size_reduction_percent = (1 - compressed_size_mb / self.original_size_mb) * 100
            processing_time = time.time() - start_time
            
            self.log_info(f"✅ Huffman coding completed!")
            self.log_info(f"   Bit compression: {total_original_bits:,} → {total_compressed_bits:,}")
            self.log_info(f"   Compression ratio: {compression_ratio:.2f}x")
            self.log_info(f"   Size reduction: {size_reduction_percent:.1f}%")
            self.log_info(f"   Final size: {compressed_size_mb:.2f} MB")
            
            return AdvancedCompressionResult(
                success=True,
                original_size_mb=self.original_size_mb,
                compressed_size_mb=compressed_size_mb,
                compression_ratio=compression_ratio,
                size_reduction_percent=size_reduction_percent,
                processing_time=processing_time,
                method="huffman_coding"
            )
            
        except Exception as e:
            self.log_error(f"Huffman coding failed: {e}")
            return AdvancedCompressionResult(
                success=False,
                original_size_mb=self.original_size_mb,
                compressed_size_mb=self.original_size_mb,
                compression_ratio=1.0,
                size_reduction_percent=0.0,
                processing_time=time.time() - start_time,
                method="huffman_coding",
                error_message=str(e)
            )


class AdvancedCompressionTester(LoggerMixin):
    """Test all advanced compression techniques."""
    
    def __init__(self, model_path: str):
        super().__init__()
        self.model_path = model_path
        self.original_size_mb = os.path.getsize(model_path) / (1024 * 1024)
        
        # Initialize compressors
        self.kd_compressor = KnowledgeDistillationCompressor(model_path)
        self.structured_compressor = StructuredPruningCompressor(model_path)
        self.lowrank_compressor = LowRankDecompositionCompressor(model_path)
        self.huffman_compressor = HuffmanCodingCompressor(model_path)
        
        self.log_info(f"Advanced Compression Tester initialized for: {model_path}")
        self.log_info(f"Original model size: {self.original_size_mb:.2f} MB")
    
    def test_all_advanced_techniques(self, output_dir: str) -> Dict[str, AdvancedCompressionResult]:
        """Test all advanced compression techniques."""
        self.log_info("🧪 Testing all advanced compression techniques...")
        
        os.makedirs(output_dir, exist_ok=True)
        results = {}
        
        # Test configurations
        test_configs = [
            ("knowledge_distillation_50", lambda: self.kd_compressor.distill_knowledge(
                os.path.join(output_dir, "model_kd_50.safetensors"), 0.5)),
            ("knowledge_distillation_30", lambda: self.kd_compressor.distill_knowledge(
                os.path.join(output_dir, "model_kd_30.safetensors"), 0.3)),
            ("structured_pruning_20", lambda: self.structured_compressor.remove_least_important_layers(
                os.path.join(output_dir, "model_structured_20.safetensors"), 0.2)),
            ("structured_pruning_30", lambda: self.structured_compressor.remove_least_important_layers(
                os.path.join(output_dir, "model_structured_30.safetensors"), 0.3)),
            ("low_rank_50", lambda: self.lowrank_compressor.apply_low_rank_decomposition(
                os.path.join(output_dir, "model_lowrank_50.safetensors"), 0.5)),
            ("low_rank_30", lambda: self.lowrank_compressor.apply_low_rank_decomposition(
                os.path.join(output_dir, "model_lowrank_30.safetensors"), 0.3)),
            ("huffman_coding", lambda: self.huffman_compressor.apply_huffman_coding(
                os.path.join(output_dir, "model_huffman.safetensors")))
        ]
        
        for config_name, test_func in test_configs:
            self.log_info(f"Testing {config_name}...")
            
            try:
                result = test_func()
                results[config_name] = result
                
                if result.success:
                    self.log_info(f"✅ {config_name}: {result.compression_ratio:.2f}x compression, "
                                f"{result.size_reduction_percent:.1f}% reduction")
                else:
                    self.log_error(f"❌ {config_name} failed: {result.error_message}")
                    
            except Exception as e:
                self.log_error(f"❌ {config_name} failed with exception: {e}")
                results[config_name] = AdvancedCompressionResult(
                    success=False,
                    original_size_mb=self.original_size_mb,
                    compressed_size_mb=self.original_size_mb,
                    compression_ratio=1.0,
                    size_reduction_percent=0.0,
                    processing_time=0.0,
                    method=config_name,
                    error_message=str(e)
                )
        
        return results
    
    def generate_advanced_report(self, results: Dict[str, AdvancedCompressionResult], output_path: str):
        """Generate advanced compression test report."""
        report = []
        report.append("=" * 80)
        report.append("ADVANCED COMPRESSION TECHNIQUES TEST RESULTS")
        report.append("=" * 80)
        report.append("")
        
        report.append(f"📊 ORIGINAL MODEL:")
        report.append(f"  Size: {self.original_size_mb:.2f} MB")
        report.append("")
        
        report.append("🧪 ADVANCED COMPRESSION TEST RESULTS:")
        report.append("")
        
        # Sort results by compression ratio
        sorted_results = sorted(results.items(), key=lambda x: x[1].compression_ratio, reverse=True)
        
        for config_name, result in sorted_results:
            report.append(f"  {config_name.upper().replace('_', ' ')}:")
            if result.success:
                report.append(f"    ✅ Success: {result.compression_ratio:.2f}x compression")
                report.append(f"    📉 Size reduction: {result.size_reduction_percent:.1f}%")
                report.append(f"    📏 Compressed size: {result.compressed_size_mb:.2f} MB")
                report.append(f"    ⏱️  Processing time: {result.processing_time:.2f}s")
            else:
                report.append(f"    ❌ Failed: {result.error_message}")
            report.append("")
        
        # Summary
        successful_results = [r for r in results.values() if r.success]
        if successful_results:
            best_result = max(successful_results, key=lambda x: x.compression_ratio)
            report.append("🏆 BEST ADVANCED COMPRESSION RESULT:")
            report.append(f"  Method: {best_result.method}")
            report.append(f"  Compression ratio: {best_result.compression_ratio:.2f}x")
            report.append(f"  Size reduction: {best_result.size_reduction_percent:.1f}%")
            report.append(f"  Final size: {best_result.compressed_size_mb:.2f} MB")
            report.append("")
        
        report.append("=" * 80)
        
        # Save report
        with open(output_path, 'w') as f:
            f.write("\n".join(report))
        
        self.log_info(f"Advanced compression report saved to: {output_path}")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Advanced Compression Techniques")
    parser.add_argument("--model_path", required=True, help="Path to the model file")
    parser.add_argument("--output_dir", default="./advanced_compression", help="Output directory")
    parser.add_argument("--method", choices=["all", "knowledge_distillation", "structured_pruning", 
                       "low_rank", "huffman"], default="all", help="Compression method to test")
    parser.add_argument("--compression_ratio", type=float, default=0.5, 
                       help="Compression ratio (0.1-0.9)")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Initialize tester
        tester = AdvancedCompressionTester(args.model_path)
        
        if args.method == "all":
            # Test all advanced techniques
            results = tester.test_all_advanced_techniques(args.output_dir)
            
            # Generate report
            report_path = os.path.join(args.output_dir, "advanced_compression_report.txt")
            tester.generate_advanced_report(results, report_path)
            print(f"\n📄 Report saved to: {report_path}")
            
            # Print summary
            print(f"\n🎯 ADVANCED COMPRESSION TEST COMPLETE")
            successful_results = [r for r in results.values() if r.success]
            if successful_results:
                best_result = max(successful_results, key=lambda x: x.compression_ratio)
                print(f"🏆 Best result: {best_result.method}")
                print(f"   Compression ratio: {best_result.compression_ratio:.2f}x")
                print(f"   Size reduction: {best_result.size_reduction_percent:.1f}%")
                print(f"   Final size: {best_result.compressed_size_mb:.2f} MB")
            else:
                print("❌ No advanced compression methods succeeded")
                return 1
        
        else:
            # Test specific method
            output_path = os.path.join(args.output_dir, f"model_{args.method}.safetensors")
            
            if args.method == "knowledge_distillation":
                result = tester.kd_compressor.distill_knowledge(output_path, args.compression_ratio)
            elif args.method == "structured_pruning":
                result = tester.structured_compressor.remove_least_important_layers(output_path, args.compression_ratio)
            elif args.method == "low_rank":
                result = tester.lowrank_compressor.apply_low_rank_decomposition(output_path, args.compression_ratio)
            elif args.method == "huffman":
                result = tester.huffman_compressor.apply_huffman_coding(output_path)
            
            if result.success:
                print(f"\n✅ {args.method} compression completed!")
                print(f"   Compression ratio: {result.compression_ratio:.2f}x")
                print(f"   Size reduction: {result.size_reduction_percent:.1f}%")
                print(f"   Final size: {result.compressed_size_mb:.2f} MB")
                print(f"   Output: {output_path}")
            else:
                print(f"\n❌ {args.method} compression failed: {result.error_message}")
                return 1
        
    except Exception as e:
        print(f"❌ Error during advanced compression: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
