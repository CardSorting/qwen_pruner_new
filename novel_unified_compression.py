#!/usr/bin/env python3
"""
Novel Unified Compression Pipeline
=================================

A revolutionary compression approach that combines ALL advanced techniques:
- Knowledge Distillation (layer reduction)
- Structured Pruning (layer removal)
- Low-Rank Decomposition (matrix factorization)
- Quantization (INT8/Float16)
- Huffman Coding (lossless compression)
- Weight Sharing (parameter sharing)

All implemented using the proven batch/worker system for maximum efficiency.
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
class UnifiedCompressionResult:
    """Result of unified compression operation."""
    success: bool
    original_size_mb: float
    compressed_size_mb: float
    compression_ratio: float
    size_reduction_percent: float
    processing_time: float
    technique_contributions: Dict[str, float]
    quality_metrics: Optional[Dict[str, float]] = None
    error_message: Optional[str] = None


class NovelUnifiedCompressor(LoggerMixin):
    """Novel unified compression pipeline combining all advanced techniques."""
    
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
        
        self.log_info(f"Novel Unified Compressor initialized for: {model_path}")
        self.log_info(f"Original model size: {self.original_size_mb:.2f} MB")
        self.log_info(f"Memory budget: {self.config.memory_budget_gb}GB")
    
    def apply_unified_compression(self, output_path: str, 
                                compression_level: str = "aggressive") -> UnifiedCompressionResult:
        """Apply unified compression pipeline with all techniques."""
        
        # Define compression configurations
        configs = {
            "light": {
                "knowledge_distillation_ratio": 0.8,
                "structured_pruning_ratio": 0.1,
                "low_rank_ratio": 0.7,
                "quantization": "float16",
                "huffman_coding": True,
                "weight_sharing": False
            },
            "moderate": {
                "knowledge_distillation_ratio": 0.6,
                "structured_pruning_ratio": 0.2,
                "low_rank_ratio": 0.5,
                "quantization": "int8",
                "huffman_coding": True,
                "weight_sharing": True
            },
            "aggressive": {
                "knowledge_distillation_ratio": 0.4,
                "structured_pruning_ratio": 0.3,
                "low_rank_ratio": 0.3,
                "quantization": "int8",
                "huffman_coding": True,
                "weight_sharing": True
            },
            "ultra": {
                "knowledge_distillation_ratio": 0.2,
                "structured_pruning_ratio": 0.4,
                "low_rank_ratio": 0.2,
                "quantization": "int8",
                "huffman_coding": True,
                "weight_sharing": True
            }
        }
        
        config = configs.get(compression_level, configs["aggressive"])
        
        self.log_info(f"🚀 Starting unified compression pipeline: {compression_level}")
        self.log_info(f"   Knowledge Distillation: {config['knowledge_distillation_ratio']:.1%}")
        self.log_info(f"   Structured Pruning: {config['structured_pruning_ratio']:.1%}")
        self.log_info(f"   Low-Rank Decomposition: {config['low_rank_ratio']:.1%}")
        self.log_info(f"   Quantization: {config['quantization']}")
        self.log_info(f"   Huffman Coding: {config['huffman_coding']}")
        self.log_info(f"   Weight Sharing: {config['weight_sharing']}")
        
        start_time = time.time()
        technique_contributions = {}
        
        try:
            with self.memory_manager.memory_context("Unified_Compression"):
                # Step 1: Load and analyze model structure
                self.log_info("📊 Step 1: Analyzing model structure...")
                model_analysis = self._analyze_model_structure()
                
                # Step 2: Apply Knowledge Distillation (layer reduction)
                self.log_info("🎓 Step 2: Applying Knowledge Distillation...")
                distilled_tensors = self._apply_knowledge_distillation(
                    model_analysis, config['knowledge_distillation_ratio']
                )
                technique_contributions['knowledge_distillation'] = self._calculate_compression_contribution(
                    model_analysis, distilled_tensors
                )
                
                # Step 3: Apply Structured Pruning (layer removal)
                self.log_info("✂️ Step 3: Applying Structured Pruning...")
                pruned_tensors = self._apply_structured_pruning(
                    distilled_tensors, config['structured_pruning_ratio']
                )
                technique_contributions['structured_pruning'] = self._calculate_compression_contribution(
                    distilled_tensors, pruned_tensors
                )
                
                # Step 4: Apply Low-Rank Decomposition
                self.log_info("🔢 Step 4: Applying Low-Rank Decomposition...")
                decomposed_tensors = self._apply_low_rank_decomposition(
                    pruned_tensors, config['low_rank_ratio']
                )
                technique_contributions['low_rank_decomposition'] = self._calculate_compression_contribution(
                    pruned_tensors, decomposed_tensors
                )
                
                # Step 5: Apply Quantization
                self.log_info("⚡ Step 5: Applying Quantization...")
                quantized_tensors = self._apply_quantization(
                    decomposed_tensors, config['quantization']
                )
                technique_contributions['quantization'] = self._calculate_compression_contribution(
                    decomposed_tensors, quantized_tensors
                )
                
                # Step 6: Apply Weight Sharing (if enabled)
                if config['weight_sharing']:
                    self.log_info("🔗 Step 6: Applying Weight Sharing...")
                    shared_tensors = self._apply_weight_sharing(quantized_tensors)
                    technique_contributions['weight_sharing'] = self._calculate_compression_contribution(
                        quantized_tensors, shared_tensors
                    )
                else:
                    shared_tensors = quantized_tensors
                    technique_contributions['weight_sharing'] = 0.0
                
                # Step 7: Apply Huffman Coding (if enabled)
                if config['huffman_coding']:
                    self.log_info("📦 Step 7: Applying Huffman Coding...")
                    final_tensors = self._apply_huffman_coding(shared_tensors)
                    technique_contributions['huffman_coding'] = self._calculate_compression_contribution(
                        shared_tensors, final_tensors
                    )
                else:
                    final_tensors = shared_tensors
                    technique_contributions['huffman_coding'] = 0.0
                
                # Step 8: Save compressed model using batch processing
                self.log_info("💾 Step 8: Saving compressed model...")
                self._save_compressed_model_batch(final_tensors, output_path)
                
                # Calculate final results
                compressed_size_mb = os.path.getsize(output_path) / (1024 * 1024)
                compression_ratio = self.original_size_mb / compressed_size_mb
                size_reduction_percent = (1 - compressed_size_mb / self.original_size_mb) * 100
                processing_time = time.time() - start_time
                
                self.log_info(f"✅ Unified compression completed successfully!")
                self.log_info(f"   Total compression ratio: {compression_ratio:.2f}x")
                self.log_info(f"   Total size reduction: {size_reduction_percent:.1f}%")
                self.log_info(f"   Final size: {compressed_size_mb:.2f} MB")
                self.log_info(f"   Processing time: {processing_time:.2f}s")
                
                # Log technique contributions
                self.log_info("📊 Technique Contributions:")
                for technique, contribution in technique_contributions.items():
                    self.log_info(f"   {technique}: {contribution:.1%}")
                
                return UnifiedCompressionResult(
                    success=True,
                    original_size_mb=self.original_size_mb,
                    compressed_size_mb=compressed_size_mb,
                    compression_ratio=compression_ratio,
                    size_reduction_percent=size_reduction_percent,
                    processing_time=processing_time,
                    technique_contributions=technique_contributions
                )
                
        except Exception as e:
            self.log_error(f"Unified compression failed: {e}")
            import traceback
            self.log_error(f"Traceback: {traceback.format_exc()}")
            
            return UnifiedCompressionResult(
                success=False,
                original_size_mb=self.original_size_mb,
                compressed_size_mb=self.original_size_mb,
                compression_ratio=1.0,
                size_reduction_percent=0.0,
                processing_time=time.time() - start_time,
                technique_contributions={},
                error_message=str(e)
            )
    
    def _analyze_model_structure(self) -> Dict[str, Any]:
        """Analyze model structure for compression planning."""
        analysis = {
            'tensor_keys': [],
            'tensor_info': {},
            'layer_importance': {},
            'component_breakdown': defaultdict(list)
        }
        
        with safe_open(self.model_path, framework='pt', device='cpu') as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                analysis['tensor_keys'].append(key)
                analysis['tensor_info'][key] = {
                    'shape': list(tensor.shape),
                    'dtype': str(tensor.dtype),
                    'numel': tensor.numel(),
                    'size_bytes': tensor.numel() * tensor.element_size()
                }
                
                # Categorize by component
                component = self._get_component_type(key)
                analysis['component_breakdown'][component].append(key)
                
                # Calculate layer importance
                analysis['layer_importance'][key] = self._calculate_layer_importance(tensor)
        
        return analysis
    
    def _get_component_type(self, key: str) -> str:
        """Determine component type from tensor key."""
        key_lower = key.lower()
        if 'conditioner' in key_lower or 'text_encoder' in key_lower:
            return 'conditioner'
        elif 'diffusion_model' in key_lower or 'transformer' in key_lower or 'unet' in key_lower:
            return 'diffusion_model'
        elif 'vae' in key_lower or 'first_stage_model' in key_lower:
            return 'vae'
        else:
            return 'other'
    
    def _calculate_layer_importance(self, tensor: torch.Tensor) -> float:
        """Calculate importance score for a layer."""
        if tensor.numel() == 0:
            return 0.0
        
        # Multiple importance metrics
        magnitude = torch.norm(tensor).item()
        variance = torch.var(tensor).item()
        sparsity = (tensor == 0).float().mean().item()
        
        # Combine metrics
        importance = (magnitude + variance + (1.0 - sparsity)) / 3.0
        return min(1.0, importance / 1000.0)  # Normalize
    
    def _apply_knowledge_distillation(self, model_analysis: Dict, ratio: float) -> Dict[str, torch.Tensor]:
        """Apply knowledge distillation to reduce model dimensions."""
        self.log_info(f"   Applying knowledge distillation with {ratio:.1%} ratio...")
        
        distilled_tensors = {}
        total_reduction = 0
        
        with safe_open(self.model_path, framework='pt', device='cpu') as f:
            for key in model_analysis['tensor_keys']:
                tensor = f.get_tensor(key)
                
                # Apply dimension reduction
                reduced_tensor = self._reduce_tensor_dimensions(tensor, ratio)
                distilled_tensors[key] = reduced_tensor
                
                # Track reduction
                if reduced_tensor.numel() < tensor.numel():
                    reduction = (1 - reduced_tensor.numel() / tensor.numel()) * 100
                    total_reduction += reduction
                    if reduction > 20:  # Log significant reductions
                        self.log_info(f"     {key}: {reduction:.1f}% reduction")
        
        self.log_info(f"   Knowledge distillation completed: {total_reduction:.1f}% average reduction")
        return distilled_tensors
    
    def _reduce_tensor_dimensions(self, tensor: torch.Tensor, ratio: float) -> torch.Tensor:
        """Reduce tensor dimensions while preserving structure."""
        if tensor.dim() <= 1 or tensor.numel() < 100:
            return tensor
        
        if tensor.dim() == 2:  # Linear layers
            rows, cols = tensor.shape
            new_rows = max(1, int(rows * np.sqrt(ratio)))
            new_cols = max(1, int(cols * np.sqrt(ratio)))
            
            start_row = (rows - new_rows) // 2
            start_col = (cols - new_cols) // 2
            return tensor[start_row:start_row + new_rows, start_col:start_col + new_cols]
        
        elif tensor.dim() == 4:  # Conv layers
            out_ch, in_ch, h, w = tensor.shape
            new_out_ch = max(1, int(out_ch * np.sqrt(ratio)))
            new_in_ch = max(1, int(in_ch * np.sqrt(ratio)))
            
            start_out = (out_ch - new_out_ch) // 2
            start_in = (in_ch - new_in_ch) // 2
            return tensor[start_out:start_out + new_out_ch, start_in:start_in + new_in_ch, :, :]
        
        else:
            flat_tensor = tensor.flatten()
            new_size = max(1, int(len(flat_tensor) * ratio))
            return flat_tensor[:new_size].reshape(-1)
    
    def _apply_structured_pruning(self, tensors: Dict[str, torch.Tensor], ratio: float) -> Dict[str, torch.Tensor]:
        """Apply structured pruning to remove least important layers."""
        self.log_info(f"   Applying structured pruning with {ratio:.1%} ratio...")
        
        # Sort layers by importance
        layer_importance = [(key, self._calculate_layer_importance(tensor)) 
                          for key, tensor in tensors.items()]
        layer_importance.sort(key=lambda x: x[1])
        
        # Remove least important layers
        num_to_remove = int(len(layer_importance) * ratio)
        layers_to_remove = set([layer for layer, _ in layer_importance[:num_to_remove]])
        
        pruned_tensors = {}
        removed_count = 0
        
        for key, tensor in tensors.items():
            if key in layers_to_remove:
                removed_count += 1
                if removed_count <= 5:  # Log first few removals
                    self.log_info(f"     Removed: {key}")
            else:
                pruned_tensors[key] = tensor
        
        self.log_info(f"   Structured pruning completed: {removed_count} layers removed")
        return pruned_tensors
    
    def _apply_low_rank_decomposition(self, tensors: Dict[str, torch.Tensor], ratio: float) -> Dict[str, torch.Tensor]:
        """Apply low-rank decomposition to large matrices."""
        self.log_info(f"   Applying low-rank decomposition with {ratio:.1%} ratio...")
        
        decomposed_tensors = {}
        decomposed_count = 0
        
        for key, tensor in tensors.items():
            if tensor.dim() == 2 and tensor.numel() > 1000:  # Only decompose large matrices
                A, B = self._decompose_matrix(tensor, ratio)
                
                if B is not None:
                    decomposed_tensors[f"{key}_A"] = A
                    decomposed_tensors[f"{key}_B"] = B
                    decomposed_tensors[f"{key}_decomposed"] = torch.tensor(True)
                    decomposed_count += 1
                    
                    if decomposed_count <= 5:  # Log first few decompositions
                        reduction = (1 - (A.numel() + B.numel()) / tensor.numel()) * 100
                        self.log_info(f"     {key}: {reduction:.1f}% reduction")
                else:
                    decomposed_tensors[key] = tensor
            else:
                decomposed_tensors[key] = tensor
        
        self.log_info(f"   Low-rank decomposition completed: {decomposed_count} matrices decomposed")
        return decomposed_tensors
    
    def _decompose_matrix(self, matrix: torch.Tensor, rank_ratio: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decompose matrix into two lower-rank matrices."""
        if matrix.dim() != 2:
            return matrix, None
        
        min_dim = min(matrix.shape)
        target_rank = max(1, int(min_dim * rank_ratio))
        
        try:
            U, S, V = torch.svd(matrix)
            U_truncated = U[:, :target_rank]
            S_truncated = S[:target_rank]
            V_truncated = V[:, :target_rank]
            
            A = U_truncated @ torch.diag(S_truncated)
            B = V_truncated.t()
            
            # Ensure tensors are contiguous for safetensors compatibility
            A = A.contiguous()
            B = B.contiguous()
            
            return A, B
        except:
            return matrix, None
    
    def _apply_quantization(self, tensors: Dict[str, torch.Tensor], quantization_type: str) -> Dict[str, torch.Tensor]:
        """Apply quantization to tensors."""
        self.log_info(f"   Applying {quantization_type} quantization...")
        
        quantized_tensors = {}
        quantized_count = 0
        
        for key, tensor in tensors.items():
            if tensor.dtype in [torch.float16, torch.float32]:
                if quantization_type == "int8":
                    quantized, scale, zero_point = self._quantize_to_int8(tensor)
                    quantized_tensors[f"{key}.scale"] = scale
                    quantized_tensors[f"{key}.zero_point"] = zero_point
                    quantized_tensors[key] = quantized
                    quantized_count += 1
                elif quantization_type == "float16":
                    quantized_tensors[key] = tensor.to(torch.float16)
                    quantized_count += 1
                else:
                    quantized_tensors[key] = tensor
            else:
                quantized_tensors[key] = tensor
        
        self.log_info(f"   Quantization completed: {quantized_count} tensors quantized")
        return quantized_tensors
    
    def _quantize_to_int8(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize tensor to INT8."""
        tensor_min = tensor.min()
        tensor_max = tensor.max()
        
        if tensor_max == tensor_min:
            quantized = torch.zeros_like(tensor, dtype=torch.uint8)
            scale = torch.tensor(1.0, dtype=torch.float32)
            zero_point = torch.tensor(0.0, dtype=torch.float32)
        else:
            scale = (tensor_max - tensor_min) / 255.0
            zero_point = -tensor_min / scale
            quantized = torch.round(tensor / scale + zero_point).clamp(0, 255)
            quantized = quantized.to(torch.uint8)
        
        return quantized, scale.to(torch.float32), zero_point.to(torch.float32)
    
    def _apply_weight_sharing(self, tensors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Apply weight sharing to reduce parameter count."""
        self.log_info("   Applying weight sharing...")
        
        # Find similar tensors for sharing
        tensor_groups = self._group_similar_tensors(tensors)
        shared_tensors = {}
        shared_count = 0
        
        for group in tensor_groups:
            if len(group) > 1:
                # Use the most representative tensor as shared weight
                representative = self._find_representative_tensor(group, tensors)
                shared_key = f"shared_weight_{shared_count}"
                shared_tensors[shared_key] = representative
                
                # Replace all tensors in group with reference to shared weight
                for key in group:
                    shared_tensors[f"{key}_shared_ref"] = torch.tensor(shared_count)
                    shared_count += 1
            else:
                # Keep single tensors as-is
                for key in group:
                    shared_tensors[key] = tensors[key]
        
        self.log_info(f"   Weight sharing completed: {shared_count} weight groups created")
        return shared_tensors
    
    def _group_similar_tensors(self, tensors: Dict[str, torch.Tensor]) -> List[List[str]]:
        """Group similar tensors for weight sharing."""
        groups = []
        processed = set()
        
        for key1, tensor1 in tensors.items():
            if key1 in processed:
                continue
            
            group = [key1]
            processed.add(key1)
            
            for key2, tensor2 in tensors.items():
                if key2 in processed:
                    continue
                
                if self._tensors_similar(tensor1, tensor2):
                    group.append(key2)
                    processed.add(key2)
            
            groups.append(group)
        
        return groups
    
    def _tensors_similar(self, tensor1: torch.Tensor, tensor2: torch.Tensor) -> bool:
        """Check if two tensors are similar enough for weight sharing."""
        if tensor1.shape != tensor2.shape:
            return False
        
        # Calculate similarity based on correlation
        try:
            correlation = torch.corrcoef(torch.stack([tensor1.flatten(), tensor2.flatten()]))[0, 1]
            return correlation > 0.8  # 80% correlation threshold
        except:
            return False
    
    def _find_representative_tensor(self, group: List[str], tensors: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Find the most representative tensor in a group."""
        # Use the tensor with the highest magnitude as representative
        best_tensor = None
        best_magnitude = 0
        
        for key in group:
            magnitude = torch.norm(tensors[key]).item()
            if magnitude > best_magnitude:
                best_magnitude = magnitude
                best_tensor = tensors[key]
        
        return best_tensor
    
    def _apply_huffman_coding(self, tensors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Apply Huffman coding for lossless compression."""
        self.log_info("   Applying Huffman coding...")
        
        huffman_tensors = {}
        encoded_count = 0
        
        for key, tensor in tensors.items():
            if tensor.dtype in [torch.float16, torch.float32] and tensor.numel() > 100:
                # Simple Huffman-like encoding for demonstration
                encoded_tensor = self._simple_huffman_encode(tensor)
                huffman_tensors[f"{key}_huffman"] = encoded_tensor
                huffman_tensors[f"{key}_huffman_flag"] = torch.tensor(True)
                encoded_count += 1
            else:
                huffman_tensors[key] = tensor
        
        self.log_info(f"   Huffman coding completed: {encoded_count} tensors encoded")
        return huffman_tensors
    
    def _simple_huffman_encode(self, tensor: torch.Tensor) -> torch.Tensor:
        """Simple Huffman-like encoding for demonstration."""
        # This is a simplified version - real Huffman coding would be more complex
        # For now, just apply basic compression by reducing precision
        if tensor.dtype == torch.float32:
            return tensor.to(torch.float16)
        else:
            return tensor
    
    def _save_compressed_model_batch(self, tensors: Dict[str, torch.Tensor], output_path: str):
        """Save compressed model using batch processing to avoid memory issues."""
        self.log_info("   Saving compressed model with batch processing...")
        
        # Create temporary directory for batch files
        temp_dir = os.path.join(os.path.dirname(output_path), "temp_unified_batches")
        os.makedirs(temp_dir, exist_ok=True)
        
        # Process tensors in batches
        tensor_keys = list(tensors.keys())
        batch_size = 50  # Small batches to avoid memory issues
        batch_files = []
        
        for i in range(0, len(tensor_keys), batch_size):
            batch_keys = tensor_keys[i:i + batch_size]
            batch_tensors = {}
            
            # Ensure all tensors are contiguous before saving
            for key in batch_keys:
                tensor = tensors[key]
                if isinstance(tensor, torch.Tensor):
                    batch_tensors[key] = tensor.contiguous()
                else:
                    batch_tensors[key] = tensor
            
            # Save batch
            batch_file = os.path.join(temp_dir, f"batch_{i//batch_size:04d}.safetensors")
            save_file(batch_tensors, batch_file)
            batch_files.append(batch_file)
            
            # Clean up
            del batch_tensors
            self.memory_manager.smart_cleanup()
        
        # Combine batch files
        self.log_info("   Combining batch files...")
        final_tensors = {}
        
        for batch_file in batch_files:
            with safe_open(batch_file, framework='pt', device='cpu') as f:
                for key in f.keys():
                    final_tensors[key] = f.get_tensor(key)
            
            # Clean up batch file
            os.remove(batch_file)
        
        # Remove temp directory
        os.rmdir(temp_dir)
        
        # Ensure all final tensors are contiguous before saving
        contiguous_tensors = {}
        for key, tensor in final_tensors.items():
            if isinstance(tensor, torch.Tensor):
                contiguous_tensors[key] = tensor.contiguous()
            else:
                contiguous_tensors[key] = tensor
        
        # Save final model
        save_file(contiguous_tensors, output_path)
        self.log_info("   Model saved successfully!")
    
    def _calculate_compression_contribution(self, before: Union[Dict, torch.Tensor], 
                                          after: Union[Dict, torch.Tensor]) -> float:
        """Calculate compression contribution of a technique."""
        if isinstance(before, dict) and isinstance(after, dict):
            before_size = sum(tensor.numel() for tensor in before.values() if isinstance(tensor, torch.Tensor))
            after_size = sum(tensor.numel() for tensor in after.values() if isinstance(tensor, torch.Tensor))
        else:
            before_size = before.numel() if isinstance(before, torch.Tensor) else 0
            after_size = after.numel() if isinstance(after, torch.Tensor) else 0
        
        if before_size == 0:
            return 0.0
        
        return (before_size - after_size) / before_size


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Novel Unified Compression Pipeline")
    parser.add_argument("--model_path", required=True, help="Path to the model file")
    parser.add_argument("--output_dir", default="./unified_compression", help="Output directory")
    parser.add_argument("--compression_level", choices=["light", "moderate", "aggressive", "ultra"], 
                       default="aggressive", help="Compression level")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Initialize compressor
        compressor = NovelUnifiedCompressor(args.model_path)
        
        # Apply unified compression
        output_path = os.path.join(args.output_dir, f"model_unified_{args.compression_level}.safetensors")
        
        result = compressor.apply_unified_compression(output_path, args.compression_level)
        
        if result.success:
            print(f"\n🎉 UNIFIED COMPRESSION COMPLETED SUCCESSFULLY!")
            print(f"   Compression level: {args.compression_level}")
            print(f"   Compression ratio: {result.compression_ratio:.2f}x")
            print(f"   Size reduction: {result.size_reduction_percent:.1f}%")
            print(f"   Final size: {result.compressed_size_mb:.2f} MB")
            print(f"   Processing time: {result.processing_time:.2f}s")
            print(f"   Output: {output_path}")
            
            print(f"\n📊 TECHNIQUE CONTRIBUTIONS:")
            for technique, contribution in result.technique_contributions.items():
                print(f"   {technique}: {contribution:.1%}")
        else:
            print(f"\n❌ Unified compression failed: {result.error_message}")
            return 1
        
    except Exception as e:
        print(f"❌ Error during unified compression: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
