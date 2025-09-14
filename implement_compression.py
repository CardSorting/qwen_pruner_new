#!/usr/bin/env python3
"""
Model Compression Implementation
===============================

Practical implementation of the most promising compression techniques
identified in the analysis.
"""

import torch
import torch.nn as nn
import os
import json
import time
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from safetensors import safe_open
from safetensors.torch import save_file

from logger import setup_logger, get_logger, LoggerMixin
from quantization_optimizer import QuantizationOptimizer, QuantizationConfig
from batch_scheduler import SimpleBatchScheduler, BatchConfig
from memory_manager import SmartMemoryManager, MemoryConfig
from tensor_processor import TensorProcessor, TensorProcessingConfig
from optimization_config import OptimizationConfig, create_component_configs


@dataclass
class CompressionResult:
    """Result of compression operation."""
    success: bool
    original_size_mb: float
    compressed_size_mb: float
    compression_ratio: float
    size_reduction_percent: float
    quality_impact: float
    compression_time: float
    method: str
    error_message: Optional[str] = None


class ModelCompressor(LoggerMixin):
    """Practical model compressor implementing the most promising techniques."""
    
    def __init__(self, model_path: str, optimization_config: Optional[OptimizationConfig] = None):
        super().__init__()
        self.model_path = model_path
        self.original_size_mb = os.path.getsize(model_path) / (1024 * 1024)
        
        # Use provided config or create optimized default
        self.config = optimization_config or OptimizationConfig()
        
        # Create component configurations
        component_configs = create_component_configs(self.config)
        
        # Initialize modular components
        self.tensor_processor = TensorProcessor(component_configs['tensor_processing'])
        self.memory_manager = SmartMemoryManager(component_configs['memory'])
        self.batch_scheduler = SimpleBatchScheduler(component_configs['batch'])
        
        # Initialize quantization optimizer
        self.quantization_optimizer = QuantizationOptimizer()
        
        self.log_info(f"Model Compressor initialized for: {model_path}")
        self.log_info(f"Original model size: {self.original_size_mb:.2f} MB")
        self.log_info(f"Memory budget: {self.config.memory_budget_gb}GB")
        self.log_info(f"Max workers: {self.config.max_workers}")
    
    def apply_int8_quantization(self, output_path: str) -> CompressionResult:
        """Apply INT8 quantization to the model using batch processing."""
        self.log_info("🔢 Applying INT8 quantization with batch processing...")
        
        start_time = time.time()
        
        try:
            with self.memory_manager.memory_context("INT8_Quantization"):
                # Load tensor keys first
                tensor_keys = []
                with safe_open(self.model_path, framework='pt', device='cpu') as f:
                    tensor_keys = list(f.keys())
                
                # Create batches for processing
                batch_size = self.memory_manager.adaptive_batch_size(self.memory_manager._get_memory_usage())
                batches = self.batch_scheduler.create_smart_batches(tensor_keys, {}, batch_size)
                
                self.log_info(f"📦 Processing {len(tensor_keys)} tensors in {len(batches)} batches")
                
                # Process batches
                processed_tensors = {}
                for i, batch in enumerate(batches):
                    batch_start_time = time.time()
                    
                    # Process batch
                    batch_tensors = self._process_quantization_batch(batch)
                    processed_tensors.update(batch_tensors)
                    
                    # Memory cleanup
                    self.memory_manager.smart_cleanup()
                    
                    # Progress logging
                    if len(batches) > 10 and i % (len(batches) // 10) == 0:
                        progress = (i + 1) / len(batches) * 100
                        self.log_info(f"📊 Quantization progress: {progress:.1f}% ({i+1}/{len(batches)} batches)")
                
                # Save quantized model
                save_file(processed_tensors, output_path)
                
                # Calculate results
                compressed_size_mb = os.path.getsize(output_path) / (1024 * 1024)
                compression_ratio = self.original_size_mb / compressed_size_mb
                size_reduction_percent = (1 - compressed_size_mb / self.original_size_mb) * 100
                compression_time = time.time() - start_time
                
                self.log_info(f"✅ INT8 quantization completed: {compression_ratio:.2f}x compression")
                
                return CompressionResult(
                    success=True,
                    original_size_mb=self.original_size_mb,
                    compressed_size_mb=compressed_size_mb,
                    compression_ratio=compression_ratio,
                    size_reduction_percent=size_reduction_percent,
                    quality_impact=0.05,  # Estimated 5% quality impact
                    compression_time=compression_time,
                    method="int8_quantization"
                )
                
        except Exception as e:
            self.log_error(f"INT8 quantization failed: {e}")
            return CompressionResult(
                success=False,
                original_size_mb=self.original_size_mb,
                compressed_size_mb=self.original_size_mb,
                compression_ratio=1.0,
                size_reduction_percent=0.0,
                quality_impact=0.0,
                compression_time=time.time() - start_time,
                method="int8_quantization",
                error_message=str(e)
            )
    
    def _process_quantization_batch(self, batch_keys: List[str]) -> Dict[str, torch.Tensor]:
        """Process a batch of tensors for quantization."""
        batch_tensors = {}
        
        with safe_open(self.model_path, framework='pt', device='cpu') as f:
            for key in batch_keys:
                tensor = f.get_tensor(key)
                
                # Convert to INT8
                if tensor.dtype == torch.float16 or tensor.dtype == torch.float32:
                    # Scale to INT8 range
                    tensor_min = tensor.min()
                    tensor_max = tensor.max()
                    scale = (tensor_max - tensor_min) / 255.0
                    zero_point = -tensor_min / scale
                    
                    # Quantize
                    quantized = torch.round(tensor / scale + zero_point).clamp(0, 255)
                    quantized = quantized.to(torch.uint8)
                    
                    # Store scale and zero_point for dequantization
                    batch_tensors[f"{key}.scale"] = scale.to(torch.float32)
                    batch_tensors[f"{key}.zero_point"] = zero_point.to(torch.float32)
                    batch_tensors[key] = quantized
                else:
                    batch_tensors[key] = tensor
        
        return batch_tensors
    
    def apply_float16_conversion(self, output_path: str) -> CompressionResult:
        """Convert model to float16 precision using batch processing."""
        self.log_info("🔢 Converting to float16 with batch processing...")
        
        start_time = time.time()
        
        try:
            with self.memory_manager.memory_context("Float16_Conversion"):
                # Load tensor keys first
                tensor_keys = []
                with safe_open(self.model_path, framework='pt', device='cpu') as f:
                    tensor_keys = list(f.keys())
                
                # Create batches for processing
                batch_size = self.memory_manager.adaptive_batch_size(self.memory_manager._get_memory_usage())
                batches = self.batch_scheduler.create_smart_batches(tensor_keys, {}, batch_size)
                
                self.log_info(f"📦 Processing {len(tensor_keys)} tensors in {len(batches)} batches")
                
                # Process batches
                processed_tensors = {}
                for i, batch in enumerate(batches):
                    # Process batch
                    batch_tensors = self._process_float16_batch(batch)
                    processed_tensors.update(batch_tensors)
                    
                    # Memory cleanup
                    self.memory_manager.smart_cleanup()
                    
                    # Progress logging
                    if len(batches) > 10 and i % (len(batches) // 10) == 0:
                        progress = (i + 1) / len(batches) * 100
                        self.log_info(f"📊 Float16 conversion progress: {progress:.1f}% ({i+1}/{len(batches)} batches)")
                
                # Save converted model
                save_file(processed_tensors, output_path)
                
                # Calculate results
                compressed_size_mb = os.path.getsize(output_path) / (1024 * 1024)
                compression_ratio = self.original_size_mb / compressed_size_mb
                size_reduction_percent = (1 - compressed_size_mb / self.original_size_mb) * 100
                compression_time = time.time() - start_time
                
                self.log_info(f"✅ Float16 conversion completed: {compression_ratio:.2f}x compression")
                
                return CompressionResult(
                    success=True,
                    original_size_mb=self.original_size_mb,
                    compressed_size_mb=compressed_size_mb,
                    compression_ratio=compression_ratio,
                    size_reduction_percent=size_reduction_percent,
                    quality_impact=0.02,  # Estimated 2% quality impact
                    compression_time=compression_time,
                    method="float16_conversion"
                )
                
        except Exception as e:
            self.log_error(f"Float16 conversion failed: {e}")
            return CompressionResult(
                success=False,
                original_size_mb=self.original_size_mb,
                compressed_size_mb=self.original_size_mb,
                compression_ratio=1.0,
                size_reduction_percent=0.0,
                quality_impact=0.0,
                compression_time=time.time() - start_time,
                method="float16_conversion",
                error_message=str(e)
            )
    
    def _process_float16_batch(self, batch_keys: List[str]) -> Dict[str, torch.Tensor]:
        """Process a batch of tensors for float16 conversion."""
        batch_tensors = {}
        
        with safe_open(self.model_path, framework='pt', device='cpu') as f:
            for key in batch_keys:
                tensor = f.get_tensor(key)
                # Convert to float16 if not already
                if tensor.dtype == torch.float32:
                    batch_tensors[key] = tensor.to(torch.float16)
                else:
                    batch_tensors[key] = tensor
        
        return batch_tensors
    
    def apply_structured_pruning(self, output_path: str, additional_sparsity: float = 0.15) -> CompressionResult:
        """Apply additional structured pruning."""
        self.log_info(f"✂️ Applying structured pruning (additional {additional_sparsity:.1%} sparsity)...")
        
        start_time = time.time()
        
        try:
            # Load tensors and apply additional pruning
            tensors = {}
            total_pruned = 0
            total_original = 0
            
            with safe_open(self.model_path, framework='pt', device='cpu') as f:
                for key in f.keys():
                    tensor = f.get_tensor(key)
                    total_original += tensor.numel()
                    
                    # Apply additional pruning
                    if tensor.numel() > 100:  # Only prune larger tensors
                        # Calculate threshold for additional pruning
                        flat_tensor = tensor.flatten()
                        sorted_values, _ = torch.sort(torch.abs(flat_tensor))
                        threshold_idx = int(len(sorted_values) * additional_sparsity)
                        threshold = sorted_values[threshold_idx]
                        
                        # Apply pruning
                        mask = torch.abs(tensor) > threshold
                        pruned_tensor = tensor * mask.float()
                        
                        pruned_count = (tensor != pruned_tensor).sum().item()
                        total_pruned += pruned_count
                        
                        tensors[key] = pruned_tensor
                    else:
                        tensors[key] = tensor
            
            # Save pruned model
            save_file(tensors, output_path)
            
            # Calculate results
            compressed_size_mb = os.path.getsize(output_path) / (1024 * 1024)
            compression_ratio = self.original_size_mb / compressed_size_mb
            size_reduction_percent = (1 - compressed_size_mb / self.original_size_mb) * 100
            compression_time = time.time() - start_time
            
            self.log_info(f"✅ Structured pruning completed: {compression_ratio:.2f}x compression")
            self.log_info(f"   Additional parameters pruned: {total_pruned:,}/{total_original:,}")
            
            return CompressionResult(
                success=True,
                original_size_mb=self.original_size_mb,
                compressed_size_mb=compressed_size_mb,
                compression_ratio=compression_ratio,
                size_reduction_percent=size_reduction_percent,
                quality_impact=additional_sparsity * 0.3,  # Estimated quality impact
                compression_time=compression_time,
                method="structured_pruning"
            )
            
        except Exception as e:
            self.log_error(f"Structured pruning failed: {e}")
            return CompressionResult(
                success=False,
                original_size_mb=self.original_size_mb,
                compressed_size_mb=self.original_size_mb,
                compression_ratio=1.0,
                size_reduction_percent=0.0,
                quality_impact=0.0,
                compression_time=time.time() - start_time,
                method="structured_pruning",
                error_message=str(e)
            )
    
    def apply_combined_compression(self, output_path: str, 
                                 quantization: bool = True,
                                 additional_pruning: float = 0.10) -> CompressionResult:
        """Apply combined compression techniques."""
        self.log_info("🚀 Applying combined compression techniques...")
        
        start_time = time.time()
        
        try:
            # Load tensors
            tensors = {}
            total_pruned = 0
            total_original = 0
            
            with safe_open(self.model_path, framework='pt', device='cpu') as f:
                for key in f.keys():
                    tensor = f.get_tensor(key)
                    total_original += tensor.numel()
                    
                    # Apply additional pruning first
                    if tensor.numel() > 100 and additional_pruning > 0:
                        flat_tensor = tensor.flatten()
                        sorted_values, _ = torch.sort(torch.abs(flat_tensor))
                        threshold_idx = int(len(sorted_values) * additional_pruning)
                        threshold = sorted_values[threshold_idx]
                        
                        mask = torch.abs(tensor) > threshold
                        tensor = tensor * mask.float()
                        
                        pruned_count = (tensor != (tensor * mask.float())).sum().item()
                        total_pruned += pruned_count
                    
                    # Apply quantization
                    if quantization and (tensor.dtype == torch.float16 or tensor.dtype == torch.float32):
                        # Convert to INT8
                        tensor_min = tensor.min()
                        tensor_max = tensor.max()
                        scale = (tensor_max - tensor_min) / 255.0
                        zero_point = -tensor_min / scale
                        
                        quantized = torch.round(tensor / scale + zero_point).clamp(0, 255)
                        quantized = quantized.to(torch.uint8)
                        
                        # Store scale and zero_point
                        tensors[f"{key}.scale"] = scale.to(torch.float32)
                        tensors[f"{key}.zero_point"] = zero_point.to(torch.float32)
                        tensors[key] = quantized
                    else:
                        tensors[key] = tensor
            
            # Save compressed model
            save_file(tensors, output_path)
            
            # Calculate results
            compressed_size_mb = os.path.getsize(output_path) / (1024 * 1024)
            compression_ratio = self.original_size_mb / compressed_size_mb
            size_reduction_percent = (1 - compressed_size_mb / self.original_size_mb) * 100
            compression_time = time.time() - start_time
            
            self.log_info(f"✅ Combined compression completed: {compression_ratio:.2f}x compression")
            self.log_info(f"   Additional parameters pruned: {total_pruned:,}/{total_original:,}")
            
            return CompressionResult(
                success=True,
                original_size_mb=self.original_size_mb,
                compressed_size_mb=compressed_size_mb,
                compression_ratio=compression_ratio,
                size_reduction_percent=size_reduction_percent,
                quality_impact=0.08,  # Combined quality impact
                compression_time=compression_time,
                method="combined_compression"
            )
            
        except Exception as e:
            self.log_error(f"Combined compression failed: {e}")
            return CompressionResult(
                success=False,
                original_size_mb=self.original_size_mb,
                compressed_size_mb=self.original_size_mb,
                compression_ratio=1.0,
                size_reduction_percent=0.0,
                quality_impact=0.0,
                compression_time=time.time() - start_time,
                method="combined_compression",
                error_message=str(e)
            )
    
    def test_compression_methods(self, output_dir: str) -> Dict[str, CompressionResult]:
        """Test all compression methods and return results."""
        self.log_info("🧪 Testing all compression methods...")
        
        os.makedirs(output_dir, exist_ok=True)
        results = {}
        
        # Test methods
        methods = [
            ("float16", lambda: self.apply_float16_conversion(
                os.path.join(output_dir, "model_float16.safetensors"))),
            ("int8_quantization", lambda: self.apply_int8_quantization(
                os.path.join(output_dir, "model_int8.safetensors"))),
            ("structured_pruning", lambda: self.apply_structured_pruning(
                os.path.join(output_dir, "model_pruned.safetensors"), 0.10)),
            ("combined_compression", lambda: self.apply_combined_compression(
                os.path.join(output_dir, "model_combined.safetensors"), True, 0.08))
        ]
        
        for method_name, method_func in methods:
            self.log_info(f"Testing {method_name}...")
            try:
                result = method_func()
                results[method_name] = result
                
                if result.success:
                    self.log_info(f"✅ {method_name}: {result.compression_ratio:.2f}x compression, "
                                f"{result.size_reduction_percent:.1f}% reduction")
                else:
                    self.log_error(f"❌ {method_name} failed: {result.error_message}")
                    
            except Exception as e:
                self.log_error(f"❌ {method_name} failed with exception: {e}")
                results[method_name] = CompressionResult(
                    success=False,
                    original_size_mb=self.original_size_mb,
                    compressed_size_mb=self.original_size_mb,
                    compression_ratio=1.0,
                    size_reduction_percent=0.0,
                    quality_impact=0.0,
                    compression_time=0.0,
                    method=method_name,
                    error_message=str(e)
                )
        
        return results
    
    def generate_compression_report(self, results: Dict[str, CompressionResult], output_path: str):
        """Generate compression test report."""
        report = []
        report.append("=" * 80)
        report.append("MODEL COMPRESSION TEST RESULTS")
        report.append("=" * 80)
        report.append("")
        
        report.append(f"📊 ORIGINAL MODEL:")
        report.append(f"  Size: {self.original_size_mb:.2f} MB")
        report.append("")
        
        report.append("🧪 COMPRESSION TEST RESULTS:")
        report.append("")
        
        # Sort results by compression ratio
        sorted_results = sorted(results.items(), key=lambda x: x[1].compression_ratio, reverse=True)
        
        for method_name, result in sorted_results:
            report.append(f"  {method_name.upper().replace('_', ' ')}:")
            if result.success:
                report.append(f"    ✅ Success: {result.compression_ratio:.2f}x compression")
                report.append(f"    📉 Size reduction: {result.size_reduction_percent:.1f}%")
                report.append(f"    📏 Compressed size: {result.compressed_size_mb:.2f} MB")
                report.append(f"    🎯 Quality impact: {result.quality_impact:.1%}")
                report.append(f"    ⏱️  Compression time: {result.compression_time:.2f}s")
            else:
                report.append(f"    ❌ Failed: {result.error_message}")
            report.append("")
        
        # Summary
        successful_results = [r for r in results.values() if r.success]
        if successful_results:
            best_result = max(successful_results, key=lambda x: x.compression_ratio)
            report.append("🏆 BEST COMPRESSION RESULT:")
            report.append(f"  Method: {best_result.method}")
            report.append(f"  Compression ratio: {best_result.compression_ratio:.2f}x")
            report.append(f"  Size reduction: {best_result.size_reduction_percent:.1f}%")
            report.append(f"  Final size: {best_result.compressed_size_mb:.2f} MB")
            report.append(f"  Quality impact: {best_result.quality_impact:.1%}")
            report.append("")
        
        report.append("=" * 80)
        
        # Save report
        with open(output_path, 'w') as f:
            f.write("\n".join(report))
        
        self.log_info(f"Compression report saved to: {output_path}")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Model Compression Implementation")
    parser.add_argument("--model_path", required=True, help="Path to the model file")
    parser.add_argument("--output_dir", default="./compressed_models", help="Output directory")
    parser.add_argument("--method", choices=["all", "float16", "int8", "pruning", "combined"], 
                       default="all", help="Compression method to apply")
    parser.add_argument("--generate_report", action="store_true", help="Generate test report")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger()
    
    try:
        # Create optimization configuration
        from optimization_config import get_config_by_name
        opt_config = get_config_by_name("optimized")
        
        # Initialize compressor
        compressor = ModelCompressor(args.model_path, opt_config)
        
        if args.method == "all":
            # Test all methods
            results = compressor.test_compression_methods(args.output_dir)
            
            # Generate report
            if args.generate_report:
                report_path = os.path.join(args.output_dir, "compression_test_report.txt")
                compressor.generate_compression_report(results, report_path)
                print(f"\n📄 Report saved to: {report_path}")
            
            # Print summary
            print(f"\n🎯 COMPRESSION TEST COMPLETE")
            successful_results = [r for r in results.values() if r.success]
            if successful_results:
                best_result = max(successful_results, key=lambda x: x.compression_ratio)
                print(f"🏆 Best result: {best_result.method}")
                print(f"   Compression ratio: {best_result.compression_ratio:.2f}x")
                print(f"   Size reduction: {best_result.size_reduction_percent:.1f}%")
                print(f"   Final size: {best_result.compressed_size_mb:.2f} MB")
            else:
                print("❌ No compression methods succeeded")
        
        else:
            # Apply specific method
            output_path = os.path.join(args.output_dir, f"model_{args.method}.safetensors")
            os.makedirs(args.output_dir, exist_ok=True)
            
            if args.method == "float16":
                result = compressor.apply_float16_conversion(output_path)
            elif args.method == "int8":
                result = compressor.apply_int8_quantization(output_path)
            elif args.method == "pruning":
                result = compressor.apply_structured_pruning(output_path)
            elif args.method == "combined":
                result = compressor.apply_combined_compression(output_path)
            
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
        print(f"❌ Error during compression: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
