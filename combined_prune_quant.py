#!/usr/bin/env python3
"""
Combined Pruning and Quantization
=================================

Apply both pruning and quantization techniques together for maximum compression
while maintaining model quality.
"""

import torch
import os
import json
import time
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from safetensors import safe_open
from safetensors.torch import save_file

from logger import setup_logger, get_logger, LoggerMixin
from optimization_config import get_config_by_name
from batch_scheduler import SimpleBatchScheduler, BatchConfig
from memory_manager import SmartMemoryManager, MemoryConfig
from tensor_processor import TensorProcessor, TensorProcessingConfig


@dataclass
class CombinedCompressionResult:
    """Result of combined compression operation."""
    success: bool
    original_size_mb: float
    compressed_size_mb: float
    compression_ratio: float
    size_reduction_percent: float
    pruning_reduction_percent: float
    quantization_reduction_percent: float
    processing_time: float
    method: str
    error_message: Optional[str] = None


class CombinedPruneQuantCompressor(LoggerMixin):
    """Combined pruning and quantization compressor."""
    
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
        
        self.log_info(f"Combined Prune-Quant Compressor initialized for: {model_path}")
        self.log_info(f"Original model size: {self.original_size_mb:.2f} MB")
        self.log_info(f"Memory budget: {self.config.memory_budget_gb}GB")
    
    def apply_combined_compression(self, output_path: str, 
                                 additional_pruning: float = 0.10,
                                 quantization_level: str = "int8") -> CombinedCompressionResult:
        """Apply combined pruning and quantization."""
        self.log_info(f"🚀 Applying combined compression: {additional_pruning:.1%} pruning + {quantization_level} quantization...")
        
        start_time = time.time()
        
        try:
            with self.memory_manager.memory_context("Combined_Compression"):
                # Get tensor keys first
                tensor_keys = []
                with safe_open(self.model_path, framework='pt', device='cpu') as f:
                    tensor_keys = list(f.keys())
                
                self.log_info(f"📊 Found {len(tensor_keys)} tensors to process")
                
                # Create batches for processing
                batch_size = min(50, max(1, len(tensor_keys) // 10))
                batches = self.batch_scheduler.create_smart_batches(tensor_keys, {}, batch_size)
                
                # Fallback if batch scheduler returns empty batches
                if not batches:
                    batches = [tensor_keys[i:i + batch_size] for i in range(0, len(tensor_keys), batch_size)]
                
                self.log_info(f"📦 Processing in {len(batches)} batches of size {batch_size}")
                
                # Process and save batches incrementally to avoid memory issues
                total_pruned_params = 0
                total_original_params = 0
                
                # Create temporary directory for batch files
                temp_dir = os.path.join(os.path.dirname(output_path), "temp_batches")
                os.makedirs(temp_dir, exist_ok=True)
                batch_files = []
                
                for i, batch in enumerate(batches):
                    batch_start_time = time.time()
                    
                    # Process batch with combined compression
                    batch_tensors, batch_pruned, batch_original = self._process_combined_batch(
                        batch, additional_pruning, quantization_level
                    )
                    total_pruned_params += batch_pruned
                    total_original_params += batch_original
                    
                    # Save batch immediately to avoid memory buildup
                    batch_file = os.path.join(temp_dir, f"batch_{i:04d}.safetensors")
                    save_file(batch_tensors, batch_file)
                    batch_files.append(batch_file)
                    
                    # Clean up batch tensors from memory
                    del batch_tensors
                    
                    # Memory cleanup
                    self.memory_manager.smart_cleanup()
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    
                    # Progress logging
                    progress = (i + 1) / len(batches) * 100
                    batch_time = time.time() - batch_start_time
                    self.log_info(f"📊 Progress: {progress:.1f}% ({i+1}/{len(batches)}) - Batch time: {batch_time:.2f}s")
                    
                    # Memory check
                    memory_usage = self.memory_manager._get_memory_usage()
                    if memory_usage > self.config.memory_budget_gb * 0.9:
                        self.log_warning(f"⚠️ High memory usage: {memory_usage:.2f}GB")
                        self.memory_manager.emergency_cleanup()
                
                # Combine all batch files into final model
                self.log_info("💾 Combining batch files into final model...")
                self._combine_batch_files(batch_files, output_path, temp_dir)
                
                # Calculate results
                compressed_size_mb = os.path.getsize(output_path) / (1024 * 1024)
                compression_ratio = self.original_size_mb / compressed_size_mb
                size_reduction_percent = (1 - compressed_size_mb / self.original_size_mb) * 100
                processing_time = time.time() - start_time
                
                # Calculate individual contributions
                pruning_reduction_percent = (total_pruned_params / total_original_params) * 100 if total_original_params > 0 else 0
                quantization_reduction_percent = size_reduction_percent - pruning_reduction_percent
                
                self.log_info(f"✅ Combined compression completed successfully!")
                self.log_info(f"   Total compression ratio: {compression_ratio:.2f}x")
                self.log_info(f"   Total size reduction: {size_reduction_percent:.1f}%")
                self.log_info(f"   Pruning contribution: {pruning_reduction_percent:.1f}%")
                self.log_info(f"   Quantization contribution: {quantization_reduction_percent:.1f}%")
                self.log_info(f"   Final size: {compressed_size_mb:.2f} MB")
                self.log_info(f"   Parameters pruned: {total_pruned_params:,}/{total_original_params:,}")
                self.log_info(f"   Processing time: {processing_time:.2f}s")
                
                return CombinedCompressionResult(
                    success=True,
                    original_size_mb=self.original_size_mb,
                    compressed_size_mb=compressed_size_mb,
                    compression_ratio=compression_ratio,
                    size_reduction_percent=size_reduction_percent,
                    pruning_reduction_percent=pruning_reduction_percent,
                    quantization_reduction_percent=quantization_reduction_percent,
                    processing_time=processing_time,
                    method="combined_prune_quant"
                )
                
        except Exception as e:
            self.log_error(f"Combined compression failed: {e}")
            import traceback
            self.log_error(f"Traceback: {traceback.format_exc()}")
            
            return CombinedCompressionResult(
                success=False,
                original_size_mb=self.original_size_mb,
                compressed_size_mb=self.original_size_mb,
                compression_ratio=1.0,
                size_reduction_percent=0.0,
                pruning_reduction_percent=0.0,
                quantization_reduction_percent=0.0,
                processing_time=time.time() - start_time,
                method="combined_prune_quant",
                error_message=str(e)
            )
    
    def _process_combined_batch(self, batch_keys: List[str], 
                              additional_pruning: float, 
                              quantization_level: str) -> Tuple[Dict[str, torch.Tensor], int, int]:
        """Process a batch with combined pruning and quantization."""
        batch_tensors = {}
        batch_pruned = 0
        batch_original = 0
        
        with safe_open(self.model_path, framework='pt', device='cpu') as f:
            for key in batch_keys:
                tensor = f.get_tensor(key)
                batch_original += tensor.numel()
                
                # Step 1: Apply additional pruning
                pruned_tensor = self._apply_pruning(tensor, additional_pruning)
                pruned_count = (tensor != pruned_tensor).sum().item()
                batch_pruned += pruned_count
                
                # Step 2: Apply quantization
                if quantization_level == "int8":
                    quantized_tensor, scale, zero_point = self._apply_int8_quantization(pruned_tensor)
                    batch_tensors[f"{key}.scale"] = scale
                    batch_tensors[f"{key}.zero_point"] = zero_point
                    batch_tensors[key] = quantized_tensor
                elif quantization_level == "float16":
                    batch_tensors[key] = pruned_tensor.to(torch.float16)
                else:
                    batch_tensors[key] = pruned_tensor
        
        return batch_tensors, batch_pruned, batch_original
    
    def _apply_pruning(self, tensor: torch.Tensor, sparsity: float) -> torch.Tensor:
        """Apply pruning to a tensor."""
        if tensor.numel() <= 100 or sparsity <= 0:
            return tensor
        
        # Calculate threshold for pruning
        flat_tensor = tensor.flatten()
        sorted_values, _ = torch.sort(torch.abs(flat_tensor))
        threshold_idx = int(len(sorted_values) * sparsity)
        threshold = sorted_values[threshold_idx]
        
        # Apply pruning mask
        mask = torch.abs(tensor) > threshold
        pruned_tensor = tensor * mask.float()
        
        return pruned_tensor
    
    def _apply_int8_quantization(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply INT8 quantization to a tensor."""
        if tensor.dtype not in [torch.float16, torch.float32]:
            return tensor, torch.tensor(1.0, dtype=torch.float32), torch.tensor(0.0, dtype=torch.float32)
        
        # Scale to INT8 range
        tensor_min = tensor.min()
        tensor_max = tensor.max()
        
        # Avoid division by zero
        if tensor_max == tensor_min:
            quantized = torch.zeros_like(tensor, dtype=torch.uint8)
            scale = torch.tensor(1.0, dtype=torch.float32)
            zero_point = torch.tensor(0.0, dtype=torch.float32)
        else:
            scale = (tensor_max - tensor_min) / 255.0
            zero_point = -tensor_min / scale
            
            # Quantize
            quantized = torch.round(tensor / scale + zero_point).clamp(0, 255)
            quantized = quantized.to(torch.uint8)
        
        return quantized, scale.to(torch.float32), zero_point.to(torch.float32)
    
    def _combine_batch_files(self, batch_files: List[str], output_path: str, temp_dir: str):
        """Combine batch files into final model using worker-style processing."""
        try:
            self.log_info(f"🔄 Combining {len(batch_files)} batch files...")
            
            # Process batch files in smaller chunks to avoid memory issues
            chunk_size = 10  # Combine 10 batch files at a time
            final_tensors = {}
            
            for i in range(0, len(batch_files), chunk_size):
                chunk_files = batch_files[i:i + chunk_size]
                
                # Load chunk of batch files
                chunk_tensors = {}
                for batch_file in chunk_files:
                    with safe_open(batch_file, framework='pt', device='cpu') as f:
                        for key in f.keys():
                            chunk_tensors[key] = f.get_tensor(key)
                
                # Add to final tensors
                final_tensors.update(chunk_tensors)
                
                # Clean up
                del chunk_tensors
                self.memory_manager.smart_cleanup()
                
                # Progress logging
                progress = (i + len(chunk_files)) / len(batch_files) * 100
                self.log_info(f"📦 Combined {progress:.1f}% of batch files")
            
            # Save final model
            self.log_info("💾 Saving final combined model...")
            save_file(final_tensors, output_path)
            
            # Clean up temporary files
            self.log_info("🧹 Cleaning up temporary files...")
            for batch_file in batch_files:
                try:
                    os.remove(batch_file)
                except:
                    pass
            
            # Remove temp directory
            try:
                os.rmdir(temp_dir)
            except:
                pass
            
            self.log_info("✅ Model saved successfully with batch processing approach")
            
        except Exception as e:
            self.log_error(f"❌ Failed to combine batch files: {e}")
            raise
    
    def test_combined_compression_levels(self, output_dir: str) -> Dict[str, CombinedCompressionResult]:
        """Test different levels of combined compression."""
        self.log_info("🧪 Testing different combined compression levels...")
        
        os.makedirs(output_dir, exist_ok=True)
        results = {}
        
        # Test configurations
        test_configs = [
            ("light", 0.05, "float16", "Light pruning + float16"),
            ("moderate", 0.10, "int8", "Moderate pruning + int8"),
            ("aggressive", 0.15, "int8", "Aggressive pruning + int8"),
            ("ultra", 0.20, "int8", "Ultra aggressive pruning + int8")
        ]
        
        for config_name, pruning_level, quant_level, description in test_configs:
            self.log_info(f"Testing {description}...")
            
            output_path = os.path.join(output_dir, f"model_combined_{config_name}.safetensors")
            
            try:
                result = self.apply_combined_compression(
                    output_path, 
                    additional_pruning=pruning_level,
                    quantization_level=quant_level
                )
                results[config_name] = result
                
                if result.success:
                    self.log_info(f"✅ {config_name}: {result.compression_ratio:.2f}x compression, "
                                f"{result.size_reduction_percent:.1f}% reduction")
                else:
                    self.log_error(f"❌ {config_name} failed: {result.error_message}")
                    
            except Exception as e:
                self.log_error(f"❌ {config_name} failed with exception: {e}")
                results[config_name] = CombinedCompressionResult(
                    success=False,
                    original_size_mb=self.original_size_mb,
                    compressed_size_mb=self.original_size_mb,
                    compression_ratio=1.0,
                    size_reduction_percent=0.0,
                    pruning_reduction_percent=0.0,
                    quantization_reduction_percent=0.0,
                    processing_time=0.0,
                    method="combined_prune_quant",
                    error_message=str(e)
                )
        
        return results
    
    def generate_combined_report(self, results: Dict[str, CombinedCompressionResult], output_path: str):
        """Generate combined compression test report."""
        report = []
        report.append("=" * 80)
        report.append("COMBINED PRUNING AND QUANTIZATION TEST RESULTS")
        report.append("=" * 80)
        report.append("")
        
        report.append(f"📊 ORIGINAL MODEL:")
        report.append(f"  Size: {self.original_size_mb:.2f} MB")
        report.append("")
        
        report.append("🧪 COMBINED COMPRESSION TEST RESULTS:")
        report.append("")
        
        # Sort results by compression ratio
        sorted_results = sorted(results.items(), key=lambda x: x[1].compression_ratio, reverse=True)
        
        for config_name, result in sorted_results:
            report.append(f"  {config_name.upper().replace('_', ' ')}:")
            if result.success:
                report.append(f"    ✅ Success: {result.compression_ratio:.2f}x compression")
                report.append(f"    📉 Total size reduction: {result.size_reduction_percent:.1f}%")
                report.append(f"    ✂️  Pruning contribution: {result.pruning_reduction_percent:.1f}%")
                report.append(f"    🔢 Quantization contribution: {result.quantization_reduction_percent:.1f}%")
                report.append(f"    📏 Compressed size: {result.compressed_size_mb:.2f} MB")
                report.append(f"    ⏱️  Processing time: {result.processing_time:.2f}s")
            else:
                report.append(f"    ❌ Failed: {result.error_message}")
            report.append("")
        
        # Summary
        successful_results = [r for r in results.values() if r.success]
        if successful_results:
            best_result = max(successful_results, key=lambda x: x.compression_ratio)
            report.append("🏆 BEST COMBINED COMPRESSION RESULT:")
            report.append(f"  Method: {best_result.method}")
            report.append(f"  Compression ratio: {best_result.compression_ratio:.2f}x")
            report.append(f"  Total size reduction: {best_result.size_reduction_percent:.1f}%")
            report.append(f"  Pruning contribution: {best_result.pruning_reduction_percent:.1f}%")
            report.append(f"  Quantization contribution: {best_result.quantization_reduction_percent:.1f}%")
            report.append(f"  Final size: {best_result.compressed_size_mb:.2f} MB")
            report.append("")
        
        report.append("=" * 80)
        
        # Save report
        with open(output_path, 'w') as f:
            f.write("\n".join(report))
        
        self.log_info(f"Combined compression report saved to: {output_path}")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Combined Pruning and Quantization")
    parser.add_argument("--model_path", required=True, help="Path to the model file")
    parser.add_argument("--output_dir", default="./combined_compression", help="Output directory")
    parser.add_argument("--method", choices=["single", "test_all"], 
                       default="test_all", help="Compression method")
    parser.add_argument("--pruning_level", type=float, default=0.10, 
                       help="Additional pruning level (0.0-0.3)")
    parser.add_argument("--quantization", choices=["float16", "int8"], 
                       default="int8", help="Quantization level")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Initialize compressor
        compressor = CombinedPruneQuantCompressor(args.model_path)
        
        if args.method == "test_all":
            # Test all compression levels
            results = compressor.test_combined_compression_levels(args.output_dir)
            
            # Generate report
            report_path = os.path.join(args.output_dir, "combined_compression_report.txt")
            compressor.generate_combined_report(results, report_path)
            print(f"\n📄 Report saved to: {report_path}")
            
            # Print summary
            print(f"\n🎯 COMBINED COMPRESSION TEST COMPLETE")
            successful_results = [r for r in results.values() if r.success]
            if successful_results:
                best_result = max(successful_results, key=lambda x: x.compression_ratio)
                print(f"🏆 Best result: {best_result.compression_ratio:.2f}x compression")
                print(f"   Total reduction: {best_result.size_reduction_percent:.1f}%")
                print(f"   Pruning: {best_result.pruning_reduction_percent:.1f}%")
                print(f"   Quantization: {best_result.quantization_reduction_percent:.1f}%")
                print(f"   Final size: {best_result.compressed_size_mb:.2f} MB")
            else:
                print("❌ No compression methods succeeded")
                return 1
        
        else:
            # Apply single compression method
            output_path = os.path.join(args.output_dir, f"model_combined_{args.quantization}.safetensors")
            
            result = compressor.apply_combined_compression(
                output_path,
                additional_pruning=args.pruning_level,
                quantization_level=args.quantization
            )
            
            if result.success:
                print(f"\n✅ Combined compression completed!")
                print(f"   Compression ratio: {result.compression_ratio:.2f}x")
                print(f"   Total reduction: {result.size_reduction_percent:.1f}%")
                print(f"   Pruning: {result.pruning_reduction_percent:.1f}%")
                print(f"   Quantization: {result.quantization_reduction_percent:.1f}%")
                print(f"   Final size: {result.compressed_size_mb:.2f} MB")
                print(f"   Output: {output_path}")
            else:
                print(f"\n❌ Combined compression failed: {result.error_message}")
                return 1
        
    except Exception as e:
        print(f"❌ Error during combined compression: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
