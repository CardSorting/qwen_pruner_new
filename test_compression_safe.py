#!/usr/bin/env python3
"""
Safe Compression Test
====================

Test compression methods using the existing worker/batch system to avoid crashes.
"""

import torch
import os
import json
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from safetensors import safe_open
from safetensors.torch import save_file

from logger import setup_logger, get_logger, LoggerMixin
from optimization_config import get_config_by_name
from batch_scheduler import SimpleBatchScheduler, BatchConfig
from memory_manager import SmartMemoryManager, MemoryConfig
from tensor_processor import TensorProcessor, TensorProcessingConfig


@dataclass
class CompressionTestResult:
    """Result of compression test."""
    success: bool
    original_size_mb: float
    compressed_size_mb: float
    compression_ratio: float
    size_reduction_percent: float
    processing_time: float
    method: str
    error_message: Optional[str] = None


class SafeCompressionTester(LoggerMixin):
    """Safe compression tester using existing infrastructure."""
    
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
        
        self.log_info(f"Safe Compression Tester initialized for: {model_path}")
        self.log_info(f"Original model size: {self.original_size_mb:.2f} MB")
        self.log_info(f"Memory budget: {self.config.memory_budget_gb}GB")
    
    def test_int8_quantization(self, output_path: str) -> CompressionTestResult:
        """Test INT8 quantization with safe batch processing."""
        self.log_info("🔢 Testing INT8 quantization with safe batch processing...")
        
        start_time = time.time()
        
        try:
            with self.memory_manager.memory_context("INT8_Quantization_Test"):
                # Get tensor keys first (lightweight operation)
                tensor_keys = []
                with safe_open(self.model_path, framework='pt', device='cpu') as f:
                    tensor_keys = list(f.keys())
                
                self.log_info(f"📊 Found {len(tensor_keys)} tensors to process")
                
                # Create small batches for safe processing
                batch_size = min(50, max(1, len(tensor_keys) // 10))  # Small batches, minimum 1
                batches = self.batch_scheduler.create_smart_batches(tensor_keys, {}, batch_size)
                
                # Fallback if batch scheduler returns empty batches
                if not batches:
                    # Create simple batches manually
                    batches = [tensor_keys[i:i + batch_size] for i in range(0, len(tensor_keys), batch_size)]
                
                self.log_info(f"📦 Processing in {len(batches)} batches of size {batch_size}")
                
                # Process batches safely
                processed_tensors = {}
                for i, batch in enumerate(batches):
                    batch_start_time = time.time()
                    
                    # Process batch
                    batch_tensors = self._process_quantization_batch_safe(batch)
                    processed_tensors.update(batch_tensors)
                    
                    # Aggressive memory cleanup
                    self.memory_manager.smart_cleanup()
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    
                    # Progress logging
                    progress = (i + 1) / len(batches) * 100
                    batch_time = time.time() - batch_start_time
                    self.log_info(f"📊 Progress: {progress:.1f}% ({i+1}/{len(batches)}) - Batch time: {batch_time:.2f}s")
                    
                    # Memory check
                    memory_usage = self.memory_manager._get_memory_usage()
                    if memory_usage > self.config.memory_budget_gb * 0.9:  # 90% threshold
                        self.log_warning(f"⚠️ High memory usage: {memory_usage:.2f}GB")
                        self.memory_manager.emergency_cleanup()
                
                # Save quantized model
                self.log_info("💾 Saving quantized model...")
                save_file(processed_tensors, output_path)
                
                # Calculate results
                compressed_size_mb = os.path.getsize(output_path) / (1024 * 1024)
                compression_ratio = self.original_size_mb / compressed_size_mb
                size_reduction_percent = (1 - compressed_size_mb / self.original_size_mb) * 100
                processing_time = time.time() - start_time
                
                self.log_info(f"✅ INT8 quantization test completed successfully!")
                self.log_info(f"   Compression ratio: {compression_ratio:.2f}x")
                self.log_info(f"   Size reduction: {size_reduction_percent:.1f}%")
                self.log_info(f"   Final size: {compressed_size_mb:.2f} MB")
                self.log_info(f"   Processing time: {processing_time:.2f}s")
                
                return CompressionTestResult(
                    success=True,
                    original_size_mb=self.original_size_mb,
                    compressed_size_mb=compressed_size_mb,
                    compression_ratio=compression_ratio,
                    size_reduction_percent=size_reduction_percent,
                    processing_time=processing_time,
                    method="int8_quantization"
                )
                
        except Exception as e:
            self.log_error(f"INT8 quantization test failed: {e}")
            import traceback
            self.log_error(f"Traceback: {traceback.format_exc()}")
            
            return CompressionTestResult(
                success=False,
                original_size_mb=self.original_size_mb,
                compressed_size_mb=self.original_size_mb,
                compression_ratio=1.0,
                size_reduction_percent=0.0,
                processing_time=time.time() - start_time,
                method="int8_quantization",
                error_message=str(e)
            )
    
    def _process_quantization_batch_safe(self, batch_keys: List[str]) -> Dict[str, torch.Tensor]:
        """Process a batch of tensors for quantization safely."""
        batch_tensors = {}
        
        try:
            with safe_open(self.model_path, framework='pt', device='cpu') as f:
                for key in batch_keys:
                    tensor = f.get_tensor(key)
                    
                    # Convert to INT8
                    if tensor.dtype == torch.float16 or tensor.dtype == torch.float32:
                        # Scale to INT8 range
                        tensor_min = tensor.min()
                        tensor_max = tensor.max()
                        
                        # Avoid division by zero
                        if tensor_max == tensor_min:
                            # All values are the same, use simple conversion
                            quantized = torch.zeros_like(tensor, dtype=torch.uint8)
                            scale = torch.tensor(1.0, dtype=torch.float32)
                            zero_point = torch.tensor(0.0, dtype=torch.float32)
                        else:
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
                        
        except Exception as e:
            self.log_error(f"Error processing batch: {e}")
            raise
        
        return batch_tensors
    
    def test_float16_conversion(self, output_path: str) -> CompressionTestResult:
        """Test float16 conversion with safe batch processing."""
        self.log_info("🔢 Testing float16 conversion with safe batch processing...")
        
        start_time = time.time()
        
        try:
            with self.memory_manager.memory_context("Float16_Conversion_Test"):
                # Get tensor keys first
                tensor_keys = []
                with safe_open(self.model_path, framework='pt', device='cpu') as f:
                    tensor_keys = list(f.keys())
                
                self.log_info(f"📊 Found {len(tensor_keys)} tensors to process")
                
                # Create small batches
                batch_size = min(100, max(1, len(tensor_keys) // 10))
                batches = self.batch_scheduler.create_smart_batches(tensor_keys, {}, batch_size)
                
                # Fallback if batch scheduler returns empty batches
                if not batches:
                    # Create simple batches manually
                    batches = [tensor_keys[i:i + batch_size] for i in range(0, len(tensor_keys), batch_size)]
                
                self.log_info(f"📦 Processing in {len(batches)} batches of size {batch_size}")
                
                # Process batches safely
                processed_tensors = {}
                for i, batch in enumerate(batches):
                    batch_tensors = self._process_float16_batch_safe(batch)
                    processed_tensors.update(batch_tensors)
                    
                    # Memory cleanup
                    self.memory_manager.smart_cleanup()
                    
                    # Progress logging
                    if len(batches) > 10 and i % (len(batches) // 10) == 0:
                        progress = (i + 1) / len(batches) * 100
                        self.log_info(f"📊 Float16 progress: {progress:.1f}% ({i+1}/{len(batches)})")
                
                # Save converted model
                save_file(processed_tensors, output_path)
                
                # Calculate results
                compressed_size_mb = os.path.getsize(output_path) / (1024 * 1024)
                compression_ratio = self.original_size_mb / compressed_size_mb
                size_reduction_percent = (1 - compressed_size_mb / self.original_size_mb) * 100
                processing_time = time.time() - start_time
                
                self.log_info(f"✅ Float16 conversion test completed successfully!")
                self.log_info(f"   Compression ratio: {compression_ratio:.2f}x")
                self.log_info(f"   Size reduction: {size_reduction_percent:.1f}%")
                self.log_info(f"   Final size: {compressed_size_mb:.2f} MB")
                
                return CompressionTestResult(
                    success=True,
                    original_size_mb=self.original_size_mb,
                    compressed_size_mb=compressed_size_mb,
                    compression_ratio=compression_ratio,
                    size_reduction_percent=size_reduction_percent,
                    processing_time=processing_time,
                    method="float16_conversion"
                )
                
        except Exception as e:
            self.log_error(f"Float16 conversion test failed: {e}")
            return CompressionTestResult(
                success=False,
                original_size_mb=self.original_size_mb,
                compressed_size_mb=self.original_size_mb,
                compression_ratio=1.0,
                size_reduction_percent=0.0,
                processing_time=time.time() - start_time,
                method="float16_conversion",
                error_message=str(e)
            )
    
    def _process_float16_batch_safe(self, batch_keys: List[str]) -> Dict[str, torch.Tensor]:
        """Process a batch of tensors for float16 conversion safely."""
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


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Safe Model Compression Test")
    parser.add_argument("--model_path", required=True, help="Path to the model file")
    parser.add_argument("--output_dir", default="./compression_test", help="Output directory")
    parser.add_argument("--method", choices=["int8", "float16", "both"], 
                       default="int8", help="Compression method to test")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Initialize tester
        tester = SafeCompressionTester(args.model_path)
        
        results = {}
        
        if args.method in ["int8", "both"]:
            print("\n🧪 Testing INT8 quantization...")
            int8_path = os.path.join(args.output_dir, "model_int8.safetensors")
            int8_result = tester.test_int8_quantization(int8_path)
            results["int8"] = int8_result
            
            if int8_result.success:
                print(f"✅ INT8 quantization successful!")
                print(f"   Compression ratio: {int8_result.compression_ratio:.2f}x")
                print(f"   Size reduction: {int8_result.size_reduction_percent:.1f}%")
                print(f"   Final size: {int8_result.compressed_size_mb:.2f} MB")
            else:
                print(f"❌ INT8 quantization failed: {int8_result.error_message}")
        
        if args.method in ["float16", "both"]:
            print("\n🧪 Testing float16 conversion...")
            float16_path = os.path.join(args.output_dir, "model_float16.safetensors")
            float16_result = tester.test_float16_conversion(float16_path)
            results["float16"] = float16_result
            
            if float16_result.success:
                print(f"✅ Float16 conversion successful!")
                print(f"   Compression ratio: {float16_result.compression_ratio:.2f}x")
                print(f"   Size reduction: {float16_result.size_reduction_percent:.1f}%")
                print(f"   Final size: {float16_result.compressed_size_mb:.2f} MB")
            else:
                print(f"❌ Float16 conversion failed: {float16_result.error_message}")
        
        # Save results
        results_path = os.path.join(args.output_dir, "compression_test_results.json")
        with open(results_path, 'w') as f:
            json.dump({
                'original_size_mb': tester.original_size_mb,
                'results': {
                    method: {
                        'success': result.success,
                        'compression_ratio': result.compression_ratio,
                        'size_reduction_percent': result.size_reduction_percent,
                        'compressed_size_mb': result.compressed_size_mb,
                        'processing_time': result.processing_time,
                        'error_message': result.error_message
                    } for method, result in results.items()
                },
                'test_timestamp': time.time()
            }, f, indent=2)
        
        print(f"\n💾 Test results saved to: {results_path}")
        
        # Summary
        successful_results = [r for r in results.values() if r.success]
        if successful_results:
            best_result = max(successful_results, key=lambda x: x.compression_ratio)
            print(f"\n🏆 BEST COMPRESSION RESULT:")
            print(f"   Method: {best_result.method}")
            print(f"   Compression ratio: {best_result.compression_ratio:.2f}x")
            print(f"   Size reduction: {best_result.size_reduction_percent:.1f}%")
            print(f"   Final size: {best_result.compressed_size_mb:.2f} MB")
        else:
            print("\n❌ No compression methods succeeded")
            return 1
        
    except Exception as e:
        print(f"❌ Error during compression test: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
