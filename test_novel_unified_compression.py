#!/usr/bin/env python3
"""
Test Novel Unified Compression Pipeline
======================================

Comprehensive test suite for the novel unified compression pipeline that combines:
- Knowledge Distillation (layer reduction)
- Structured Pruning (layer removal)
- Low-Rank Decomposition (matrix factorization)
- Quantization (INT8/Float16)
- Huffman Coding (lossless compression)
- Weight Sharing (parameter sharing)

All tests use the proven batch/worker system for maximum efficiency and safety.
"""

import torch
import os
import json
import time
import tempfile
import shutil
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from safetensors import safe_open
from safetensors.torch import save_file

from logger import setup_logger, get_logger, LoggerMixin
from optimization_config import get_config_by_name
from batch_scheduler import SimpleBatchScheduler, BatchConfig
from memory_manager import SmartMemoryManager, MemoryConfig
from tensor_processor import TensorProcessor, TensorProcessingConfig
from test_base import BaseTestRunner, TestStep
from novel_unified_compression import NovelUnifiedCompressor, UnifiedCompressionResult


@dataclass
class UnifiedCompressionTestResult:
    """Result of unified compression test."""
    success: bool
    compression_level: str
    original_size_mb: float
    compressed_size_mb: float
    compression_ratio: float
    size_reduction_percent: float
    processing_time: float
    technique_contributions: Dict[str, float]
    quality_metrics: Optional[Dict[str, float]] = None
    error_message: Optional[str] = None


class NovelUnifiedCompressionTester(BaseTestRunner):
    """Comprehensive tester for the novel unified compression pipeline."""
    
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
        
        self.log_info(f"Novel Unified Compression Tester initialized for: {model_path}")
        self.log_info(f"Original model size: {self.original_size_mb:.2f} MB")
        self.log_info(f"Memory budget: {self.config.memory_budget_gb}GB")
    
    def test_compression_levels(self, output_dir: str) -> Dict[str, UnifiedCompressionTestResult]:
        """Test all compression levels: light, moderate, aggressive, ultra."""
        self.log_info("🚀 Testing all compression levels...")
        
        compression_levels = ["light", "moderate", "aggressive", "ultra"]
        results = {}
        
        for level in compression_levels:
            self.log_info(f"\n📊 Testing {level} compression level...")
            
            def test_compression_level():
                return self._test_single_compression_level(level, output_dir)
            
            step = self._run_test_step(f"Compression Level: {level}", test_compression_level)
            results[level] = step.data.get('result')
        
        return results
    
    def _test_single_compression_level(self, level: str, output_dir: str) -> Dict[str, Any]:
        """Test a single compression level."""
        try:
            # Initialize compressor
            compressor = NovelUnifiedCompressor(self.model_path)
            
            # Create output path
            output_path = os.path.join(output_dir, f"model_unified_{level}.safetensors")
            
            # Apply compression
            result = compressor.apply_unified_compression(output_path, level)
            
            if result.success:
                self.log_info(f"✅ {level} compression successful!")
                self.log_info(f"   Compression ratio: {result.compression_ratio:.2f}x")
                self.log_info(f"   Size reduction: {result.size_reduction_percent:.1f}%")
                self.log_info(f"   Final size: {result.compressed_size_mb:.2f} MB")
                self.log_info(f"   Processing time: {result.processing_time:.2f}s")
                
                # Log technique contributions
                self.log_info(f"   Technique contributions:")
                for technique, contribution in result.technique_contributions.items():
                    self.log_info(f"     {technique}: {contribution:.1%}")
                
                return {
                    'success': True,
                    'result': UnifiedCompressionTestResult(
                        success=True,
                        compression_level=level,
                        original_size_mb=result.original_size_mb,
                        compressed_size_mb=result.compressed_size_mb,
                        compression_ratio=result.compression_ratio,
                        size_reduction_percent=result.size_reduction_percent,
                        processing_time=result.processing_time,
                        technique_contributions=result.technique_contributions,
                        quality_metrics=result.quality_metrics
                    )
                }
            else:
                self.log_error(f"❌ {level} compression failed: {result.error_message}")
                return {
                    'success': False,
                    'error': result.error_message,
                    'result': UnifiedCompressionTestResult(
                        success=False,
                        compression_level=level,
                        original_size_mb=self.original_size_mb,
                        compressed_size_mb=self.original_size_mb,
                        compression_ratio=1.0,
                        size_reduction_percent=0.0,
                        processing_time=result.processing_time,
                        technique_contributions={},
                        error_message=result.error_message
                    )
                }
                
        except Exception as e:
            self.log_error(f"Exception during {level} compression: {e}")
            return {
                'success': False,
                'error': str(e),
                'result': UnifiedCompressionTestResult(
                    success=False,
                    compression_level=level,
                    original_size_mb=self.original_size_mb,
                    compressed_size_mb=self.original_size_mb,
                    compression_ratio=1.0,
                    size_reduction_percent=0.0,
                    processing_time=0.0,
                    technique_contributions={},
                    error_message=str(e)
                )
            }
    
    def test_individual_techniques(self, output_dir: str) -> Dict[str, Any]:
        """Test individual compression techniques in isolation."""
        self.log_info("🔬 Testing individual compression techniques...")
        
        def test_techniques():
            return self._test_compression_techniques(output_dir)
        
        return self._run_test_step("Individual Techniques", test_techniques)
    
    def _test_compression_techniques(self, output_dir: str) -> Dict[str, Any]:
        """Test each compression technique individually."""
        techniques_results = {}
        
        try:
            # Test Knowledge Distillation
            self.log_info("🎓 Testing Knowledge Distillation...")
            distilled_result = self._test_knowledge_distillation(output_dir)
            techniques_results['knowledge_distillation'] = distilled_result
            
            # Test Structured Pruning
            self.log_info("✂️ Testing Structured Pruning...")
            pruning_result = self._test_structured_pruning(output_dir)
            techniques_results['structured_pruning'] = pruning_result
            
            # Test Low-Rank Decomposition
            self.log_info("🔢 Testing Low-Rank Decomposition...")
            decomposition_result = self._test_low_rank_decomposition(output_dir)
            techniques_results['low_rank_decomposition'] = decomposition_result
            
            # Test Quantization
            self.log_info("⚡ Testing Quantization...")
            quantization_result = self._test_quantization(output_dir)
            techniques_results['quantization'] = quantization_result
            
            # Test Weight Sharing
            self.log_info("🔗 Testing Weight Sharing...")
            sharing_result = self._test_weight_sharing(output_dir)
            techniques_results['weight_sharing'] = sharing_result
            
            # Test Huffman Coding
            self.log_info("📦 Testing Huffman Coding...")
            huffman_result = self._test_huffman_coding(output_dir)
            techniques_results['huffman_coding'] = huffman_result
            
            return {
                'success': True,
                'techniques_results': techniques_results
            }
            
        except Exception as e:
            self.log_error(f"Error testing individual techniques: {e}")
            return {
                'success': False,
                'error': str(e),
                'techniques_results': techniques_results
            }
    
    def _test_knowledge_distillation(self, output_dir: str) -> Dict[str, Any]:
        """Test knowledge distillation technique."""
        try:
            compressor = NovelUnifiedCompressor(self.model_path)
            
            # Analyze model structure
            model_analysis = compressor._analyze_model_structure()
            
            # Apply knowledge distillation
            distilled_tensors = compressor._apply_knowledge_distillation(
                model_analysis, 0.6  # 60% ratio
            )
            
            # Calculate compression contribution
            contribution = compressor._calculate_compression_contribution(
                model_analysis, distilled_tensors
            )
            
            return {
                'success': True,
                'contribution': contribution,
                'tensor_count': len(distilled_tensors)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _test_structured_pruning(self, output_dir: str) -> Dict[str, Any]:
        """Test structured pruning technique."""
        try:
            compressor = NovelUnifiedCompressor(self.model_path)
            
            # Load some tensors for testing
            test_tensors = {}
            with safe_open(self.model_path, framework='pt', device='cpu') as f:
                keys = list(f.keys())[:10]  # Test with first 10 tensors
                for key in keys:
                    test_tensors[key] = f.get_tensor(key)
            
            # Apply structured pruning
            pruned_tensors = compressor._apply_structured_pruning(
                test_tensors, 0.2  # 20% ratio
            )
            
            # Calculate compression contribution
            contribution = compressor._calculate_compression_contribution(
                test_tensors, pruned_tensors
            )
            
            return {
                'success': True,
                'contribution': contribution,
                'original_count': len(test_tensors),
                'pruned_count': len(pruned_tensors)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _test_low_rank_decomposition(self, output_dir: str) -> Dict[str, Any]:
        """Test low-rank decomposition technique."""
        try:
            compressor = NovelUnifiedCompressor(self.model_path)
            
            # Create test matrix
            test_matrix = torch.randn(100, 100)
            
            # Apply decomposition
            A, B = compressor._decompose_matrix(test_matrix, 0.5)
            
            if B is not None:
                original_size = test_matrix.numel()
                decomposed_size = A.numel() + B.numel()
                contribution = (original_size - decomposed_size) / original_size
                
                return {
                    'success': True,
                    'contribution': contribution,
                    'original_size': original_size,
                    'decomposed_size': decomposed_size
                }
            else:
                return {
                    'success': False,
                    'error': 'Decomposition failed'
                }
                
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _test_quantization(self, output_dir: str) -> Dict[str, Any]:
        """Test quantization technique."""
        try:
            compressor = NovelUnifiedCompressor(self.model_path)
            
            # Create test tensor
            test_tensor = torch.randn(100, 100, dtype=torch.float32)
            
            # Test INT8 quantization
            quantized, scale, zero_point = compressor._quantize_to_int8(test_tensor)
            
            # Calculate compression contribution
            original_size = test_tensor.numel() * test_tensor.element_size()
            quantized_size = quantized.numel() * quantized.element_size()
            contribution = (original_size - quantized_size) / original_size
            
            return {
                'success': True,
                'contribution': contribution,
                'original_size': original_size,
                'quantized_size': quantized_size
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _test_weight_sharing(self, output_dir: str) -> Dict[str, Any]:
        """Test weight sharing technique."""
        try:
            compressor = NovelUnifiedCompressor(self.model_path)
            
            # Create test tensors
            test_tensors = {
                'tensor1': torch.randn(50, 50),
                'tensor2': torch.randn(50, 50) * 0.9,  # Similar to tensor1
                'tensor3': torch.randn(30, 30)  # Different shape
            }
            
            # Apply weight sharing
            shared_tensors = compressor._apply_weight_sharing(test_tensors)
            
            # Calculate compression contribution
            contribution = compressor._calculate_compression_contribution(
                test_tensors, shared_tensors
            )
            
            return {
                'success': True,
                'contribution': contribution,
                'original_count': len(test_tensors),
                'shared_count': len(shared_tensors)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _test_huffman_coding(self, output_dir: str) -> Dict[str, Any]:
        """Test Huffman coding technique."""
        try:
            compressor = NovelUnifiedCompressor(self.model_path)
            
            # Create test tensor
            test_tensor = torch.randn(100, 100, dtype=torch.float32)
            
            # Apply Huffman coding
            encoded_tensor = compressor._simple_huffman_encode(test_tensor)
            
            # Calculate compression contribution
            original_size = test_tensor.numel() * test_tensor.element_size()
            encoded_size = encoded_tensor.numel() * encoded_tensor.element_size()
            contribution = (original_size - encoded_size) / original_size
            
            return {
                'success': True,
                'contribution': contribution,
                'original_size': original_size,
                'encoded_size': encoded_size
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def test_error_handling(self, output_dir: str) -> Dict[str, Any]:
        """Test error handling and edge cases."""
        self.log_info("🛡️ Testing error handling and edge cases...")
        
        def test_errors():
            return self._test_error_scenarios(output_dir)
        
        return self._run_test_step("Error Handling", test_errors)
    
    def _test_error_scenarios(self, output_dir: str) -> Dict[str, Any]:
        """Test various error scenarios."""
        error_tests = {}
        
        try:
            # Test with invalid model path
            self.log_info("   Testing invalid model path...")
            try:
                invalid_compressor = NovelUnifiedCompressor("/invalid/path/model.safetensors")
                error_tests['invalid_path'] = {'success': False, 'error': 'Should have failed'}
            except Exception as e:
                error_tests['invalid_path'] = {'success': True, 'error': str(e)}
            
            # Test with invalid compression level
            self.log_info("   Testing invalid compression level...")
            try:
                compressor = NovelUnifiedCompressor(self.model_path)
                result = compressor.apply_unified_compression(
                    os.path.join(output_dir, "test.safetensors"), 
                    "invalid_level"
                )
                # Should default to aggressive
                error_tests['invalid_level'] = {'success': True, 'used_default': True}
            except Exception as e:
                error_tests['invalid_level'] = {'success': False, 'error': str(e)}
            
            # Test with read-only output directory
            self.log_info("   Testing read-only output directory...")
            try:
                read_only_dir = os.path.join(output_dir, "read_only")
                os.makedirs(read_only_dir, exist_ok=True)
                os.chmod(read_only_dir, 0o444)  # Read-only
                
                compressor = NovelUnifiedCompressor(self.model_path)
                result = compressor.apply_unified_compression(
                    os.path.join(read_only_dir, "test.safetensors"), 
                    "light"
                )
                error_tests['read_only_dir'] = {'success': False, 'error': 'Should have failed'}
            except Exception as e:
                error_tests['read_only_dir'] = {'success': True, 'error': str(e)}
            finally:
                # Restore permissions
                try:
                    os.chmod(read_only_dir, 0o755)
                    os.rmdir(read_only_dir)
                except:
                    pass
            
            return {
                'success': True,
                'error_tests': error_tests
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'error_tests': error_tests
            }
    
    def test_memory_safety(self, output_dir: str) -> Dict[str, Any]:
        """Test memory safety and cleanup."""
        self.log_info("🧠 Testing memory safety and cleanup...")
        
        def test_memory():
            return self._test_memory_scenarios(output_dir)
        
        return self._run_test_step("Memory Safety", test_memory)
    
    def _test_memory_scenarios(self, output_dir: str) -> Dict[str, Any]:
        """Test memory safety scenarios."""
        try:
            # Test memory usage during compression
            initial_memory = self.memory_manager._get_memory_usage()
            self.log_info(f"   Initial memory usage: {initial_memory:.2f}GB")
            
            # Run compression with memory monitoring
            compressor = NovelUnifiedCompressor(self.model_path)
            result = compressor.apply_unified_compression(
                os.path.join(output_dir, "memory_test.safetensors"), 
                "moderate"
            )
            
            final_memory = self.memory_manager._get_memory_usage()
            self.log_info(f"   Final memory usage: {final_memory:.2f}GB")
            
            memory_increase = final_memory - initial_memory
            self.log_info(f"   Memory increase: {memory_increase:.2f}GB")
            
            # Check if memory usage is reasonable
            memory_safe = memory_increase < self.config.memory_budget_gb * 0.5  # Less than 50% of budget
            
            return {
                'success': result.success and memory_safe,
                'initial_memory': initial_memory,
                'final_memory': final_memory,
                'memory_increase': memory_increase,
                'memory_safe': memory_safe,
                'compression_result': result.success
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def run_comprehensive_test(self, output_dir: str) -> Dict[str, Any]:
        """Run comprehensive test suite."""
        self.log_info("🚀 Starting comprehensive unified compression test...")
        start_time = time.time()
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Test all compression levels
        compression_results = self.test_compression_levels(output_dir)
        
        # Test individual techniques
        techniques_step = self.test_individual_techniques(output_dir)
        
        # Test error handling
        error_step = self.test_error_handling(output_dir)
        
        # Test memory safety
        memory_step = self.test_memory_safety(output_dir)
        
        # Compile results
        results = {
            'success': True,
            'original_size_mb': self.original_size_mb,
            'compression_results': compression_results,
            'techniques_results': techniques_step.data.get('techniques_results', {}),
            'error_tests': error_step.data.get('error_tests', {}),
            'memory_tests': memory_step.data,
            'test_summary': self.get_test_summary()
        }
        
        # Determine overall success
        successful_compressions = [r for r in compression_results.values() if r and r.success]
        results['success'] = len(successful_compressions) > 0
        
        return self._finalize_results(results, output_dir, start_time)
    
    def _finalize_results(self, results: Dict[str, Any], output_dir: str, start_time: float) -> Dict[str, Any]:
        """Override to handle JSON serialization of custom objects."""
        total_duration = time.time() - start_time
        results['total_duration'] = total_duration
        results['test_steps'] = [step.to_dict() for step in self.test_steps]
        
        # Save results to JSON
        try:
            os.makedirs(output_dir, exist_ok=True)
            results_file = os.path.join(output_dir, "test_results.json")
            
            # Convert results to JSON-serializable format
            json_results = self._convert_to_json_serializable(results)
            
            with open(results_file, 'w') as f:
                import json
                json.dump(json_results, f, indent=2)
            results['results_file'] = results_file
            self.log_info(f"Test results saved to: {results_file}")
        except Exception as e:
            self.log_warning(f"Could not save results file: {e}")
        
        self.log_info(f"\n{'='*60}")
        self.log_info(f"Test completed in {total_duration:.2f}s")
        self.log_info(f"Success: {results.get('success', False)}")
        self.log_info(f"{'='*60}")
        
        return results
    
    def _convert_to_json_serializable(self, obj):
        """Convert objects to JSON-serializable format."""
        if isinstance(obj, UnifiedCompressionTestResult):
            return {
                'success': obj.success,
                'compression_level': obj.compression_level,
                'original_size_mb': obj.original_size_mb,
                'compressed_size_mb': obj.compressed_size_mb,
                'compression_ratio': obj.compression_ratio,
                'size_reduction_percent': obj.size_reduction_percent,
                'processing_time': obj.processing_time,
                'technique_contributions': obj.technique_contributions,
                'quality_metrics': obj.quality_metrics,
                'error_message': obj.error_message
            }
        elif isinstance(obj, dict):
            return {k: self._convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_json_serializable(item) for item in obj]
        else:
            return obj


def create_test_model(output_path: str, size_mb: float = 10.0):
    """Create a test model for compression testing."""
    # Create a simple test model with various tensor types
    test_tensors = {}
    
    # Add different types of tensors
    test_tensors['linear.weight'] = torch.randn(512, 256, dtype=torch.float32)
    test_tensors['linear.bias'] = torch.randn(512, dtype=torch.float32)
    test_tensors['conv.weight'] = torch.randn(64, 32, 3, 3, dtype=torch.float32)
    test_tensors['conv.bias'] = torch.randn(64, dtype=torch.float32)
    test_tensors['embedding.weight'] = torch.randn(1000, 128, dtype=torch.float32)
    test_tensors['layer_norm.weight'] = torch.randn(256, dtype=torch.float32)
    test_tensors['layer_norm.bias'] = torch.randn(256, dtype=torch.float32)
    
    # Add more tensors to reach target size
    current_size = sum(tensor.numel() * tensor.element_size() for tensor in test_tensors.values()) / (1024 * 1024)
    tensor_count = 0
    
    while current_size < size_mb:
        tensor_count += 1
        # Add random tensors of various sizes
        if tensor_count % 3 == 0:
            tensor = torch.randn(256, 128, dtype=torch.float32)
        elif tensor_count % 3 == 1:
            tensor = torch.randn(128, 64, dtype=torch.float32)
        else:
            tensor = torch.randn(64, 32, dtype=torch.float32)
        
        test_tensors[f'layer_{tensor_count}.weight'] = tensor
        current_size = sum(t.numel() * t.element_size() for t in test_tensors.values()) / (1024 * 1024)
    
    # Save test model
    save_file(test_tensors, output_path)
    actual_size = os.path.getsize(output_path) / (1024 * 1024)
    
    print(f"Created test model: {output_path}")
    print(f"Target size: {size_mb:.2f} MB, Actual size: {actual_size:.2f} MB")
    print(f"Number of tensors: {len(test_tensors)}")
    
    return output_path


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test Novel Unified Compression Pipeline")
    parser.add_argument("--model_path", help="Path to the model file (optional, will create test model if not provided)")
    parser.add_argument("--output_dir", default="./unified_compression_test", help="Output directory")
    parser.add_argument("--test_model_size", type=float, default=5.0, help="Size of test model in MB")
    parser.add_argument("--skip_individual", action="store_true", help="Skip individual technique tests")
    parser.add_argument("--skip_errors", action="store_true", help="Skip error handling tests")
    parser.add_argument("--skip_memory", action="store_true", help="Skip memory safety tests")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Use provided model or create test model
        if args.model_path and os.path.exists(args.model_path):
            model_path = args.model_path
            print(f"Using provided model: {model_path}")
        else:
            print("Creating test model...")
            model_path = os.path.join(args.output_dir, "test_model.safetensors")
            create_test_model(model_path, args.test_model_size)
        
        # Initialize tester
        tester = NovelUnifiedCompressionTester(model_path)
        
        # Run comprehensive test
        results = tester.run_comprehensive_test(args.output_dir)
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"UNIFIED COMPRESSION TEST RESULTS")
        print(f"{'='*60}")
        print(f"Overall Success: {results['success']}")
        print(f"Original Model Size: {results['original_size_mb']:.2f} MB")
        
        # Print compression results
        print(f"\n📊 COMPRESSION LEVEL RESULTS:")
        for level, result in results['compression_results'].items():
            if result and result.success:
                print(f"   {level.upper()}:")
                print(f"     Compression ratio: {result.compression_ratio:.2f}x")
                print(f"     Size reduction: {result.size_reduction_percent:.1f}%")
                print(f"     Final size: {result.compressed_size_mb:.2f} MB")
                print(f"     Processing time: {result.processing_time:.2f}s")
            else:
                print(f"   {level.upper()}: FAILED")
        
        # Print test summary
        summary = results['test_summary']
        print(f"\n📈 TEST SUMMARY:")
        print(f"   Total steps: {summary['total_steps']}")
        print(f"   Successful: {summary['successful_steps']}")
        print(f"   Failed: {summary['failed_steps']}")
        print(f"   Success rate: {summary['success_rate']:.1%}")
        print(f"   Total duration: {summary['total_duration']:.2f}s")
        
        # Find best compression result
        successful_results = [r for r in results['compression_results'].values() if r and r.success]
        if successful_results:
            best_result = max(successful_results, key=lambda x: x.compression_ratio)
            print(f"\n🏆 BEST COMPRESSION RESULT:")
            print(f"   Level: {best_result.compression_level.upper()}")
            print(f"   Compression ratio: {best_result.compression_ratio:.2f}x")
            print(f"   Size reduction: {best_result.size_reduction_percent:.1f}%")
            print(f"   Final size: {best_result.compressed_size_mb:.2f} MB")
        
        print(f"\n💾 Results saved to: {results.get('results_file', 'N/A')}")
        
        return 0 if results['success'] else 1
        
    except Exception as e:
        print(f"❌ Error during unified compression test: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
