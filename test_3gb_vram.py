#!/usr/bin/env python3
"""
Test Script for SDXL 3GB VRAM Optimizations
===========================================

Comprehensive testing of SDXL pruning and inference optimizations for 3GB VRAM systems.
"""

import os
import sys
import torch
import time
import argparse
from typing import Dict, Any, List

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sdxl_pruner import SDXLPruner
from sdxl_config import create_sdxl_presets, get_sdxl_preset_descriptions
from sdxl_3gb_inference import SDXL3GBInferencePipeline
from logger import setup_logger, get_logger
from memory_utils import MemoryUtils


class SDXL3GBVRAMTester:
    """Comprehensive tester for SDXL 3GB VRAM optimizations."""
    
    def __init__(self):
        setup_logger()
        self.logger = get_logger()
        self.memory_utils = MemoryUtils()
        
        # Test configurations
        self.test_prompts = [
            "a beautiful landscape with mountains and trees",
            "a futuristic city with flying cars",
            "a portrait of a cat wearing a hat",
            "abstract art with vibrant colors"
        ]
        
        self.logger.info("SDXL 3GB VRAM Tester initialized")
    
    def test_pruning_presets(self, model_path: str, output_dir: str = "test_outputs") -> Dict[str, Any]:
        """Test different pruning presets for 3GB VRAM compatibility."""
        self.logger.info("Testing pruning presets for 3GB VRAM...")
        
        results = {}
        presets = create_sdxl_presets()
        
        # Focus on 3GB VRAM presets
        target_presets = ['sdxl_3gb_vram', 'sdxl_extreme_3gb', 'sdxl_memory']
        
        for preset_name in target_presets:
            if preset_name not in presets:
                continue
                
            self.logger.info(f"Testing preset: {preset_name}")
            
            try:
                # Initialize pruner
                pruner = SDXLPruner(model_path)
                
                # Get preset configuration
                config = presets[preset_name]
                
                # Create output path
                output_path = os.path.join(output_dir, f"{preset_name}_pruned")
                os.makedirs(output_path, exist_ok=True)
                
                # Monitor memory before pruning
                memory_before = self._get_memory_usage()
                
                # Perform pruning
                start_time = time.time()
                result = pruner.prune_model(config, output_path, use_dummy_model=True)
                pruning_time = time.time() - start_time
                
                # Monitor memory after pruning
                memory_after = self._get_memory_usage()
                
                if result.success:
                    results[preset_name] = {
                        'success': True,
                        'pruning_time': pruning_time,
                        'compression_ratio': result.metrics.get('compression_ratio', 1.0),
                        'sparsity_achieved': result.metrics.get('sparsity_achieved', 0.0),
                        'memory_before_gb': memory_before,
                        'memory_after_gb': memory_after,
                        'memory_delta_gb': memory_after - memory_before,
                        'target_memory_gb': config.target_memory_gb,
                        'optimizations_applied': result.metrics.get('optimizations_applied', [])
                    }
                    
                    self.logger.info(f"✓ {preset_name}: {result.metrics.get('sparsity_achieved', 0.0)*100:.1f}% sparsity, "
                                   f"{result.metrics.get('compression_ratio', 1.0):.2f}x compression")
                else:
                    results[preset_name] = {
                        'success': False,
                        'error': result.error_message,
                        'pruning_time': pruning_time
                    }
                    self.logger.error(f"✗ {preset_name}: {result.error_message}")
                
            except Exception as e:
                results[preset_name] = {
                    'success': False,
                    'error': str(e),
                    'pruning_time': 0
                }
                self.logger.error(f"✗ {preset_name}: Exception - {e}")
        
        return results
    
    def test_inference_pipeline(self, model_path: str) -> Dict[str, Any]:
        """Test the 3GB VRAM inference pipeline."""
        self.logger.info("Testing 3GB VRAM inference pipeline...")
        
        results = {
            'pipeline_load_success': False,
            'generation_tests': {},
            'memory_benchmark': {},
            'errors': []
        }
        
        try:
            # Initialize pipeline
            pipeline = SDXL3GBInferencePipeline(model_path)
            
            # Test pipeline loading
            memory_before_load = self._get_memory_usage()
            load_success = pipeline.load_pipeline()
            memory_after_load = self._get_memory_usage()
            
            results['pipeline_load_success'] = load_success
            results['memory_before_load_gb'] = memory_before_load
            results['memory_after_load_gb'] = memory_after_load
            results['memory_load_delta_gb'] = memory_after_load - memory_before_load
            
            if not load_success:
                results['errors'].append("Failed to load pipeline")
                return results
            
            self.logger.info("✓ Pipeline loaded successfully")
            
            # Test image generation with different settings
            test_cases = [
                {'name': 'standard', 'width': 1024, 'height': 1024, 'steps': 20},
                {'name': 'reduced', 'width': 512, 'height': 512, 'steps': 15},
                {'name': 'minimal', 'width': 512, 'height': 512, 'steps': 10},
            ]
            
            for test_case in test_cases:
                self.logger.info(f"Testing generation: {test_case['name']}")
                
                try:
                    start_memory = self._get_memory_usage()
                    start_time = time.time()
                    
                    image = pipeline.generate_image(
                        prompt=self.test_prompts[0],
                        width=test_case['width'],
                        height=test_case['height'],
                        num_inference_steps=test_case['steps']
                    )
                    
                    generation_time = time.time() - start_time
                    end_memory = self._get_memory_usage()
                    
                    results['generation_tests'][test_case['name']] = {
                        'success': image is not None,
                        'generation_time': generation_time,
                        'memory_before_gb': start_memory,
                        'memory_after_gb': end_memory,
                        'memory_delta_gb': end_memory - start_memory,
                        'image_size': f"{test_case['width']}x{test_case['height']}",
                        'inference_steps': test_case['steps']
                    }
                    
                    if image is not None:
                        self.logger.info(f"✓ {test_case['name']}: {generation_time:.2f}s, "
                                       f"Memory: {start_memory:.2f}GB → {end_memory:.2f}GB")
                    else:
                        self.logger.error(f"✗ {test_case['name']}: Generation failed")
                        results['errors'].append(f"Generation failed for {test_case['name']}")
                
                except Exception as e:
                    self.logger.error(f"✗ {test_case['name']}: Exception - {e}")
                    results['generation_tests'][test_case['name']] = {
                        'success': False,
                        'error': str(e)
                    }
                    results['errors'].append(f"Exception in {test_case['name']}: {e}")
            
            # Run memory benchmark
            try:
                self.logger.info("Running memory benchmark...")
                benchmark_results = pipeline.benchmark_memory_usage(num_samples=3)
                results['memory_benchmark'] = benchmark_results
                self.logger.info(f"✓ Benchmark completed - Average memory: {benchmark_results['average_memory']:.2f}GB")
            except Exception as e:
                self.logger.error(f"✗ Memory benchmark failed: {e}")
                results['errors'].append(f"Memory benchmark failed: {e}")
            
            # Get final memory stats
            results['final_memory_stats'] = pipeline.get_memory_stats()
            
        except Exception as e:
            self.logger.error(f"Pipeline test failed: {e}")
            results['errors'].append(f"Pipeline test failed: {e}")
        
        return results
    
    def test_memory_constraints(self, model_path: str) -> Dict[str, Any]:
        """Test memory constraints and optimizations."""
        self.logger.info("Testing memory constraints...")
        
        results = {
            'gpu_memory_available_gb': 0.0,
            'estimated_model_memory_gb': 0.0,
            'memory_recommendations': [],
            'constraint_tests': {}
        }
        
        try:
            # Get GPU memory info
            if torch.cuda.is_available():
                gpu_props = torch.cuda.get_device_properties(0)
                results['gpu_memory_available_gb'] = gpu_props.total_memory / (1024**3)
                results['gpu_name'] = gpu_props.name
                self.logger.info(f"GPU: {gpu_props.name} ({results['gpu_memory_available_gb']:.2f}GB)")
            
            # Estimate model memory requirements
            # This is a rough estimation - actual SDXL models are much larger
            estimated_params = 6600000000  # ~6.6B parameters for SDXL
            results['estimated_model_memory_gb'] = (estimated_params * 4) / (1024**3)  # FP32
            results['estimated_model_memory_fp16_gb'] = (estimated_params * 2) / (1024**3)  # FP16
            
            # Get memory recommendations
            target_memory = 3.0  # GB
            current_memory = results['estimated_model_memory_gb']
            
            results['memory_recommendations'] = self.memory_utils.get_memory_recommendations(
                target_memory, current_memory
            )
            
            # Test different memory scenarios
            scenarios = [
                {'name': '3gb_target', 'target_gb': 2.8, 'description': 'Target 3GB VRAM'},
                {'name': '2gb_target', 'target_gb': 2.0, 'description': 'Extreme 2GB VRAM'},
                {'name': '1gb_target', 'target_gb': 1.0, 'description': 'Ultra-extreme 1GB VRAM'}
            ]
            
            for scenario in scenarios:
                reduction_ratio = scenario['target_gb'] / current_memory
                results['constraint_tests'][scenario['name']] = {
                    'target_gb': scenario['target_gb'],
                    'reduction_ratio': reduction_ratio,
                    'feasible': reduction_ratio > 0.1,  # At least 10% of original size
                    'description': scenario['description']
                }
                
                if reduction_ratio > 0.1:
                    self.logger.info(f"✓ {scenario['name']}: Feasible (reduction ratio: {reduction_ratio:.3f})")
                else:
                    self.logger.warning(f"⚠ {scenario['name']}: May not be feasible (reduction ratio: {reduction_ratio:.3f})")
        
        except Exception as e:
            self.logger.error(f"Memory constraint test failed: {e}")
            results['errors'] = [str(e)]
        
        return results
    
    def _get_memory_usage(self) -> float:
        """Get current GPU memory usage in GB."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated(0) / (1024**3)
        return 0.0
    
    def run_comprehensive_test(self, model_path: str, output_dir: str = "test_outputs") -> Dict[str, Any]:
        """Run comprehensive 3GB VRAM tests."""
        self.logger.info("Running comprehensive 3GB VRAM tests...")
        
        results = {
            'test_timestamp': time.time(),
            'model_path': model_path,
            'output_dir': output_dir,
            'pruning_tests': {},
            'inference_tests': {},
            'memory_tests': {},
            'summary': {}
        }
        
        try:
            # Test memory constraints
            self.logger.info("=== Testing Memory Constraints ===")
            results['memory_tests'] = self.test_memory_constraints(model_path)
            
            # Test pruning presets
            self.logger.info("=== Testing Pruning Presets ===")
            results['pruning_tests'] = self.test_pruning_presets(model_path, output_dir)
            
            # Test inference pipeline
            self.logger.info("=== Testing Inference Pipeline ===")
            results['inference_tests'] = self.test_inference_pipeline(model_path)
            
            # Generate summary
            results['summary'] = self._generate_test_summary(results)
            
            self.logger.info("=== Test Summary ===")
            self._print_test_summary(results['summary'])
            
        except Exception as e:
            self.logger.error(f"Comprehensive test failed: {e}")
            results['error'] = str(e)
        
        return results
    
    def _generate_test_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate test summary."""
        summary = {
            'total_tests': 0,
            'successful_tests': 0,
            'failed_tests': 0,
            'memory_usage_analysis': {},
            'recommendations': []
        }
        
        # Analyze pruning tests
        if 'pruning_tests' in results:
            pruning_results = results['pruning_tests']
            successful_pruning = sum(1 for r in pruning_results.values() if r.get('success', False))
            summary['total_tests'] += len(pruning_results)
            summary['successful_tests'] += successful_pruning
            summary['failed_tests'] += len(pruning_results) - successful_pruning
        
        # Analyze inference tests
        if 'inference_tests' in results:
            inference_results = results['inference_tests']
            if inference_results.get('pipeline_load_success', False):
                summary['successful_tests'] += 1
            else:
                summary['failed_tests'] += 1
            summary['total_tests'] += 1
            
            # Analyze generation tests
            if 'generation_tests' in inference_results:
                gen_results = inference_results['generation_tests']
                successful_generations = sum(1 for r in gen_results.values() if r.get('success', False))
                summary['total_tests'] += len(gen_results)
                summary['successful_tests'] += successful_generations
                summary['failed_tests'] += len(gen_results) - successful_generations
        
        # Memory analysis
        if 'memory_tests' in results:
            memory_results = results['memory_tests']
            summary['memory_usage_analysis'] = {
                'gpu_memory_gb': memory_results.get('gpu_memory_available_gb', 0),
                'estimated_model_memory_gb': memory_results.get('estimated_model_memory_gb', 0),
                'estimated_fp16_memory_gb': memory_results.get('estimated_model_memory_fp16_gb', 0)
            }
        
        # Generate recommendations
        if summary['memory_usage_analysis'].get('gpu_memory_gb', 0) < 4.0:
            summary['recommendations'].append("Use extreme_3gb preset for maximum compression")
            summary['recommendations'].append("Enable all memory optimizations")
            summary['recommendations'].append("Use ultra-low memory inference mode")
        
        if summary['failed_tests'] > 0:
            summary['recommendations'].append("Consider reducing image resolution or inference steps")
            summary['recommendations'].append("Enable CPU offloading for memory-constrained systems")
        
        summary['success_rate'] = summary['successful_tests'] / max(summary['total_tests'], 1) * 100
        
        return summary
    
    def _print_test_summary(self, summary: Dict[str, Any]):
        """Print test summary."""
        print(f"\n{'='*60}")
        print("SDXL 3GB VRAM TEST SUMMARY")
        print(f"{'='*60}")
        
        print(f"Total Tests: {summary['total_tests']}")
        print(f"Successful: {summary['successful_tests']}")
        print(f"Failed: {summary['failed_tests']}")
        print(f"Success Rate: {summary['success_rate']:.1f}%")
        
        if 'memory_usage_analysis' in summary:
            mem_analysis = summary['memory_usage_analysis']
            print(f"\nMemory Analysis:")
            print(f"  GPU Memory: {mem_analysis.get('gpu_memory_gb', 0):.2f}GB")
            print(f"  Model Memory (FP32): {mem_analysis.get('estimated_model_memory_gb', 0):.2f}GB")
            print(f"  Model Memory (FP16): {mem_analysis.get('estimated_fp16_memory_gb', 0):.2f}GB")
        
        if summary['recommendations']:
            print(f"\nRecommendations:")
            for i, rec in enumerate(summary['recommendations'], 1):
                print(f"  {i}. {rec}")
        
        print(f"{'='*60}")


def main():
    """Main test function."""
    parser = argparse.ArgumentParser(description="Test SDXL 3GB VRAM optimizations")
    parser.add_argument("--model_path", help="Path to SDXL model file")
    parser.add_argument("--output_dir", default="test_outputs", help="Output directory for test results")
    parser.add_argument("--test_type", choices=['pruning', 'inference', 'memory', 'all'], 
                       default='all', help="Type of test to run")
    
    args = parser.parse_args()
    
    if not args.model_path:
        print("Error: model_path is required")
        print("Usage: python test_3gb_vram.py --model_path /path/to/sdxl/model.safetensors")
        return
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found: {args.model_path}")
        return
    
    # Initialize tester
    tester = SDXL3GBVRAMTester()
    
    if args.test_type == 'all':
        # Run comprehensive test
        results = tester.run_comprehensive_test(args.model_path, args.output_dir)
        
        # Save results
        import json
        results_file = os.path.join(args.output_dir, "test_results.json")
        os.makedirs(args.output_dir, exist_ok=True)
        
        with open(results_file, 'w') as f:
            # Convert non-serializable objects to strings
            json_results = json.loads(json.dumps(results, default=str))
            json.dump(json_results, f, indent=2)
        
        print(f"\nTest results saved to: {results_file}")
    
    elif args.test_type == 'pruning':
        results = tester.test_pruning_presets(args.model_path, args.output_dir)
        print(f"Pruning test results: {results}")
    
    elif args.test_type == 'inference':
        results = tester.test_inference_pipeline(args.model_path)
        print(f"Inference test results: {results}")
    
    elif args.test_type == 'memory':
        results = tester.test_memory_constraints(args.model_path)
        print(f"Memory test results: {results}")


if __name__ == "__main__":
    main()
