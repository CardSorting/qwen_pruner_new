#!/usr/bin/env python3
"""
Comprehensive sequential diffusers test for pruned models.
Tests various aspects of model functionality after pruning.

This is the main entry point that orchestrates all test components.
"""

import os
import torch
from typing import Dict, Any
from datetime import datetime
import time

from test_base import BaseTestRunner
from test_steps import (
    test_model_detection,
    test_file_validation,
    test_memory_analysis,
    test_model_loading,
    test_basic_generation,
    test_performance_metrics,
    test_quality_assessment,
    test_comprehensive_benchmark
)


class DiffusersTest(BaseTestRunner):
    """Comprehensive sequential test for diffusion models after pruning."""
    
    def __init__(self):
        super().__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def test_model(self, model_path: str, output_dir: str, test_prompt: str = "A beautiful sunset over mountains") -> Dict[str, Any]:
        """
        Comprehensive sequential test of a diffusion model.
        
        Args:
            model_path: Path to the pruned model
            output_dir: Directory to save test results
            test_prompt: Prompt to use for generation
            
        Returns:
            Test results dictionary with detailed sequential test information
        """
        self.log_info("="*60)
        self.log_info("Starting comprehensive sequential diffusers test")
        self.log_info("="*60)
        self.log_info(f"Model: {model_path}")
        self.log_info(f"Device: {self.device}")
        
        # Initialize results
        start_time = time.time()
        results = {
            'success': False,
            'model_path': model_path,
            'test_prompt': test_prompt,
            'timestamp': datetime.now().isoformat(),
            'device': str(self.device),
            'total_duration': 0,
            'test_steps': [],
            'error': None
        }
        
        # Create test output directory
        test_output_dir = os.path.join(output_dir, "diffusers_test")
        os.makedirs(test_output_dir, exist_ok=True)
        
        try:
            # Sequential test steps
            self.log_info("\n" + "="*50)
            self.log_info("SEQUENTIAL TEST PIPELINE")
            self.log_info("="*50 + "\n")
            
            # Step 1: Model Detection
            step1_result = self._run_test_step(
                "Model Detection",
                lambda: test_model_detection(model_path)
            )
            results['test_steps'].append(step1_result.to_dict())
            if not step1_result.success:
                results['error'] = "Model detection failed"
                return self._finalize_results(results, test_output_dir, start_time)
            
            model_type = step1_result.data.get('model_type', 'unknown')
            results['model_type'] = model_type
            
            # Step 2: File Validation
            step2_result = self._run_test_step(
                "File Validation",
                lambda: test_file_validation(model_path)
            )
            results['test_steps'].append(step2_result.to_dict())
            if not step2_result.success:
                results['error'] = "File validation failed"
                return self._finalize_results(results, test_output_dir, start_time)
            
            results.update(step2_result.data)
            
            # Step 3: Memory Analysis
            step3_result = self._run_test_step(
                "Memory Analysis",
                lambda: test_memory_analysis(model_path)
            )
            results['test_steps'].append(step3_result.to_dict())
            
            # Step 4: Model Loading Test
            step4_result = self._run_test_step(
                "Model Loading",
                lambda: test_model_loading(model_path)
            )
            results['test_steps'].append(step4_result.to_dict())
            
            # Step 5: Basic Generation Test
            step5_result = self._run_test_step(
                "Basic Generation",
                lambda: test_basic_generation(model_path, test_output_dir, test_prompt)
            )
            results['test_steps'].append(step5_result.to_dict())
            if step5_result.success:
                results['output_images'] = step5_result.data.get('images', [])
            
            # Step 6: Performance Metrics
            step6_result = self._run_test_step(
                "Performance Metrics",
                lambda: test_performance_metrics(model_path, results)
            )
            results['test_steps'].append(step6_result.to_dict())
            
            # Step 7: Comprehensive Benchmark
            step7_result = self._run_test_step(
                "Comprehensive Benchmark",
                lambda: test_comprehensive_benchmark(model_path, test_output_dir)
            )
            results['test_steps'].append(step7_result.to_dict())
            if step7_result.success:
                results['benchmark_results'] = step7_result.data.get('benchmark_results', {})
            
            # Step 8: Quality Assessment
            step8_result = self._run_test_step(
                "Quality Assessment",
                lambda: test_quality_assessment(test_output_dir)
            )
            results['test_steps'].append(step8_result.to_dict())
            
            # Step 9: Generate Markdown Report
            step9_result = self._run_test_step(
                "Report Generation",
                lambda: self._generate_markdown_report(results, test_output_dir, model_path)
            )
            results['test_steps'].append(step9_result.to_dict())
            
            # Determine overall success
            results['success'] = all(step['success'] for step in results['test_steps'][:5])  # First 5 are critical
            
        except Exception as e:
            self.log_error(f"Unexpected error in test pipeline: {e}")
            results['error'] = str(e)
            results['traceback'] = traceback.format_exc()
            
        return self._finalize_results(results, test_output_dir, start_time)
    
    def _generate_markdown_report(self, test_results: Dict[str, Any], output_dir: str, model_path: str) -> Dict[str, Any]:
        """
        Generate comprehensive markdown report.
        
        Args:
            test_results: Complete test results
            output_dir: Directory to save the report
            model_path: Path to the tested model
            
        Returns:
            Dictionary with report generation results
        """
        result = {
            'success': False,
            'report_path': None,
            'error': None
        }
        
        try:
            from report_generator import MarkdownReportGenerator
            
            generator = MarkdownReportGenerator()
            report_path = generator.generate_comprehensive_report(
                test_results, output_dir, model_path
            )
            
            result['success'] = True
            result['report_path'] = report_path
            
        except Exception as e:
            result['error'] = f"Report generation failed: {e}"
        
        return result


def run_diffusers_test(model_path: str, output_base_dir: str) -> bool:
    """
    Run diffusers test on a pruned model.
    
    Args:
        model_path: Path to the pruned model
        output_base_dir: Base directory for outputs
        
    Returns:
        True if test succeeded, False otherwise
    """
    tester = DiffusersTest()
    results = tester.test_model(model_path, output_base_dir)
    return results.get('success', False)


if __name__ == "__main__":
    import argparse
    import traceback
    
    parser = argparse.ArgumentParser(description="Test pruned diffusion models")
    parser.add_argument("--model_path", required=True, help="Path to pruned model")
    parser.add_argument("--output_dir", required=True, help="Output directory for test results")
    parser.add_argument("--prompt", default="A beautiful sunset over mountains", help="Test prompt")
    
    args = parser.parse_args()
    
    from logger import setup_logger
    setup_logger()
    
    tester = DiffusersTest()
    results = tester.test_model(args.model_path, args.output_dir, args.prompt)
    
    if results['success']:
        print(f"✅ Test completed successfully!")
        if 'output_images' in results:
            print(f"Test images saved: {results['output_images']}")
    else:
        print(f"❌ Test failed: {results.get('error', 'Unknown error')}")