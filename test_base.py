#!/usr/bin/env python3
"""
Base test infrastructure for diffusers testing.
Provides common functionality for all test components.
"""

import os
import time
import traceback
from datetime import datetime
from typing import Dict, Any, Callable, Optional
from logger import LoggerMixin


class TestStep:
    """Represents a single test step with its result."""
    
    def __init__(self, name: str, success: bool = False, duration: float = 0.0, 
                 data: Optional[Dict[str, Any]] = None, error: Optional[str] = None):
        self.name = name
        self.success = success
        self.duration = duration
        self.data = data or {}
        self.error = error
        self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'name': self.name,
            'success': self.success,
            'duration': self.duration,
            'data': self.data,
            'error': self.error,
            'timestamp': self.timestamp
        }


class BaseTestRunner(LoggerMixin):
    """Base class for all test runners with common functionality."""
    
    def __init__(self):
        super().__init__()
        self.test_steps = []
        
    def _run_test_step(self, step_name: str, test_func: Callable[[], Dict[str, Any]]) -> TestStep:
        """
        Run a test step with timing and error handling.
        
        Args:
            step_name: Human-readable name for the test step
            test_func: Function that performs the test and returns results
            
        Returns:
            TestStep object with results
        """
        self.log_info(f"\n--- Running: {step_name} ---")
        start_time = time.time()
        
        try:
            result_data = test_func()
            duration = time.time() - start_time
            
            # Extract success status from result
            success = result_data.get('success', True)
            error = result_data.get('error') if not success else None
            
            step = TestStep(step_name, success, duration, result_data, error)
            
            if success:
                self.log_info(f"✅ {step_name} completed in {duration:.2f}s")
            else:
                self.log_error(f"❌ {step_name} failed: {error}")
                
        except Exception as e:
            duration = time.time() - start_time
            error_msg = str(e)
            self.log_error(f"❌ {step_name} failed with exception: {error_msg}")
            self.log_debug(f"Traceback: {traceback.format_exc()}")
            
            step = TestStep(step_name, False, duration, {'exception': error_msg}, error_msg)
        
        self.test_steps.append(step)
        return step
    
    def _finalize_results(self, results: Dict[str, Any], output_dir: str, start_time: float) -> Dict[str, Any]:
        """
        Finalize test results with timing and file output.
        
        Args:
            results: Base results dictionary
            output_dir: Directory to save results
            start_time: Test start time
            
        Returns:
            Finalized results dictionary
        """
        total_duration = time.time() - start_time
        results['total_duration'] = total_duration
        results['test_steps'] = [step.to_dict() for step in self.test_steps]
        
        # Save results to JSON
        try:
            os.makedirs(output_dir, exist_ok=True)
            results_file = os.path.join(output_dir, "test_results.json")
            with open(results_file, 'w') as f:
                import json
                json.dump(results, f, indent=2)
            results['results_file'] = results_file
            self.log_info(f"Test results saved to: {results_file}")
        except Exception as e:
            self.log_warning(f"Could not save results file: {e}")
        
        self.log_info(f"\n{'='*60}")
        self.log_info(f"Test completed in {total_duration:.2f}s")
        self.log_info(f"Success: {results.get('success', False)}")
        self.log_info(f"{'='*60}")
        
        return results
    
    def get_test_summary(self) -> Dict[str, Any]:
        """Get a summary of all test steps."""
        total_steps = len(self.test_steps)
        successful_steps = sum(1 for step in self.test_steps if step.success)
        total_duration = sum(step.duration for step in self.test_steps)
        
        return {
            'total_steps': total_steps,
            'successful_steps': successful_steps,
            'failed_steps': total_steps - successful_steps,
            'total_duration': total_duration,
            'success_rate': successful_steps / total_steps if total_steps > 0 else 0
        }
