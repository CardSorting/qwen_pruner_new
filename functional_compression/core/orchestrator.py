"""
Compression Orchestrator
========================

Orchestrates the execution of individual compression techniques while
maintaining model integrity and providing rollback capabilities.
"""

import os
import tempfile
import shutil
import atexit
from typing import Dict, List, Optional, Any
from abc import ABC, abstractmethod

from ..utils.logger import get_logger
from ..utils.memory_manager import MemoryManager
from ..utils.cleanup_manager import CleanupManager
from ..config.compression_config import CompressionConfig
from .step_executor import StepExecutor
from .quality_monitor import QualityMonitor


class CompressionOrchestrator:
    """
    Orchestrates compression steps with quality monitoring and rollback capability.
    """
    
    def __init__(self, config: CompressionConfig):
        self.config = config
        self.logger = get_logger(__name__)
        self.memory_manager = MemoryManager(config.memory_budget_gb)
        self.step_executor = StepExecutor(config)
        self.quality_monitor = QualityMonitor(config.quality_threshold)
        self.cleanup_manager = CleanupManager(self.logger)
        
        # Track compression history for rollback
        self.compression_history = []
        self.temp_files = []
    
    def execute_step(self, input_path: str, step) -> Dict[str, Any]:
        """
        Execute a single compression step with quality monitoring.
        
        Args:
            input_path: Path to input model
            step: CompressionStep to execute
            
        Returns:
            Dictionary with step results
        """
        self.logger.info(f"     Executing: {step.name}")
        
        # Create temporary output path
        temp_dir = tempfile.mkdtemp(prefix=f"compression_step_{step.name}_")
        temp_output = os.path.join(temp_dir, "compressed_model.safetensors")
        self.temp_files.append(temp_dir)
        self.cleanup_manager.register_temp_dir(temp_dir)
        
        try:
            # Execute the compression step
            step_result = self.step_executor.execute_technique(
                input_path, temp_output, step
            )
            
            # Add metadata
            step_result.update({
                'step_name': step.name,
                'technique': step.technique,
                'input_path': input_path,
                'output_path': temp_output,
                'temp_dir': temp_dir
            })
            
            # Track in history for potential rollback
            self.compression_history.append({
                'step': step,
                'result': step_result,
                'input_path': input_path
            })
            
            self.logger.info(f"       Technique: {step.technique}")
            self.logger.info(f"       Compression ratio: {step_result.get('compression_ratio', 'N/A')}")
            
            # Handle size reduction formatting safely
            size_reduction = step_result.get('size_reduction_percent', 'N/A')
            if isinstance(size_reduction, (int, float)):
                self.logger.info(f"       Size reduction: {size_reduction:.1f}%")
            else:
                self.logger.info(f"       Size reduction: {size_reduction}")
            
            return step_result
            
        except Exception as e:
            self.logger.error(f"       Step execution failed: {e}")
            # Clean up temp files on failure using cleanup manager
            self.logger.info("🧹 Cleaning up temporary files and directories...")
            self.cleanup_manager.cleanup_all()
            raise
    
    def rollback_to_step(self, step_index: int) -> str:
        """
        Rollback to a previous step in the compression history.
        
        Args:
            step_index: Index of step to rollback to
            
        Returns:
            Path to the model at the specified step
        """
        if step_index >= len(self.compression_history):
            raise ValueError(f"Invalid step index: {step_index}")
        
        self.logger.info(f"Rolling back to step {step_index}")
        
        # Clean up all steps after the rollback point
        for i in range(step_index + 1, len(self.compression_history)):
            step_data = self.compression_history[i]
            self.cleanup_manager.cleanup_temp_dir(step_data['result']['temp_dir'])
        
        # Truncate history
        self.compression_history = self.compression_history[:step_index + 1]
        
        # Return the path to the model at the rollback point
        if step_index == 0:
            # Rollback to original model
            return self.compression_history[0]['input_path']
        else:
            return self.compression_history[step_index]['result']['output_path']
    
    def cleanup(self):
        """Clean up all temporary files."""
        self.logger.info("🧹 Cleaning up all temporary files and directories...")
        self.cleanup_manager.cleanup_all()
        self.temp_files.clear()
        self.compression_history.clear()
    
    def _cleanup_temp_files(self, temp_dirs: List[str]):
        """Clean up temporary directories."""
        for temp_dir in temp_dirs:
            try:
                if os.path.exists(temp_dir):
                    shutil.rmtree(temp_dir)
            except Exception as e:
                self.logger.warning(f"Failed to cleanup temp directory {temp_dir}: {e}")
