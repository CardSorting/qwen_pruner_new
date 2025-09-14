"""
Step Executor
=============

Executes individual compression techniques with proper error handling
and resource management.
"""

import os
from typing import Dict, Any, Optional
from abc import ABC, abstractmethod

from ..utils.logger import get_logger
from ..utils.memory_manager import MemoryManager
from ..config.compression_config import CompressionConfig
from ..techniques.base import CompressionTechnique
from ..techniques.quantization import QuantizationTechnique
from ..techniques.pruning import PruningTechnique
from ..techniques.low_rank import LowRankTechnique
from ..techniques.knowledge_distillation import KnowledgeDistillationTechnique
from .batch_processor import BatchProcessor


class StepExecutor:
    """
    Executes individual compression steps using the appropriate technique.
    """
    
    def __init__(self, config: CompressionConfig):
        self.config = config
        self.logger = get_logger(__name__)
        self.memory_manager = MemoryManager(config.memory_budget_gb)
        
        # Initialize batch processor for efficient tensor processing
        self.batch_processor = BatchProcessor(config)
        
        # Initialize technique registry
        self.techniques = {
            'quantization': QuantizationTechnique(config),
            'pruning': PruningTechnique(config),
            'low_rank': LowRankTechnique(config),
            'knowledge_distillation': KnowledgeDistillationTechnique(config),
        }
    
    def execute_technique(self, input_path: str, output_path: str, step) -> Dict[str, Any]:
        """
        Execute a compression technique.
        
        Args:
            input_path: Path to input model
            output_path: Path for output model
            step: CompressionStep configuration
            
        Returns:
            Dictionary with execution results
        """
        technique_name = step.technique
        
        if technique_name not in self.techniques:
            raise ValueError(f"Unknown compression technique: {technique_name}")
        
        technique = self.techniques[technique_name]
        
        self.logger.info(f"       Using technique: {technique_name}")
        
        try:
            with self.memory_manager.memory_context(f"Technique_{technique_name}"):
                # Use batch processor for efficient tensor processing
                result = self.batch_processor.process_model_in_batches(
                    input_path, output_path, technique, step.config
                )
                
                # Add technique metadata
                result.update({
                    'technique_name': technique_name,
                    'step_name': step.name,
                    'success': True
                })
                
                return result
                
        except Exception as e:
            self.logger.error(f"       Technique {technique_name} failed: {e}")
            return {
                'technique_name': technique_name,
                'step_name': step.name,
                'success': False,
                'error': str(e)
            }
    
    def get_available_techniques(self) -> list:
        """Get list of available compression techniques."""
        return list(self.techniques.keys())
    
    def register_technique(self, name: str, technique: CompressionTechnique):
        """Register a new compression technique."""
        self.techniques[name] = technique
        self.logger.info(f"Registered new technique: {name}")
    
    def get_technique_info(self, name: str) -> Dict[str, Any]:
        """Get information about a specific technique."""
        if name not in self.techniques:
            raise ValueError(f"Unknown technique: {name}")
        
        technique = self.techniques[name]
        return {
            'name': name,
            'description': technique.get_description(),
            'supported_configs': technique.get_supported_configs(),
            'quality_impact': technique.get_quality_impact()
        }
