"""
Functional Compression Pipeline
==============================

Main pipeline that orchestrates the compression process while preserving
model functionality through careful quality monitoring and validation.
"""

import os
import time
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod

from ..utils.logger import get_logger
from ..utils.memory_manager import MemoryManager
from ..config.compression_config import CompressionConfig, CompressionStep
from .orchestrator import CompressionOrchestrator
from .quality_monitor import QualityMonitor
from ..validation.quality_checker import ModelQualityChecker


@dataclass
class CompressionResult:
    """Result of the compression pipeline."""
    success: bool
    original_size_mb: float
    compressed_size_mb: float
    compression_ratio: float
    size_reduction_percent: float
    processing_time: float
    quality_score: float
    technique_results: Dict[str, Any]
    error_message: Optional[str] = None


class FunctionalCompressionPipeline:
    """
    Main compression pipeline that ensures model functionality is preserved.
    
    Key principles:
    1. Quality-first approach - never compromise model functionality
    2. Incremental compression with validation at each step
    3. Rollback capability if quality degrades
    4. Modular technique application
    """
    
    def __init__(self, config: CompressionConfig):
        self.config = config
        self.logger = get_logger(__name__)
        self.memory_manager = MemoryManager(config.memory_budget_gb)
        self.orchestrator = CompressionOrchestrator(config)
        self.quality_monitor = QualityMonitor(config.quality_threshold)
        self.quality_checker = ModelQualityChecker()
        
        self.logger.info(f"Functional Compression Pipeline initialized")
        self.logger.info(f"Quality threshold: {config.quality_threshold}")
        self.logger.info(f"Memory budget: {config.memory_budget_gb}GB")
    
    def compress_model(self, model_path: str, output_path: str, 
                      compression_level: str = "conservative") -> CompressionResult:
        """
        Compress model while preserving functionality.
        
        Args:
            model_path: Path to input model
            output_path: Path for compressed model
            compression_level: Level of compression (conservative, moderate, aggressive)
            
        Returns:
            CompressionResult with detailed metrics
        """
        start_time = time.time()
        original_size_mb = os.path.getsize(model_path) / (1024 * 1024)
        
        self.logger.info(f"🚀 Starting functional compression pipeline")
        self.logger.info(f"   Model: {model_path}")
        self.logger.info(f"   Output: {output_path}")
        self.logger.info(f"   Level: {compression_level}")
        self.logger.info(f"   Original size: {original_size_mb:.2f} MB")
        
        try:
            with self.memory_manager.memory_context("Functional_Compression"):
                # Step 1: Analyze model structure and create compression plan
                self.logger.info("📊 Step 1: Analyzing model structure...")
                model_analysis = self._analyze_model_structure(model_path)
                compression_plan = self._create_compression_plan(model_analysis, compression_level)
                
                # Step 2: Execute compression steps with quality monitoring
                self.logger.info("⚙️ Step 2: Executing compression steps...")
                technique_results = self._execute_compression_steps(
                    model_path, compression_plan
                )
                
                # Step 3: Validate final model quality
                self.logger.info("🔍 Step 3: Validating final model quality...")
                quality_score = self._validate_final_quality(output_path)
                
                # Step 4: Save compressed model
                self.logger.info("💾 Step 4: Saving compressed model...")
                self._save_compressed_model(technique_results, output_path)
                
                # Step 5: Clean up temporary files
                self.logger.debug("Step 5: Cleaning up temporary files...")
                self.orchestrator.cleanup()
                
                # Calculate final results
                compressed_size_mb = os.path.getsize(output_path) / (1024 * 1024)
                compression_ratio = original_size_mb / compressed_size_mb
                size_reduction_percent = (1 - compressed_size_mb / original_size_mb) * 100
                processing_time = time.time() - start_time
                
                self.logger.info(f"✅ Functional compression completed successfully!")
                self.logger.info(f"   Compression ratio: {compression_ratio:.2f}x")
                self.logger.info(f"   Size reduction: {size_reduction_percent:.1f}%")
                self.logger.info(f"   Quality score: {quality_score:.3f}")
                self.logger.info(f"   Final size: {compressed_size_mb:.2f} MB")
                self.logger.info(f"   Processing time: {processing_time:.2f}s")
                
                return CompressionResult(
                    success=True,
                    original_size_mb=original_size_mb,
                    compressed_size_mb=compressed_size_mb,
                    compression_ratio=compression_ratio,
                    size_reduction_percent=size_reduction_percent,
                    processing_time=processing_time,
                    quality_score=quality_score,
                    technique_results=technique_results
                )
                
        except Exception as e:
            self.logger.error(f"Functional compression failed: {e}")
            import traceback
            self.logger.error(f"Traceback: {traceback.format_exc()}")
            
            # Clean up temporary files on failure
            self.logger.debug("Cleaning up temporary files after failure...")
            self.orchestrator.cleanup()
            
            return CompressionResult(
                success=False,
                original_size_mb=original_size_mb,
                compressed_size_mb=original_size_mb,
                compression_ratio=1.0,
                size_reduction_percent=0.0,
                processing_time=time.time() - start_time,
                quality_score=0.0,
                technique_results={},
                error_message=str(e)
            )
    
    def _analyze_model_structure(self, model_path: str) -> Dict[str, Any]:
        """Analyze model structure to inform compression strategy."""
        from ..utils.model_analyzer import ModelAnalyzer
        
        analyzer = ModelAnalyzer()
        analysis = analyzer.analyze_model(model_path)
        
        self.logger.info(f"   Model analysis completed:")
        self.logger.info(f"     Total tensors: {analysis['total_tensors']}")
        self.logger.info(f"     Total size: {analysis['total_size_mb']:.2f} MB")
        self.logger.info(f"     Architecture: {analysis['architecture_type']}")
        
        return analysis
    
    def _create_compression_plan(self, model_analysis: Dict[str, Any], 
                                compression_level: str) -> List[CompressionStep]:
        """Create a compression plan based on model analysis and level."""
        from ..config.compression_config import get_compression_plan
        
        plan = get_compression_plan(compression_level, model_analysis)
        
        self.logger.info(f"   Compression plan created with {len(plan)} steps:")
        for step in plan:
            self.logger.info(f"     - {step.name} (priority: {step.priority})")
        
        return plan
    
    def _execute_compression_steps(self, model_path: str, 
                                  compression_plan: List[CompressionStep]) -> Dict[str, Any]:
        """Execute compression steps with quality monitoring."""
        technique_results = {}
        current_model_path = model_path
        
        for i, step in enumerate(compression_plan):
            self.logger.info(f"   Executing step {i+1}/{len(compression_plan)}: {step.name}")
            
            try:
                # Execute the compression step
                step_result = self.orchestrator.execute_step(
                    current_model_path, step
                )
                
                # Monitor quality after each step
                quality_score = self.quality_monitor.check_quality(
                    step_result['output_path']
                )
                
                self.logger.info(f"     Quality score: {quality_score:.3f}")
                
                # Check if quality is acceptable
                if quality_score < step.quality_threshold:
                    self.logger.warning(f"     Quality below threshold ({step.quality_threshold})")
                    if step.required:
                        self.logger.error(f"     Required step failed quality check - aborting")
                        raise ValueError(f"Quality check failed for required step: {step.name}")
                    else:
                        self.logger.warning(f"     Skipping non-required step due to quality")
                        continue
                
                technique_results[step.name] = step_result
                current_model_path = step_result['output_path']
                
            except Exception as e:
                self.logger.error(f"     Step failed: {e}")
                if step.required:
                    raise
                else:
                    self.logger.warning(f"     Continuing with non-required step failure")
                    continue
        
        return technique_results
    
    def _validate_final_quality(self, model_path: str) -> float:
        """Validate the final compressed model quality."""
        quality_score = self.quality_checker.check_model_quality(model_path)
        
        if quality_score < self.config.quality_threshold:
            self.logger.error(f"Final model quality ({quality_score:.3f}) below threshold ({self.config.quality_threshold})")
            raise ValueError("Final model quality insufficient")
        
        return quality_score
    
    def _save_compressed_model(self, technique_results: Dict[str, Any], output_path: str):
        """Save the final compressed model."""
        import shutil
        
        if not technique_results:
            self.logger.warning("No compression results to save")
            return
        
        # Get the last successful step result
        last_step_name = list(technique_results.keys())[-1]
        last_result = technique_results[last_step_name]
        
        # Copy the final model from the last step to the output path
        temp_output_path = last_result['output_path']
        
        if os.path.exists(temp_output_path):
            self.logger.info(f"   Copying final model from {temp_output_path} to {output_path}")
            shutil.copy2(temp_output_path, output_path)
            self.logger.info(f"   ✅ Final model saved to: {output_path}")
        else:
            self.logger.error(f"   ❌ Final model not found at: {temp_output_path}")
            raise FileNotFoundError(f"Final compressed model not found at {temp_output_path}")
