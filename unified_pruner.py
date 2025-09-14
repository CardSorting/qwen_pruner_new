#!/usr/bin/env python3
"""
Unified Qwen-Image Model Pruning System
=======================================

A single, definitive pruning implementation that combines all pruning strategies
into one seamless pipeline. This replaces all the scattered pruning implementations.

Usage:
    python unified_pruner.py --model_path /path/to/model --preset aggressive
    python unified_pruner.py --model_path /path/to/model --analyze_only
    python unified_pruner.py --list_presets
"""

import argparse
import os
import sys
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Tuple
import copy
import time
import json
from datetime import datetime

# Import our modules
from config import PruningConfig, PruningStrategy, PruningMethod, create_pruning_presets, get_preset_descriptions
from pruning_types import PruningResult, PruningMetrics, ModelAnalysis
from logger import setup_logger, get_logger, LoggerMixin
from model_analyzer import ModelAnalyzer
from quality_evaluator import QualityEvaluator
from memory_utils import MemoryUtils
from model_utils import ModelLoader, ModelSaver
from quantization_optimizer import QuantizationOptimizer
from model_compiler import ModelCompiler
from memory_optimizer import MemoryOptimizer
from inference_optimizer import InferenceOptimizer


class UnifiedPruner(LoggerMixin):
    """
    Unified pruning implementation that handles all pruning strategies
    in a single, seamless pipeline.
    """
    
    def __init__(self, model_path: str, force_cpu: bool = False):
        super().__init__()
        self.model_path = model_path
        # DETERMINISTIC OPTIMIZATION: Cache device detection to prevent redundant CUDA checks
        if not hasattr(self, '_device_cached'):
            self.device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
            self._device_cached = True
            self.log_debug(f"Device cached: {self.device}")
        else:
            self.log_debug("Using cached device")
        
        # Initialize components
        self.analyzer = ModelAnalyzer()
        self.quality_evaluator = QualityEvaluator()
        self.memory_utils = MemoryUtils()
        self.model_loader = ModelLoader(force_cpu=force_cpu)
        
        # Initialize optimization components
        self.quantization_optimizer = QuantizationOptimizer()
        self.model_compiler = ModelCompiler()
        self.memory_optimizer = MemoryOptimizer()
        self.inference_optimizer = InferenceOptimizer()
        
        # Ultra-aggressive memory management settings
        self.ultra_aggressive_memory = True
        self.memory_check_interval = 50  # Check memory every 50 operations
        self.operation_count = 0
        
        # Extreme memory management settings
        self.extreme_memory_mode = False
        self.micro_chunk_size = 1000000  # 1M parameters per micro-chunk
        self.memory_threshold = 0.85  # Trigger cleanup at 85% usage
        self.dynamic_chunk_sizing = True
        
        # Mega ultra-conservative chunking settings
        self.mega_ultra_conservative = False
        self.pinhole_chunk_size = 100000  # 100K parameters per pinhole chunk
        self.pinhole_memory_threshold = 0.75  # Trigger cleanup at 75% usage
        self.pinhole_check_interval = 5  # Check memory every 5 operations
        self.pinhole_memory_fraction = 0.70  # Use only 70% of GPU memory
        
        # Nano-chunking settings for extreme OOM situations
        self.nano_chunking = False
        self.nano_chunk_size = 10000  # 10K parameters per nano chunk
        self.nano_memory_threshold = 0.70  # Trigger cleanup at 70% usage
        self.nano_check_interval = 1  # Check memory every operation
        self.nano_memory_fraction = 0.60  # Use only 60% of GPU memory
        
        # Pico-chunking settings for ultimate OOM prevention
        self.pico_chunking = False
        self.pico_chunk_size = 1000  # 1K parameters per pico chunk
        self.pico_memory_threshold = 0.65  # Trigger cleanup at 65% usage
        self.pico_check_interval = 1  # Check memory every operation
        self.pico_memory_fraction = 0.50  # Use only 50% of GPU memory
        
        # Advanced CPU-based pruning settings
        self.cpu_chunk_size = 1000000  # 1M parameters per CPU chunk
        self.cpu_sample_size = 100000  # 100K sample size for CPU
        self.cpu_memory_management = True  # Enable CPU memory management
        self.cpu_parallel_processing = True  # Enable parallel processing on CPU
        self.cpu_optimization_level = 2  # CPU optimization level (0-3)
        
        # Dynamic batch sizing based on available resources
        self.dynamic_batch_sizing = True
        self.max_batch_size = 32  # Default max batch size
        self.optimal_batch_size = 8  # Default optimal batch size
        self.gpu_memory_fraction = 0.70  # Default GPU memory fraction
        
        # Auto-detect high-memory systems and optimize accordingly
        self._auto_optimize_for_high_memory()
        
        # Calculate optimal batch sizes based on system resources
        if self.dynamic_batch_sizing:
            self._calculate_optimal_batch_sizes()
        
        self.analysis_cache = None
        self.model_saver = ModelSaver()
        
        # Cache
        self.analysis_cache = None
        self.original_metrics = None
    
    def _auto_optimize_for_high_memory(self):
        """Auto-detect high-memory systems and optimize CPU settings accordingly."""
        try:
            import psutil
            memory = psutil.virtual_memory()
            total_gb = memory.total / (1024**3)
            available_gb = memory.available / (1024**3)
            
            self.log_info(f"System memory: {total_gb:.1f}GB total, {available_gb:.1f}GB available")
            
            # Auto-optimize for ultra-high-memory systems
            if total_gb >= 300:  # 300GB+ systems (ULTRA-ENTERPRISE like yours!)
                self.log_info("ULTRA-ENTERPRISE system detected (300GB+ RAM) - enabling EXTREME performance optimization")
                self.cpu_optimization_level = 6  # Ultra-enterprise level
                self.cpu_chunk_size = 500000000  # 500M parameters per chunk
                self.cpu_sample_size = 50000000  # 50M sample size
                self.cpu_memory_management = True
                self.cpu_parallel_processing = True
                # Minimal memory checks for ultra-enterprise systems
                self.memory_check_interval = 2000  # Check memory every 2000 operations
                # Disable aggressive memory management for ultra-spec systems
                self.ultra_aggressive_memory = False
                self.extreme_memory_mode = False
                self.mega_ultra_conservative = False
                # Set ultra-high-performance GPU memory fraction
                self.gpu_memory_fraction = 0.99  # Use 99% of GPU memory for 96GB VRAM systems
                # Massive chunk sizes for ultra-enterprise systems
                self.micro_chunk_size = 200000000  # 200M parameters per chunk
                self.pinhole_chunk_size = 100000000  # 100M parameters per chunk
                self.nano_chunk_size = 50000000  # 50M parameters per chunk
                self.pico_chunk_size = 10000000  # 10M parameters per chunk
                # Higher memory thresholds for ultra-enterprise systems with 96GB VRAM
                self.memory_threshold = 0.99  # Trigger cleanup at 99% usage
                self.pinhole_memory_threshold = 0.98  # Trigger cleanup at 98% usage
                self.nano_memory_threshold = 0.96  # Trigger cleanup at 96% usage
                self.pico_memory_threshold = 0.94  # Trigger cleanup at 94% usage
                # Higher memory fractions for ultra-enterprise systems with 96GB VRAM
                self.pinhole_memory_fraction = 0.99  # Use 99% of GPU memory
                self.nano_memory_fraction = 0.98  # Use 98% of GPU memory
                self.pico_memory_fraction = 0.96  # Use 96% of GPU memory
            elif total_gb >= 1000:  # 1000GB+ systems
                self.log_info("ULTRA-HIGH-MEMORY system detected - enabling maximum performance optimization")
                self.cpu_optimization_level = 5  # Ultra-high-performance level
                self.cpu_chunk_size = 100000000  # 100M parameters per chunk
                self.cpu_sample_size = 10000000  # 10M sample size
                self.cpu_memory_management = True
                self.cpu_parallel_processing = True
                # Minimal memory checks for ultra-high-memory systems
                self.memory_check_interval = 1000  # Check memory every 1000 operations
                # Disable aggressive memory management for high-spec systems
                self.ultra_aggressive_memory = False
                self.extreme_memory_mode = False
                self.mega_ultra_conservative = False
                # Set high-performance GPU memory fraction
                self.gpu_memory_fraction = 0.95  # Use 95% of GPU memory
                # Large chunk sizes for high-spec systems
                self.micro_chunk_size = 50000000  # 50M parameters per chunk
                self.pinhole_chunk_size = 10000000  # 10M parameters per chunk
                self.nano_chunk_size = 5000000  # 5M parameters per chunk
                self.pico_chunk_size = 1000000  # 1M parameters per chunk
                # Higher memory thresholds for high-spec systems
                self.memory_threshold = 0.95  # Trigger cleanup at 95% usage
                self.pinhole_memory_threshold = 0.90  # Trigger cleanup at 90% usage
                self.nano_memory_threshold = 0.85  # Trigger cleanup at 85% usage
                self.pico_memory_threshold = 0.80  # Trigger cleanup at 80% usage
                # Higher memory fractions for high-spec systems
                self.pinhole_memory_fraction = 0.95  # Use 95% of GPU memory
                self.nano_memory_fraction = 0.90  # Use 90% of GPU memory
                self.pico_memory_fraction = 0.85  # Use 85% of GPU memory
            elif total_gb >= 500:  # 500GB+ systems
                self.log_info("ULTRA-HIGH-MEMORY system detected - enabling maximum performance optimization")
                self.cpu_optimization_level = 5  # Ultra-high-performance level
                self.cpu_chunk_size = 50000000  # 50M parameters per chunk
                self.cpu_sample_size = 5000000  # 5M sample size
                self.cpu_memory_management = True
                self.cpu_parallel_processing = True
                self.memory_check_interval = 500  # Check memory every 500 operations
                self.ultra_aggressive_memory = False
                self.gpu_memory_fraction = 0.90  # Use 90% of GPU memory
                self.micro_chunk_size = 25000000  # 25M parameters per chunk
                self.memory_threshold = 0.90  # Trigger cleanup at 90% usage
            elif total_gb >= 200:  # 200GB+ systems
                self.log_info("High-memory system detected - enabling aggressive CPU optimization")
                self.cpu_optimization_level = 4  # High-performance level
                self.cpu_chunk_size = 10000000  # 10M parameters per chunk
                self.cpu_sample_size = 1000000  # 1M sample size
                self.cpu_memory_management = True
                self.cpu_parallel_processing = True
                # Reduce memory check frequency for high-memory systems
                self.memory_check_interval = 200  # Check memory every 200 operations instead of 50
                self.gpu_memory_fraction = 0.85  # Use 85% of GPU memory
            elif total_gb >= 100:  # 100GB+ systems
                self.log_info("Large-memory system detected - enabling performance CPU optimization")
                self.cpu_optimization_level = 3  # Performance level
                self.cpu_chunk_size = 5000000  # 5M parameters per chunk
                self.cpu_sample_size = 500000  # 500K sample size
                self.gpu_memory_fraction = 0.80  # Use 80% of GPU memory
            elif total_gb >= 64:  # 64GB+ systems
                self.log_info("Medium-memory system detected - using balanced CPU optimization")
                # Keep default settings (Level 2)
                self.gpu_memory_fraction = 0.75  # Use 75% of GPU memory
            else:
                self.log_info("Standard-memory system detected - using conservative CPU optimization")
                self.cpu_optimization_level = 1  # Memory level
                self.cpu_chunk_size = 500000  # 500K parameters per chunk
                self.cpu_sample_size = 50000  # 50K sample size
                self.gpu_memory_fraction = 0.70  # Use 70% of GPU memory
                
        except ImportError:
            self.log_warning("psutil not available - using default CPU optimization settings")
        except Exception as e:
            self.log_warning(f"Could not detect system memory: {e} - using default settings")
    
    def _calculate_optimal_batch_sizes(self):
        """Calculate optimal batch sizes based on available system resources."""
        try:
            import psutil
            memory = psutil.virtual_memory()
            total_gb = memory.total / (1024**3)
            
            # Calculate optimal batch sizes based on system specs
            if total_gb >= 300:  # 300GB+ systems (ULTRA-ENTERPRISE like yours!)
                self.max_batch_size = 512  # ULTRA-MASSIVE batch size
                self.optimal_batch_size = 256  # ULTRA-LARGE optimal batch size
                if torch.cuda.is_available():
                    gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                    if gpu_memory_gb >= 80:  # 96GB VRAM class (like yours!)
                        self.max_batch_size = 4096  # ULTRA-EXTREME batch size for 96GB VRAM systems
                        self.optimal_batch_size = 2048
                    elif gpu_memory_gb >= 20:  # RTX 4090 class
                        self.max_batch_size = 1024  # EXTREME batch size for ultra-enterprise systems
                        self.optimal_batch_size = 512
            elif total_gb >= 1000:  # 1000GB+ systems
                self.max_batch_size = 128  # Very large batch size
                self.optimal_batch_size = 64  # Large optimal batch size
                if torch.cuda.is_available():
                    gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                    if gpu_memory_gb >= 20:  # RTX 4090 class
                        self.max_batch_size = 256  # Massive batch size for high-end GPUs
                        self.optimal_batch_size = 128
            elif total_gb >= 500:  # 500GB+ systems
                self.max_batch_size = 64
                self.optimal_batch_size = 32
            elif total_gb >= 200:  # 200GB+ systems
                self.max_batch_size = 32
                self.optimal_batch_size = 16
            elif total_gb >= 100:  # 100GB+ systems
                self.max_batch_size = 16
                self.optimal_batch_size = 8
            else:  # Standard systems
                self.max_batch_size = 8
                self.optimal_batch_size = 4
                
            self.log_info(f"Dynamic batch sizing: max={self.max_batch_size}, optimal={self.optimal_batch_size}")
            
        except Exception as e:
            self.log_warning(f"Could not calculate optimal batch sizes: {e} - using defaults")
    
    def analyze_model(self, force_reanalysis: bool = False, use_dummy_model: bool = False) -> ModelAnalysis:
        """Analyze the model structure and importance metrics."""
        if self.analysis_cache is None or force_reanalysis:
            self.log_info("Analyzing model structure...")
            
            if use_dummy_model:
                self.log_info("Using dummy model for testing")
                model = self.model_loader._create_dummy_model()
            else:
                model = self.model_loader.load_model(self.model_path, use_dummy_model=use_dummy_model)
            self.analysis_cache = self.analyzer.analyze(model)
            
            # Store original metrics
            if self.original_metrics is None:
                self.original_metrics = self._compute_model_metrics(model)
            
            self.log_info("Model analysis completed")
        
        return self.analysis_cache
    
    def prune_model(self, config: PruningConfig, output_path: Optional[str] = None, use_dummy_model: bool = False, use_unique_names: bool = True) -> PruningResult:
        """Prune the model according to the given configuration."""
        self.log_info("Starting unified model pruning with ultra-aggressive memory management...")
        
        try:
            # Ultra-aggressive memory management from the start
            self._ultra_aggressive_memory_management()
            
            # Load model
            if use_dummy_model:
                self.log_info("Using dummy model for testing")
                model = self.model_loader._create_dummy_model()
            else:
                model = self.model_loader.load_model(self.model_path, use_dummy_model=use_dummy_model)
            
            # Emergency memory cleanup after model loading
            self._emergency_memory_cleanup()
            
            # OPTIMIZATION: Cache model analysis to prevent redundant analysis
            if self.analysis_cache is None:
                self.log_info("Performing initial model analysis (cached for subsequent operations)...")
                self.analysis_cache = self.analyze_model()
            else:
                self.log_debug("Using cached model analysis")
            
            # Apply pruning based on strategy
            if config.strategy == PruningStrategy.STRUCTURED:
                result = self._apply_structured_pruning(model, config)
            elif config.strategy == PruningStrategy.UNSTRUCTURED:
                result = self._apply_unstructured_pruning(model, config)
            elif config.strategy == PruningStrategy.HYBRID:
                result = self._apply_hybrid_pruning(model, config)
            elif config.strategy == PruningStrategy.PROGRESSIVE:
                result = self._apply_progressive_pruning(model, config)
            else:
                raise ValueError(f"Unknown pruning strategy: {config.strategy}")
            
            # Apply additional optimizations if pruning was successful
            if result.success and result.pruned_model is not None:
                result.pruned_model = self._apply_additional_optimizations(result.pruned_model, config)
            
            # Save pruned model if output path provided
            if output_path and result.success:
                if use_unique_names:
                    # Generate unique model name to prevent overwriting
                    unique_output_path = self._generate_unique_model_name(output_path, config)
                    self.model_saver.save_model(result.pruned_model, unique_output_path, config, original_model_path=self.model_path)
                    # Update result with the actual saved path
                    result.saved_path = unique_output_path
                else:
                    # Use original path (may overwrite existing models)
                    self.model_saver.save_model(result.pruned_model, output_path, config, original_model_path=self.model_path)
                    result.saved_path = output_path
                
                # Run diffusers test if enabled and model was saved successfully
                if result.saved_path and config.run_diffusers_test:
                    self._run_diffusers_test(result.saved_path)
            
            self.log_info("Unified model pruning completed successfully")
            return result
            
        except Exception as e:
            error_msg = f"Error during unified model pruning: {e}"
            self.log_error(error_msg)
            return PruningResult(
                success=False,
                error_message=error_msg
            )
    
    def _apply_structured_pruning(self, model: torch.nn.Module, config: PruningConfig) -> PruningResult:
        """Apply structured pruning (remove entire components)."""
        self.log_info("Applying structured pruning...")
        
        try:
            # Check if this is an SDXL model wrapper
            if hasattr(model, '_original_state_dict'):
                self.log_info("Detected SDXL model - applying SDXL-specific pruning")
                return self._apply_sdxl_pruning(model, config)
            
            pruned_model = copy.deepcopy(model)
            
            # Remove text encoder layers
            if config.text_encoder_layers_to_remove:
                self._remove_text_encoder_layers(pruned_model, config.text_encoder_layers_to_remove)
            
            # Remove transformer layers
            if config.transformer_layers_to_remove:
                self._remove_transformer_layers(pruned_model, config.transformer_layers_to_remove)
            
            # Remove attention heads
            if config.attention_heads_to_remove:
                self._remove_attention_heads(pruned_model, config.attention_heads_to_remove)
            
            # If no specific components were found, use fallback pruning
            if (not config.text_encoder_layers_to_remove and 
                not config.transformer_layers_to_remove and 
                not config.attention_heads_to_remove):
                self.log_info("No specific components to remove, applying fallback pruning")
                self._fallback_parameter_pruning(pruned_model, {})
            
            # Validate architecture preservation if enabled
            if config.preserve_architecture:
                if not self._validate_architecture_preservation(model, pruned_model):
                    self.log_warning("Architecture validation failed, but continuing with pruning")
            else:
                self.log_info("Architecture preservation disabled")
            
            # Compute metrics
            metrics = self._compute_pruning_metrics(model, pruned_model, config)
            
            return PruningResult(
                success=True,
                pruned_model=pruned_model,
                metrics=metrics
            )
            
        except Exception as e:
            error_msg = f"Error during structured pruning: {e}"
            self.log_error(error_msg)
            return PruningResult(
                success=False,
                error_message=error_msg
            )
    
    def _apply_sdxl_pruning(self, model: torch.nn.Module, config: PruningConfig) -> PruningResult:
        """Apply pruning to SDXL models while preserving the original structure."""
        self.log_info("Applying SDXL-specific pruning...")
        
        try:
            # Get the original state dict
            original_state_dict = model._original_state_dict.copy()
            pruned_state_dict = original_state_dict.copy()
            
            # Apply unstructured pruning to different components
            total_pruned = 0
            total_original = 0
            
            # Prune text encoder components
            if config.text_encoder_sparsity > 0:
                text_encoder_keys = [k for k in original_state_dict.keys() 
                                   if 'conditioner.embedders' in k or 'text_encoder' in k]
                pruned_count, original_count = self._prune_tensors_by_magnitude(
                    pruned_state_dict, text_encoder_keys, config.text_encoder_sparsity, config.magnitude_threshold
                )
                total_pruned += pruned_count
                total_original += original_count
                self.log_info(f"Pruned text encoder: {pruned_count}/{original_count} parameters ({pruned_count/original_count*100:.1f}%)")
            
            # Prune transformer/diffusion model components
            if config.transformer_sparsity > 0:
                transformer_keys = [k for k in original_state_dict.keys() 
                                  if 'model.diffusion_model' in k or 'transformer' in k]
                pruned_count, original_count = self._prune_tensors_by_magnitude(
                    pruned_state_dict, transformer_keys, config.transformer_sparsity, config.magnitude_threshold
                )
                total_pruned += pruned_count
                total_original += original_count
                self.log_info(f"Pruned transformer: {pruned_count}/{original_count} parameters ({pruned_count/original_count*100:.1f}%)")
            
            # Prune VAE components
            if config.vae_sparsity > 0:
                vae_keys = [k for k in original_state_dict.keys() 
                           if 'first_stage_model' in k or 'vae' in k]
                pruned_count, original_count = self._prune_tensors_by_magnitude(
                    pruned_state_dict, vae_keys, config.vae_sparsity, config.magnitude_threshold
                )
                total_pruned += pruned_count
                total_original += original_count
                self.log_info(f"Pruned VAE: {pruned_count}/{original_count} parameters ({pruned_count/original_count*100:.1f}%)")
            
            # Create a new model wrapper with the pruned state dict
            class PrunedSDXLModelWrapper(type(model)):
                def __init__(self, state_dict):
                    super().__init__(state_dict)
                    self._original_state_dict = state_dict
                
                def state_dict(self):
                    return self._original_state_dict
            
            pruned_model = PrunedSDXLModelWrapper(pruned_state_dict)
            
            # Compute metrics
            metrics = {
                'total_parameters_original': total_original,
                'total_parameters_pruned': total_pruned,
                'compression_ratio': total_original / (total_original - total_pruned) if total_pruned > 0 else 1.0,
                'sparsity_achieved': total_pruned / total_original if total_original > 0 else 0.0,
                'text_encoder_sparsity': config.text_encoder_sparsity,
                'transformer_sparsity': config.transformer_sparsity,
                'vae_sparsity': config.vae_sparsity
            }
            
            self.log_info(f"SDXL pruning completed: {total_pruned}/{total_original} parameters pruned ({total_pruned/total_original*100:.1f}%)")
            
            return PruningResult(
                success=True,
                pruned_model=pruned_model,
                metrics=metrics
            )
            
        except Exception as e:
            error_msg = f"Error during SDXL pruning: {e}"
            self.log_error(error_msg)
            return PruningResult(
                success=False,
                error_message=error_msg
            )
    
    def _prune_tensors_by_magnitude(self, state_dict: dict, tensor_keys: list, target_sparsity: float, threshold: float) -> tuple:
        """Prune tensors by magnitude and return (pruned_count, original_count)."""
        if not tensor_keys or target_sparsity <= 0:
            return 0, 0
        
        total_pruned = 0
        total_original = 0
        
        for key in tensor_keys:
            if key in state_dict:
                tensor = state_dict[key]
                original_count = tensor.numel()
                total_original += original_count
                
                # Apply magnitude-based pruning
                mask = torch.abs(tensor) > threshold
                pruned_tensor = tensor * mask
                pruned_count = (tensor != pruned_tensor).sum().item()
                total_pruned += pruned_count
                
                # Update the state dict
                state_dict[key] = pruned_tensor
        
        return total_pruned, total_original
    
    def _apply_unstructured_pruning(self, model: torch.nn.Module, config: PruningConfig) -> PruningResult:
        """Apply unstructured pruning (remove individual weights)."""
        self.log_info("Applying unstructured pruning...")
        
        try:
            pruned_model = copy.deepcopy(model)
            
            # Apply pruning to different components
            if config.text_encoder_sparsity > 0:
                self._prune_component(pruned_model, 'text_encoder', config.text_encoder_sparsity, config.method)
            
            if config.transformer_sparsity > 0:
                self._prune_component(pruned_model, 'transformer', config.transformer_sparsity, config.method)
            
            if config.vae_sparsity > 0:
                self._prune_component(pruned_model, 'vae', config.vae_sparsity, config.method)
            
            # Validate architecture preservation if enabled
            if config.preserve_architecture:
                if not self._validate_architecture_preservation(model, pruned_model):
                    self.log_warning("Architecture validation failed, but continuing with pruning")
            else:
                self.log_info("Architecture preservation disabled")
            
            # Compute metrics
            metrics = self._compute_pruning_metrics(model, pruned_model, config)
            
            return PruningResult(
                success=True,
                pruned_model=pruned_model,
                metrics=metrics
            )
            
        except Exception as e:
            error_msg = f"Error during unstructured pruning: {e}"
            self.log_error(error_msg)
            return PruningResult(
                success=False,
                error_message=error_msg
            )
    
    def _apply_hybrid_pruning(self, model: torch.nn.Module, config: PruningConfig) -> PruningResult:
        """Apply hybrid pruning (combines structured and unstructured)."""
        self.log_info("Applying hybrid pruning with ultra-aggressive memory management...")
        
        # Log model type for debugging
        model_type = type(model).__name__
        self.log_debug(f"Model type: {model_type}")
        
        try:
            # Ultra-aggressive memory management from the start
            self._ultra_aggressive_memory_management()
            
            # Use in-place pruning to avoid memory issues with deep copy
            self.log_info("Using in-place pruning to minimize memory usage")
            pruned_model = model  # Prune in-place
            
            # Emergency memory cleanup after setup
            self._emergency_memory_cleanup()
            
            # Apply structured pruning first
            if (config.text_encoder_layers_to_remove or 
                config.transformer_layers_to_remove or 
                config.attention_heads_to_remove):
                
                self.log_info("Applying structured pruning component...")
                if config.text_encoder_layers_to_remove:
                    self._remove_text_encoder_layers(pruned_model, config.text_encoder_layers_to_remove)
                if config.transformer_layers_to_remove:
                    self._remove_transformer_layers(pruned_model, config.transformer_layers_to_remove)
                if config.attention_heads_to_remove:
                    self._remove_attention_heads(pruned_model, config.attention_heads_to_remove)
            
            # Ultra-aggressive memory cleanup between structured and unstructured pruning
            self._emergency_memory_cleanup()
            
            # Apply unstructured pruning
            if (config.text_encoder_sparsity > 0 or 
                config.transformer_sparsity > 0 or 
                config.vae_sparsity > 0):
                
                self.log_info("Applying unstructured pruning component...")
                if config.text_encoder_sparsity > 0:
                    self._prune_component(pruned_model, 'text_encoder', config.text_encoder_sparsity, config.method)
                if config.transformer_sparsity > 0:
                    self._prune_component(pruned_model, 'transformer', config.transformer_sparsity, config.method)
                if config.vae_sparsity > 0:
                    self._prune_component(pruned_model, 'vae', config.vae_sparsity, config.method)
            
            # Validate architecture preservation if enabled
            if config.preserve_architecture:
                if not self._validate_architecture_preservation(model, pruned_model):
                    self.log_warning("Architecture validation failed, but continuing with pruning")
            else:
                self.log_info("Architecture preservation disabled")
            
            # Clear cache before computing metrics
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Compute metrics
            metrics = self._compute_pruning_metrics(model, pruned_model, config)
            
            # Final cache clear
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            return PruningResult(
                success=True,
                pruned_model=pruned_model,
                metrics=metrics
            )
            
        except Exception as e:
            error_msg = f"Error during hybrid pruning: {e}"
            self.log_error(error_msg)
            return PruningResult(
                success=False,
                error_message=error_msg
            )
    
    def _apply_progressive_pruning(self, model: torch.nn.Module, config: PruningConfig) -> PruningResult:
        """Apply progressive pruning with quality monitoring."""
        self.log_info("Applying progressive pruning...")
        
        try:
            current_model = copy.deepcopy(model)
            best_model = copy.deepcopy(model)
            best_quality = 1.0
            
            # Evaluate original model quality
            original_quality = self.quality_evaluator.evaluate_model_quality(model)
            self.log_info(f"Original model quality: {original_quality:.3f}")
            
            # Progressive pruning steps
            for step in range(config.progressive_steps):
                self.log_info(f"Progressive step {step + 1}/{config.progressive_steps}")
                
                # Create step configuration
                step_config = self._create_step_config(config, step)
                
                # Apply pruning step
                step_result = self._execute_pruning_step(current_model, step_config, step)
                
                if not step_result.success:
                    self.log_warning(f"Pruning failed at step {step + 1}, using previous model")
                    break
                
                # Update current model
                current_model = step_result.pruned_model
                
                # Evaluate quality if needed
                if (step + 1) % config.evaluation_interval == 0:
                    quality_score = self.quality_evaluator.evaluate_model_quality(current_model)
                    
                    # Check if we should continue
                    should_continue, reason = self._should_continue_pruning(
                        quality_score, config.max_quality_loss, step
                    )
                    
                    if not should_continue:
                        self.log_info(f"Stopping progressive pruning: {reason}")
                        break
                    
                    # Update best model if quality is better
                    if quality_score > best_quality:
                        best_model = copy.deepcopy(current_model)
                        best_quality = quality_score
                        self.log_info(f"New best model found with quality: {quality_score:.3f}")
            
            # Use best model as final result
            final_model = best_model
            
            # Compute final metrics
            metrics = self._compute_pruning_metrics(model, final_model, config)
            metrics.quality_score = best_quality
            
            return PruningResult(
                success=True,
                pruned_model=final_model,
                metrics=metrics
            )
            
        except Exception as e:
            error_msg = f"Error during progressive pruning: {e}"
            self.log_error(error_msg)
            return PruningResult(
                success=False,
                error_message=error_msg
            )
    
    def _apply_additional_optimizations(self, model: torch.nn.Module, config: PruningConfig) -> torch.nn.Module:
        """Apply additional optimizations beyond pruning."""
        self.log_info("Applying additional optimizations...")
        
        try:
            optimized_model = model
            
            # Memory optimizations
            if config.enable_memory_optimization:
                self.log_info("Applying memory optimizations...")
                optimized_model = self.memory_optimizer.optimize_memory_usage(optimized_model)
                
                if config.enable_gradient_checkpointing:
                    optimized_model = self.memory_optimizer.enable_gradient_checkpointing(optimized_model)
                
                optimized_model = self.memory_optimizer.optimize_attention_memory(optimized_model)
            
            # Quantization
            if config.enable_quantization:
                self.log_info(f"Applying {config.quantization_type} quantization...")
                if config.quantization_type == "dynamic":
                    optimized_model = self.quantization_optimizer.apply_dynamic_quantization(optimized_model)
                elif config.quantization_type == "static":
                    optimized_model = self.quantization_optimizer.apply_static_quantization(optimized_model)
                elif config.quantization_type == "mixed_precision":
                    optimized_model = self.quantization_optimizer.apply_mixed_precision(optimized_model)
                elif config.quantization_type == "bfloat16":
                    optimized_model = self.quantization_optimizer.apply_bfloat16_precision(optimized_model)
            
            # Model compilation
            if config.enable_compilation:
                self.log_info(f"Applying {config.compilation_method} compilation...")
                optimized_model = self.model_compiler.optimize_for_inference(optimized_model)
                
                if config.enable_module_fusion:
                    optimized_model = self.model_compiler.fuse_modules(optimized_model)
                
                optimized_model = self.model_compiler.optimize_memory_layout(optimized_model)
            
            # Inference optimizations
            if config.enable_inference_optimization:
                self.log_info("Applying inference optimizations...")
                optimized_model = self.inference_optimizer.apply_all_optimizations(optimized_model)
                
                if config.enable_attention_optimization:
                    optimized_model = self.inference_optimizer.optimize_attention_computation(optimized_model)
                
                if config.enable_fast_math:
                    optimized_model = self.inference_optimizer.enable_fast_math(optimized_model)
            
            self.log_info("Additional optimizations applied successfully")
            return optimized_model
            
        except Exception as e:
            self.log_error(f"Additional optimizations failed: {e}")
            return model
    
    def _remove_text_encoder_layers(self, model: torch.nn.Module, layers_to_remove: List[int]):
        """Remove specified layers from text encoder while preserving architecture."""
        if not layers_to_remove:
            return
        
        self.log_info(f"Removing text encoder layers: {layers_to_remove}")
        
        # ULTRA-OPTIMIZATION: Cache component discovery to prevent redundant searches
        cache_key = f"text_encoder_{id(model)}"
        if not hasattr(self, '_component_cache'):
            self._component_cache = {}
        
        if cache_key in self._component_cache:
            text_encoder = self._component_cache[cache_key]
            self.log_debug("Using cached text encoder component")
        else:
            text_encoder = self.analyzer._find_component(model, ['text_encoder', 'text_model', 'encoder', 'language_model', 'conditioner'])
            self._component_cache[cache_key] = text_encoder
        if text_encoder is None:
            self.log_info("Text encoder component not found in expected structure")
            self.log_info("Attempting graceful parameter-based pruning instead...")
            # For models with different structures, apply graceful parameter pruning
            self._apply_direct_parameter_pruning(model, 'text_encoder', layers_to_remove)
            return
        
        # FINAL OPTIMIZATION: Cache children list to prevent redundant operations
        if not hasattr(text_encoder, '_cached_children'):
            text_encoder._cached_children = list(text_encoder.children())
            self.log_debug(f"Cached {len(text_encoder._cached_children)} children for text encoder")
        
        total_layers = len(text_encoder._cached_children)
        valid_layers = [idx for idx in layers_to_remove if 0 <= idx < total_layers]
        
        if not valid_layers:
            self.log_info("Layer indices don't match available layers in text encoder")
            self.log_info("Switching to adaptive parameter-based approach...")
            self._apply_direct_parameter_pruning(model, 'text_encoder', layers_to_remove)
            return
        
        # For architecture preservation, we'll mask the layers instead of removing them
        # This maintains the same model structure while effectively disabling layers
        for layer_idx in valid_layers:
            self.log_debug(f"Masking text encoder layer {layer_idx}")
            self._mask_layer(text_encoder, layer_idx)
    
    def _remove_transformer_layers(self, model: torch.nn.Module, layers_to_remove: List[int]):
        """Remove specified layers from transformer while preserving architecture."""
        if not layers_to_remove:
            return
        
        self.log_info(f"Removing transformer layers: {layers_to_remove}")
        
        # Find transformer (Qwen2_5_VL uses visual, SDXL uses model)
        transformer = self.analyzer._find_component(model, ['transformer', 'unet', 'diffusion_model', 'visual', 'model'])
        if transformer is None:
            self.log_info("Transformer component not found in expected structure")
            self.log_info("Attempting graceful parameter-based pruning instead...")
            # For models with different structures, apply graceful parameter pruning
            self._apply_direct_parameter_pruning(model, 'transformer', layers_to_remove)
            return
        
        # Validate layer indices
        total_layers = len(list(transformer.children()))
        valid_layers = [idx for idx in layers_to_remove if 0 <= idx < total_layers]
        
        if not valid_layers:
            self.log_info("Layer indices don't match available layers in transformer")
            self.log_info("Switching to adaptive parameter-based approach...")
            self._apply_direct_parameter_pruning(model, 'transformer', layers_to_remove)
            return
        
        # For architecture preservation, we'll mask the layers instead of removing them
        for layer_idx in valid_layers:
            self.log_debug(f"Masking transformer layer {layer_idx}")
            self._mask_layer(transformer, layer_idx)
    
    def _remove_attention_heads(self, model: torch.nn.Module, heads_to_remove: Dict[int, List[int]]):
        """Remove specified attention heads from layers while preserving architecture."""
        if not heads_to_remove:
            return
        
        self.log_info(f"Removing attention heads: {heads_to_remove}")
        
        # Find all attention modules
        attention_modules = self._find_attention_modules(model)
        
        if not attention_modules:
            self.log_info("Attention modules not found in expected structure")
            self.log_info("Attempting graceful parameter-based attention pruning...")
            # Convert attention head removal to layer-based removal for graceful pruning
            layer_indices = list(heads_to_remove.keys())
            if layer_indices:
                self._apply_direct_parameter_pruning(model, 'attention', layer_indices)
            else:
                self.log_info("No specific attention layers specified, using adaptive fallback")
                self._fallback_parameter_pruning(model, heads_to_remove)
            return
        
        for layer_idx, head_indices in heads_to_remove.items():
            if layer_idx < len(attention_modules):
                attention_module = attention_modules[layer_idx]
                self._mask_attention_heads(attention_module, head_indices)
    
    def _mask_attention_heads(self, attention_module: nn.Module, head_indices: List[int]):
        """Mask specific heads in an attention module while preserving architecture."""
        if not hasattr(attention_module, 'num_heads'):
            return
        
        original_heads = attention_module.num_heads
        valid_heads = [idx for idx in head_indices if 0 <= idx < original_heads]
        
        if not valid_heads:
            self.log_warning("No valid attention heads to remove")
            return
        
        self.log_debug(f"Masking {len(valid_heads)} attention heads out of {original_heads}")
        
        # Instead of changing num_heads, we'll mask the attention weights
        # This preserves the architecture while effectively disabling heads
        self._apply_attention_head_mask(attention_module, valid_heads)
    
    def _mask_layer(self, module: nn.Module, layer_idx: int):
        """Mask a specific layer by zeroing its parameters while preserving architecture."""
        try:
            layers = list(module.children())
            if layer_idx < len(layers):
                layer = layers[layer_idx]
                # Zero out all parameters in the layer (non-in-place operation)
                for param in layer.parameters():
                    with torch.no_grad():
                        param.data = torch.zeros_like(param.data)
                self.log_debug(f"Successfully masked layer {layer_idx}")
        except Exception as e:
            self.log_warning(f"Failed to mask layer {layer_idx}: {e}")
    
    def _apply_attention_head_mask(self, attention_module: nn.Module, head_indices: List[int]):
        """Apply masking to specific attention heads while preserving architecture."""
        try:
            # Find attention weight parameters
            for name, param in attention_module.named_parameters():
                if 'weight' in name.lower() and param.dim() >= 2:
                    # Calculate head dimension
                    head_dim = param.shape[-1] // attention_module.num_heads
                    
                    # Mask the specified heads
                    for head_idx in head_indices:
                        start_idx = head_idx * head_dim
                        end_idx = start_idx + head_dim
                        if end_idx <= param.shape[-1]:
                            # Create a copy and modify it (non-in-place operation)
                            with torch.no_grad():
                                new_data = param.data.clone()
                                new_data[..., start_idx:end_idx] = 0.0
                                param.data = new_data
            
            self.log_debug(f"Successfully masked attention heads: {head_indices}")
        except Exception as e:
            self.log_warning(f"Failed to mask attention heads {head_indices}: {e}")
    
    def _validate_architecture_preservation(self, original_model: torch.nn.Module, pruned_model: torch.nn.Module) -> bool:
        """Validate that the pruned model maintains the same architecture as the original."""
        try:
            # Check that both models have the same structure
            original_structure = self._get_model_structure(original_model)
            pruned_structure = self._get_model_structure(pruned_model)
            
            if original_structure != pruned_structure:
                self.log_warning("Model structure changed during pruning")
                return False
            
            # Check that parameter shapes are preserved
            original_shapes = {name: param.shape for name, param in original_model.named_parameters()}
            pruned_shapes = {name: param.shape for name, param in pruned_model.named_parameters()}
            
            if original_shapes != pruned_shapes:
                self.log_warning("Parameter shapes changed during pruning")
                return False
            
            self.log_info("Architecture preservation validated successfully")
            return True
            
        except Exception as e:
            self.log_error(f"Architecture validation failed: {e}")
            return False
    
    def _get_model_structure(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Get a representation of the model structure for comparison."""
        structure = {}
        
        for name, module in model.named_modules():
            if len(list(module.children())) == 0:  # Leaf modules only
                structure[name] = {
                    'type': type(module).__name__,
                    'parameters': {param_name: param.shape for param_name, param in module.named_parameters()}
                }
        
        return structure
    
    def _measure_inference_time(self, model: torch.nn.Module, num_runs: int = 5) -> float:
        """Measure inference time for the model."""
        try:
            model.eval()
            
            # Create dummy input for timing
            # This is a simplified approach - in practice, you'd use actual model inputs
            dummy_input = torch.randn(1, 3, 224, 224).to(self.device)
            
            # Warmup runs
            with torch.no_grad():
                for _ in range(3):
                    try:
                        _ = model(dummy_input)
                    except:
                        # If model doesn't accept this input, skip timing
                        return 0.0
            
            # Measure inference time
            times = []
            with torch.no_grad():
                for _ in range(num_runs):
                    start_time = time.time()
                    try:
                        _ = model(dummy_input)
                        end_time = time.time()
                        times.append(end_time - start_time)
                    except:
                        # If inference fails, return 0
                        return 0.0
            
            if times:
                avg_time = sum(times) / len(times)
                self.log_debug(f"Average inference time: {avg_time:.4f}s")
                return avg_time
            else:
                return 0.0
                
        except Exception as e:
            self.log_debug(f"Error measuring inference time: {e}")
            return 0.0
    
    def _estimate_memory_from_dtype(self, model: torch.nn.Module, param_count: int) -> float:
        """Estimate memory usage based on actual model parameter dtypes."""
        try:
            # Get the most common dtype from model parameters
            dtypes = [p.dtype for p in model.parameters()]
            if not dtypes:
                return 0.0
            
            # Use the most common dtype
            from collections import Counter
            dtype_counts = Counter(dtypes)
            most_common_dtype = dtype_counts.most_common(1)[0][0]
            
            # Calculate bytes per parameter based on dtype
            if most_common_dtype == torch.float32:
                bytes_per_param = 4
            elif most_common_dtype == torch.float16:
                bytes_per_param = 2
            elif most_common_dtype == torch.bfloat16:
                bytes_per_param = 2
            elif most_common_dtype == torch.int8:
                bytes_per_param = 1
            else:
                bytes_per_param = 4  # Default to float32
            
            memory_gb = (param_count * bytes_per_param) / (1024**3)
            self.log_debug(f"Estimated memory for {param_count} parameters with {most_common_dtype}: {memory_gb:.2f} GB")
            return memory_gb
            
        except Exception as e:
            self.log_debug(f"Error estimating memory from dtype: {e}")
            # Fallback to float32 assumption
            return (param_count * 4) / (1024**3)
    
    def _prune_component(self, model: torch.nn.Module, component_name: str, 
                        sparsity: float, method: PruningMethod):
        """Prune a specific component of the model."""
        self.log_info(f"Pruning {component_name} with {sparsity*100:.1f}% sparsity using {method.value} method")
        
        # Check if this is a safetensors-based model (DummyQwenImageModel)
        if hasattr(model, '_state_dict_data'):
            self.log_debug("Detected safetensors-based model, using state dict pruning")
            self._prune_component_from_state_dict(model, component_name, sparsity, method)
            return
        
        # Disable gradients during pruning to prevent autograd issues
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        
        # Find the component with proper name mapping
        component = self._find_component_with_mapping(model, component_name)
        if component is None:
            self.log_warning(f"{component_name} not found, skipping pruning")
            # Debug: Show available model attributes
            self.log_debug("Available model attributes:")
            for attr_name in dir(model):
                if not attr_name.startswith('_') and hasattr(model, attr_name):
                    attr_value = getattr(model, attr_name)
                    if hasattr(attr_value, 'parameters'):  # It's a module
                        self.log_debug(f"  {attr_name}: {type(attr_value).__name__}")
            return
        
        # Apply pruning method
        if method == PruningMethod.MAGNITUDE:
            self._magnitude_based_pruning(component, sparsity)
        elif method == PruningMethod.GRADIENT:
            self._gradient_based_pruning(component, sparsity)
        elif method == PruningMethod.ACTIVATION:
            self._activation_based_pruning(component, sparsity)
        else:
            # Default to magnitude-based pruning
            self._magnitude_based_pruning(component, sparsity)
    
    def _prune_component_from_state_dict(self, model: torch.nn.Module, component_name: str, 
                                        sparsity: float, method: PruningMethod):
        """Prune a component directly from state dict for safetensors-based models with SDXL-specific optimizations."""
        state_dict = model._state_dict_data
        
        # SDXL-specific component mapping with priority ordering for accuracy preservation
        key_patterns = {
            'text_encoder': ['conditioner', 'text_encoder', 'text_model'],
            'transformer': ['model.diffusion_model', 'transformer'],
            'vae': ['first_stage_model', 'vae']
        }
        
        patterns = key_patterns.get(component_name, [component_name])
        
        # Find all keys matching the component patterns with SDXL-specific categorization
        component_keys = []
        critical_keys = []  # Keys that should be pruned more conservatively
        attention_keys = []  # Attention-related keys
        embedding_keys = []  # Embedding keys
        layer_norm_keys = []  # Layer normalization keys
        
        for key in state_dict.keys():
            for pattern in patterns:
                if pattern in key:
                    component_keys.append(key)
                    
                    # SDXL-specific key categorization for accuracy preservation
                    if any(critical in key for critical in ['embedding', 'position', 'token']):
                        embedding_keys.append(key)
                    elif any(attn in key for attn in ['attn', 'attention', 'q_proj', 'k_proj', 'v_proj', 'out_proj']):
                        attention_keys.append(key)
                    elif 'norm' in key or 'layer_norm' in key:
                        layer_norm_keys.append(key)
                    elif any(critical in key for critical in ['final', 'output', 'head', 'classifier']):
                        critical_keys.append(key)
                    break
        
        if not component_keys:
            self.log_warning(f"No keys found for {component_name} component")
            return
        
        self.log_debug(f"Found {len(component_keys)} parameters for {component_name}")
        self.log_debug(f"SDXL categorization: {len(embedding_keys)} embeddings, {len(attention_keys)} attention, {len(layer_norm_keys)} layer_norms, {len(critical_keys)} critical")
        
        # Apply SDXL-optimized pruning with different strategies per component type
        pruned_count = 0
        total_params = 0
        
        # Process keys with different pruning strategies based on importance
        key_groups = [
            (embedding_keys, sparsity * 0.3, "embeddings"),  # Much more conservative for embeddings
            (attention_keys, sparsity * 0.7, "attention"),   # Moderate pruning for attention
            (layer_norm_keys, sparsity * 0.1, "layer_norms"), # Very conservative for layer norms
            (critical_keys, sparsity * 0.2, "critical"),     # Conservative for critical layers
            ([k for k in component_keys if k not in embedding_keys + attention_keys + layer_norm_keys + critical_keys], 
             sparsity, "other")  # Standard pruning for others
        ]
        
        for key_group, effective_sparsity, group_name in key_groups:
            if not key_group:
                continue
                
            self.log_debug(f"Processing {len(key_group)} {group_name} parameters with {effective_sparsity*100:.1f}% sparsity")
            
            for key in key_group:
                tensor = state_dict[key]
                total_params += tensor.numel()
                
                # Apply SDXL-optimized magnitude-based pruning
                if tensor.numel() > 0:
                    try:
                        # Use more sophisticated threshold calculation for better accuracy
                        pruned_in_param = self._sdxl_optimized_pruning(tensor, effective_sparsity, key, group_name)
                        pruned_count += pruned_in_param
                        
                    except Exception as e:
                        self.log_warning(f"Failed to prune parameter {key}: {e}")
        
        self.log_info(f"Pruned {component_name}: {pruned_count}/{total_params} parameters ({pruned_count/total_params*100:.1f}%)")
    
    def _sdxl_optimized_pruning(self, tensor: torch.Tensor, sparsity: float, key: str, group_name: str) -> int:
        """Apply SDXL-optimized pruning with accuracy preservation techniques."""
        original_tensor = tensor.clone()
        
        # Calculate adaptive threshold based on tensor statistics
        flat_tensor = tensor.flatten()
        
        # For very small tensors, use conservative pruning
        if tensor.numel() < 100:
            sparsity = min(sparsity * 0.5, 0.1)  # Max 10% for small tensors
        
        # Use percentile-based threshold for better distribution preservation
        try:
            # Calculate threshold using multiple methods and take the most conservative
            sorted_values, _ = torch.sort(torch.abs(flat_tensor))
            
            # Method 1: Direct percentile
            threshold_idx = int(sparsity * len(sorted_values))
            threshold1 = sorted_values[threshold_idx] if threshold_idx < len(sorted_values) else sorted_values[-1]
            
            # Method 2: Statistical threshold (mean + std for conservative pruning)
            mean_val = torch.abs(flat_tensor).mean()
            std_val = torch.abs(flat_tensor).std()
            threshold2 = mean_val - 0.5 * std_val  # Conservative threshold
            
            # Method 3: Adaptive threshold based on tensor magnitude distribution
            magnitude_hist, _ = torch.histogram(torch.abs(flat_tensor), bins=100)
            cumulative_sum = torch.cumsum(magnitude_hist.float(), dim=0)
            cumulative_percent = cumulative_sum / cumulative_sum[-1]
            hist_threshold_idx = torch.where(cumulative_percent >= sparsity)[0]
            if len(hist_threshold_idx) > 0:
                threshold3 = sorted_values[hist_threshold_idx[0].item()]
            else:
                threshold3 = threshold1
            
            # Use the most conservative (highest) threshold to preserve accuracy
            threshold = max(threshold1, threshold2, threshold3)
            
            # Additional SDXL-specific adjustments
            if group_name == "embeddings":
                threshold *= 1.5  # Even more conservative for embeddings
            elif group_name == "layer_norms":
                threshold *= 2.0  # Very conservative for layer norms
            elif group_name == "attention":
                threshold *= 1.2  # Slightly more conservative for attention
            
        except Exception:
            # Fallback to simple threshold
            threshold_idx = int(sparsity * len(sorted_values))
            threshold = sorted_values[threshold_idx] if threshold_idx < len(sorted_values) else sorted_values[-1]
        
        # Create mask with the calculated threshold
        mask = torch.abs(tensor) > threshold
        
        # Apply gradual pruning for better accuracy preservation
        if group_name in ["embeddings", "layer_norms", "critical"]:
            # For critical components, use soft pruning (reduce magnitude instead of zeroing)
            tensor.data = tensor.data * mask.float() + tensor.data * (1 - mask.float()) * 0.1
        else:
            # Standard hard pruning for other components
            tensor.data *= mask.float()
        
        # Count pruned parameters
        pruned_count = (mask == False).sum().item()
        
        # Validate pruning quality (optional - can be disabled for performance)
        if self.logger.level <= 10:  # Only for debug level
            magnitude_change = torch.norm(tensor - original_tensor) / torch.norm(original_tensor)
            if magnitude_change > 0.5:  # If more than 50% magnitude change, warn
                self.log_debug(f"Large magnitude change in {key}: {magnitude_change:.3f}")
        
        return pruned_count
    
    def _magnitude_based_pruning(self, module: nn.Module, sparsity: float):
        """Apply magnitude-based pruning to a module."""
        # Check if module is on CPU and use CPU-based pruning
        first_param = next(module.parameters(), None)
        if first_param is not None and first_param.device.type == 'cpu':
            self.log_info(f"Module is on CPU, using CPU-based magnitude pruning")
            self._cpu_based_pruning(module, sparsity, "magnitude")
            return
        
        # GPU-based pruning (original logic)
        for name, param in module.named_parameters():
            if param.dim() > 1:  # Only prune multi-dimensional parameters
                try:
                    # Clear GPU cache before processing
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                    # Use chunked processing for very large parameters
                    if param.numel() > 50000000:  # 50M parameters
                        self.log_debug(f"Very large parameter {name} ({param.numel()} params), using chunked processing")
                        self._chunked_magnitude_pruning(param, sparsity)
                    else:
                        # Standard processing for smaller parameters
                        self._standard_magnitude_pruning(param, sparsity)
                    
                    # Clear cache after processing
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                except Exception as e:
                    self.log_warning(f"Failed to prune parameter {name}: {e}")
                    # Fallback: simple threshold-based pruning
                    try:
                        abs_param = torch.abs(param.data)
                        threshold = abs_param.mean() * 0.1  # Simple threshold
                        mask = abs_param > threshold
                        with torch.no_grad():
                            param.data = param.data * mask.float()
                        self.log_debug(f"Applied fallback pruning to {name}")
                    except Exception as e2:
                        self.log_warning(f"Fallback pruning also failed for {name}: {e2}")
    
    def _cpu_memory_management(self):
        """CPU-specific memory management with optimization levels."""
        import gc
        import psutil
        
        # Force garbage collection based on optimization level
        gc_rounds = 1 if self.cpu_optimization_level == 0 else (3 if self.cpu_optimization_level <= 2 else 5)
        for _ in range(gc_rounds):
            gc.collect()
        
        # Log memory status if verbose
        if hasattr(self, '_verbose') and self._verbose:
            memory = psutil.virtual_memory()
            self.log_debug(f"CPU memory: {memory.used/(1024**3):.2f}GB/{memory.total/(1024**3):.2f}GB used ({memory.percent:.1f}%)")
    
    def _cpu_optimize_processing(self, param_total: int):
        """Optimize CPU processing based on parameter count and optimization level."""
        if self.cpu_optimization_level == 0:  # Basic
            return self.cpu_chunk_size, self.cpu_sample_size
        elif self.cpu_optimization_level == 1:  # Memory
            # Smaller chunks and samples for memory efficiency
            chunk_size = min(self.cpu_chunk_size, param_total // 20)
            sample_size = min(self.cpu_sample_size, param_total // 100)
            return max(chunk_size, 100000), max(sample_size, 10000)
        elif self.cpu_optimization_level == 2:  # Balanced
            # Default settings
            return self.cpu_chunk_size, self.cpu_sample_size
        elif self.cpu_optimization_level == 3:  # Performance
            # Larger chunks and samples for performance
            chunk_size = max(self.cpu_chunk_size, param_total // 5)
            sample_size = max(self.cpu_sample_size, param_total // 10)
            return min(chunk_size, param_total), min(sample_size, param_total)
        else:  # High-Performance (level 4)
            # Maximum chunks and samples for high-memory systems
            chunk_size = max(self.cpu_chunk_size, param_total // 2)  # Use up to 50% of parameters per chunk
            sample_size = max(self.cpu_sample_size, param_total // 5)  # Use up to 20% of parameters per sample
            return min(chunk_size, param_total), min(sample_size, param_total)
    
    def _cpu_chunked_pruning(self, param: torch.nn.Parameter, sparsity: float):
        """Apply chunked CPU-based pruning for large parameters."""
        total_params = param.numel()
        
        # Get optimized chunk and sample sizes
        chunk_size, sample_size = self._cpu_optimize_processing(total_params)
        
        # CPU memory management before starting
        if self.cpu_memory_management:
            self._cpu_memory_management()
        
        # ULTRA-OPTIMIZATION: Use deterministic sampling instead of random permutation
        # This eliminates O(n log n) random permutation creation!
        if total_params <= 1000000:
            # For smaller tensors, use direct sampling
            sample = torch.abs(param.data.flatten()[::max(1, total_params // sample_size)])
        else:
            # For large tensors, use stride-based sampling (O(1) instead of O(n log n))
            stride = total_params // sample_size
            sample = torch.abs(param.data.flatten()[::stride][:sample_size])
        # Convert to float32 for quantile operation if needed
        if sample.dtype not in [torch.float32, torch.float64]:
            sample = sample.float()
        
        # Try quantile with error handling for very large tensors
        try:
            threshold = torch.quantile(sample, sparsity)
        except RuntimeError as e:
            if "input tensor is too large" in str(e):
                # Use even smaller sample for very large tensors
                self.log_debug(f"Quantile failed for large tensor in chunked pruning, using deterministic smaller sample")
                smaller_sample_size = min(100000, total_params)  # Use 100K max
                # DETERMINISTIC OPTIMIZATION: Use stride-based sampling instead of random permutation
                stride = max(1, total_params // smaller_sample_size)
                sample = param._cached_abs_flattened[::stride][:smaller_sample_size]
                if sample.dtype not in [torch.float32, torch.float64]:
                    sample = sample.float()
                try:
                    threshold = torch.quantile(sample, sparsity)
                except RuntimeError as e2:
                    if "input tensor is too large" in str(e2):
                        # Use even smaller sample for extremely large tensors
                        self.log_debug(f"Still too large, using deterministic micro sample for extremely large tensor in chunked pruning")
                        micro_sample_size = min(10000, total_params)  # Use 10K max
                        # DETERMINISTIC OPTIMIZATION: Use stride-based sampling instead of random permutation
                        stride = max(1, total_params // micro_sample_size)
                        sample = param._cached_abs_flattened[::stride][:micro_sample_size]
                        if sample.dtype not in [torch.float32, torch.float64]:
                            sample = sample.float()
                        try:
                            threshold = torch.quantile(sample, sparsity)
                        except RuntimeError as e3:
                            if "input tensor is too large" in str(e3):
                                # Use nano sample for the most extreme cases
                                self.log_debug(f"Using nano sample for the most extreme tensor case in chunked pruning")
                                nano_sample_size = min(1000, total_params)  # Use 1K max
                                indices = torch.randperm(total_params)[:nano_sample_size]
                                sample = torch.abs(param.data.flatten()[indices])
                                if sample.dtype not in [torch.float32, torch.float64]:
                                    sample = sample.float()
                                try:
                                    threshold = torch.quantile(sample, sparsity)
                                except RuntimeError as e4:
                                    if "input tensor is too large" in str(e4):
                                        # Ultra-small sample for the most extreme cases
                                        self.log_debug(f"Using ultra-small sample for the most extreme tensor case in chunked pruning")
                                        ultra_sample_size = min(100, total_params)  # Use 100 max
                                        indices = torch.randperm(total_params)[:ultra_sample_size]
                                        sample = torch.abs(param.data.flatten()[indices])
                                        if sample.dtype not in [torch.float32, torch.float64]:
                                            sample = sample.float()
                                        try:
                                            threshold = torch.quantile(sample, sparsity)
                                        except RuntimeError as e5:
                                            # Final fallback: direct threshold calculation
                                            self.log_debug(f"Using direct threshold calculation for ultra-large tensor in chunked pruning")
                                            # Use a simple statistical approach
                                            sample_mean = sample.mean()
                                            sample_std = sample.std()
                                            # Use mean - std as threshold for sparsity
                                            threshold = sample_mean - sample_std
                                        finally:
                                            del sample, indices
                                    else:
                                        # Final fallback: manual percentile calculation
                                        self.log_debug(f"Using manual percentile calculation for extremely large tensor in chunked pruning")
                                        sorted_sample = torch.sort(sample)[0]
                                        percentile_idx = int(sparsity * len(sorted_sample))
                                        threshold = sorted_sample[percentile_idx]
                            else:
                                raise e3
                    else:
                        raise e2
            else:
                raise e
        except Exception as e:
            # Ultimate fallback: use a simple magnitude-based threshold
            self.log_debug(f"All quantile methods failed in chunked pruning, using simple magnitude threshold")
            # Use a very small sample to estimate threshold
            tiny_sample_size = min(50, total_params)
            indices = torch.randperm(total_params)[:tiny_sample_size]
            sample = torch.abs(param.data.flatten()[indices])
            if sample.dtype not in [torch.float32, torch.float64]:
                sample = sample.float()
            # Use mean as threshold (very conservative)
            threshold = sample.mean()
            del sample, indices
        
        # Clear sample immediately
        del sample, indices
        if self.cpu_memory_management:
            self._cpu_memory_management()
        
        # DETERMINISTIC OPTIMIZATION: Cache all tensor operations to prevent redundant computations
        if not hasattr(param, '_cached_flattened'):
            param._cached_flattened = param.data.flatten()
            param._cached_abs_flattened = torch.abs(param._cached_flattened)
            param._cached_float_converted = param._cached_abs_flattened.float() if param._cached_abs_flattened.dtype not in [torch.float32, torch.float64] else param._cached_abs_flattened
            self.log_debug(f"Cached tensor operations for parameter with {param.numel()} elements")
        
        flat_param = param._cached_flattened
        total_pruned = 0
        
        for i in range(0, total_params, chunk_size):
            end_idx = min(i + chunk_size, total_params)
            chunk = flat_param[i:end_idx]
            
            # Create mask for this chunk
            mask = torch.abs(chunk) > threshold
            
            # Apply mask non-in-place to avoid autograd issues
            with torch.no_grad():
                flat_param[i:end_idx] = chunk * mask.float()
            
            # Count pruned in this chunk
            chunk_pruned = (~mask).sum().item()
            total_pruned += chunk_pruned
            
            # CPU memory management after each chunk
            del chunk, mask
            if self.cpu_memory_management:
                self._cpu_memory_management()
        
        # Log results
        actual_sparsity = total_pruned / total_params
        self.log_debug(f"CPU chunked pruning: {total_pruned}/{total_params} parameters ({actual_sparsity*100:.1f}% sparsity)")
        
        # Final cleanup
        del flat_param
        if self.cpu_memory_management:
            self._cpu_memory_management()
    
    def _cpu_based_pruning(self, module: nn.Module, sparsity: float, method: str):
        """Apply advanced CPU-based pruning directly on CPU-loaded models."""
        self.log_info(f"Applying advanced CPU-based {method} pruning with {sparsity*100:.1f}% sparsity")
        
        total_pruned = 0
        total_params = 0
        
        for name, param in module.named_parameters():
            if param.dim() > 1:  # Only prune multi-dimensional parameters
                try:
                    param_total = param.numel()
                    total_params += param_total
                    
                    # Use chunked processing for large parameters
                    if param_total > 10000000:  # 10M parameters
                        self.log_debug(f"Large parameter {name} ({param_total:,} params), using CPU chunked processing")
                        self._cpu_chunked_pruning(param, sparsity)
                        
                        # Count pruned parameters for chunked processing
                        flat_param = param.data.flatten()
                        param_pruned = (flat_param == 0).sum().item()
                        total_pruned += param_pruned
                        del flat_param
                    else:
                        # Standard CPU processing for smaller parameters
                        # Get optimized sample size
                        _, sample_size = self._cpu_optimize_processing(param_total)
                        
                        # Calculate threshold using optimized sampling with size limits
                        max_sample_size = min(sample_size, param_total, 1000000)  # Cap at 1M for quantile
                        indices = torch.randperm(param_total)[:max_sample_size]
                        sample = torch.abs(param.data.flatten()[indices])
                        # Convert to float32 for quantile operation if needed
                        if sample.dtype not in [torch.float32, torch.float64]:
                            sample = sample.float()
                        
                        # Try quantile with error handling for very large tensors
                        try:
                            threshold = torch.quantile(sample, sparsity)
                        except RuntimeError as e:
                            if "input tensor is too large" in str(e):
                                # Use even smaller sample for very large tensors
                                self.log_debug(f"Quantile failed for large tensor, using smaller sample")
                                smaller_sample_size = min(100000, param_total)  # Use 100K max
                                indices = torch.randperm(param_total)[:smaller_sample_size]
                                sample = torch.abs(param.data.flatten()[indices])
                                if sample.dtype not in [torch.float32, torch.float64]:
                                    sample = sample.float()
                                try:
                                    threshold = torch.quantile(sample, sparsity)
                                except RuntimeError as e2:
                                    if "input tensor is too large" in str(e2):
                                        # Use even smaller sample for extremely large tensors
                                        self.log_debug(f"Still too large, using micro sample for extremely large tensor")
                                        micro_sample_size = min(10000, param_total)  # Use 10K max
                                        indices = torch.randperm(param_total)[:micro_sample_size]
                                        sample = torch.abs(param.data.flatten()[indices])
                                        if sample.dtype not in [torch.float32, torch.float64]:
                                            sample = sample.float()
                                        try:
                                            threshold = torch.quantile(sample, sparsity)
                                        except RuntimeError as e3:
                                            if "input tensor is too large" in str(e3):
                                                # Use nano sample for the most extreme cases
                                                self.log_debug(f"Using nano sample for the most extreme tensor case")
                                                nano_sample_size = min(1000, param_total)  # Use 1K max
                                                indices = torch.randperm(param_total)[:nano_sample_size]
                                                sample = torch.abs(param.data.flatten()[indices])
                                                if sample.dtype not in [torch.float32, torch.float64]:
                                                    sample = sample.float()
                                                try:
                                                    threshold = torch.quantile(sample, sparsity)
                                                except RuntimeError as e4:
                                                    if "input tensor is too large" in str(e4):
                                                        # Ultra-small sample for the most extreme cases
                                                        self.log_debug(f"Using ultra-small sample for the most extreme tensor case")
                                                        ultra_sample_size = min(100, param_total)  # Use 100 max
                                                        indices = torch.randperm(param_total)[:ultra_sample_size]
                                                        sample = torch.abs(param.data.flatten()[indices])
                                                        if sample.dtype not in [torch.float32, torch.float64]:
                                                            sample = sample.float()
                                                        try:
                                                            threshold = torch.quantile(sample, sparsity)
                                                        except RuntimeError as e5:
                                                            # Final fallback: direct threshold calculation
                                                            self.log_debug(f"Using direct threshold calculation for ultra-large tensor")
                                                            # Use a simple statistical approach
                                                            sample_mean = sample.mean()
                                                            sample_std = sample.std()
                                                            # Use mean - std as threshold for sparsity
                                                            threshold = sample_mean - sample_std
                                                        finally:
                                                            del sample, indices
                                                    else:
                                                        # Final fallback: manual percentile calculation
                                                        self.log_debug(f"Using manual percentile calculation for extremely large tensor")
                                                        sorted_sample = torch.sort(sample)[0]
                                                        percentile_idx = int(sparsity * len(sorted_sample))
                                                        threshold = sorted_sample[percentile_idx]
                                            else:
                                                raise e3
                                    else:
                                        raise e2
                            else:
                                raise e
                        except Exception as e:
                            # Ultimate fallback: use a simple magnitude-based threshold
                            self.log_debug(f"All quantile methods failed, using simple magnitude threshold")
                            # Use a very small sample to estimate threshold
                            tiny_sample_size = min(50, param_total)
                            indices = torch.randperm(param_total)[:tiny_sample_size]
                            sample = torch.abs(param.data.flatten()[indices])
                            if sample.dtype not in [torch.float32, torch.float64]:
                                sample = sample.float()
                            # Use mean as threshold (very conservative)
                            threshold = sample.mean()
                            del sample, indices
                        
                        # Clear sample immediately
                        del sample
                        if 'indices' in locals():
                            del indices
                        
                        # Apply pruning directly on CPU (non-in-place operation)
                        flat_param = param.data.flatten()
                        mask = torch.abs(flat_param) > threshold
                        
                        # Apply mask non-in-place to avoid autograd issues
                        with torch.no_grad():
                            param.data = (flat_param * mask.float()).view(param.shape)
                        
                        # Count pruned parameters
                        param_pruned = (~mask).sum().item()
                        total_pruned += param_pruned
                        
                        # Clean up
                        del flat_param, mask
                    
                    # CPU memory management after each parameter
                    if self.cpu_memory_management:
                        self._cpu_memory_management()
                    
                    self.log_debug(f"CPU pruned {name}: {param_pruned}/{param_total} parameters ({param_pruned/param_total*100:.1f}% sparsity)")
                    
                except Exception as e:
                    self.log_warning(f"Failed to prune parameter {name} on CPU: {e}")
        
        if total_params > 0:
            actual_sparsity = total_pruned / total_params
            self.log_info(f"Advanced CPU-based pruning completed: {total_pruned}/{total_params} parameters ({actual_sparsity*100:.1f}% sparsity)")
        else:
            self.log_warning("No parameters were pruned on CPU")
    
    def _gradient_based_pruning(self, module: nn.Module, sparsity: float):
        """Apply gradient-based pruning to a module."""
        # Check if module is on CPU and use CPU-based pruning
        first_param = next(module.parameters(), None)
        if first_param is not None and first_param.device.type == 'cpu':
            self.log_info(f"Module is on CPU, using CPU-based gradient pruning")
            self._cpu_based_pruning(module, sparsity, "gradient")
            return
        
        # GPU-based pruning (original logic)
        for name, param in module.named_parameters():
            if param.dim() > 1 and param.grad is not None:
                try:
                    # Clear GPU cache before processing
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                    # Use gradient magnitude as importance
                    importance = torch.abs(param.grad.data)
                    flat_importance = importance.flatten()
                    
                    # For very large tensors, use sampling
                    if flat_importance.numel() > 1000000:
                        self.log_debug(f"Large gradient tensor detected ({flat_importance.numel()} params), using sampling")
                        sample_size = min(100000, flat_importance.numel())
                        indices = torch.randperm(flat_importance.numel())[:sample_size]
                        sample = flat_importance[indices]
                        # Convert to float32 for quantile operation if needed
                        if sample.dtype not in [torch.float32, torch.float64]:
                            sample = sample.float()
                        threshold = torch.quantile(sample, sparsity)
                        
                        # Clear sample from memory
                        del sample, indices
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    else:
                        # Convert to float32 for quantile operation if needed
                        if flat_importance.dtype not in [torch.float32, torch.float64]:
                            flat_importance = flat_importance.float()
                        threshold = torch.quantile(flat_importance, sparsity)
                    
                    # Create mask
                    mask = importance > threshold
                    
                    # Apply mask (non-in-place operation)
                    with torch.no_grad():
                        param.data = param.data * mask.float()
                    
                    # Clear intermediate tensors
                    del importance, flat_importance, mask
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                except Exception as e:
                    self.log_warning(f"Failed to apply gradient-based pruning to {name}: {e}")
                    # Fallback to magnitude-based pruning
                    self._magnitude_based_pruning(module, sparsity)
    
    def _activation_based_pruning(self, module: nn.Module, sparsity: float):
        """Apply activation-based pruning to a module."""
        # Check if module is on CPU and use CPU-based pruning
        first_param = next(module.parameters(), None)
        if first_param is not None and first_param.device.type == 'cpu':
            self.log_info(f"Module is on CPU, using CPU-based activation pruning")
            self._cpu_based_pruning(module, sparsity, "activation")
            return
        
        # GPU-based pruning (original logic)
        for name, param in module.named_parameters():
            if param.dim() > 1:
                try:
                    # Clear GPU cache before processing
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                    # Use parameter magnitude as proxy for activation importance
                    importance = torch.abs(param.data)
                    flat_importance = importance.flatten()
                    
                    # For very large tensors, use sampling
                    if flat_importance.numel() > 1000000:
                        self.log_debug(f"Large activation tensor detected ({flat_importance.numel()} params), using sampling")
                        sample_size = min(100000, flat_importance.numel())
                        indices = torch.randperm(flat_importance.numel())[:sample_size]
                        sample = flat_importance[indices]
                        # Convert to float32 for quantile operation if needed
                        if sample.dtype not in [torch.float32, torch.float64]:
                            sample = sample.float()
                        threshold = torch.quantile(sample, sparsity)
                        
                        # Clear sample from memory
                        del sample, indices
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    else:
                        # Convert to float32 for quantile operation if needed
                        if flat_importance.dtype not in [torch.float32, torch.float64]:
                            flat_importance = flat_importance.float()
                        threshold = torch.quantile(flat_importance, sparsity)
                    
                    # Create mask
                    mask = importance > threshold
                    
                    # Apply mask (non-in-place operation)
                    with torch.no_grad():
                        param.data = param.data * mask.float()
                    
                    # Clear intermediate tensors
                    del importance, flat_importance, mask
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                except Exception as e:
                    self.log_warning(f"Failed to apply activation-based pruning to {name}: {e}")
                    # Fallback to magnitude-based pruning
                    self._magnitude_based_pruning(module, sparsity)
    
    def _standard_magnitude_pruning(self, param: torch.nn.Parameter, sparsity: float):
        """Apply standard magnitude-based pruning to a parameter."""
        # Check memory pressure before processing
        self._check_memory_pressure()
        
        # Calculate threshold using efficient method
        flat_param = param.data.flatten()
        
        # Convert to float32 for quantile operation if needed
        if flat_param.dtype not in [torch.float32, torch.float64]:
            flat_param = flat_param.float()
        
        # For large tensors, use sampling to estimate threshold
        if flat_param.numel() > 1000000:  # 1M parameters
            self.log_debug(f"Large tensor detected ({flat_param.numel()} params), using sampling for threshold calculation")
            # Sample a subset for threshold calculation
            sample_size = min(100000, flat_param.numel())
            indices = torch.randperm(flat_param.numel())[:sample_size]
            sample = torch.abs(flat_param[indices])
            threshold = torch.quantile(sample, sparsity)
            
            # Clear sample from memory
            del sample, indices
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            # Use full tensor for smaller tensors
            threshold = torch.quantile(torch.abs(flat_param), sparsity)
        
        # Create mask and apply (non-in-place operation)
        mask = torch.abs(param.data) > threshold
        with torch.no_grad():
            param.data = param.data * mask.float()
        
        # Count pruned parameters
        pruned_count = (~mask).sum().item()
        total_count = mask.numel()
        actual_sparsity = pruned_count / total_count
        self.log_debug(f"Pruned {pruned_count}/{total_count} parameters ({actual_sparsity*100:.1f}% sparsity)")
        
        # Clear intermediate tensors with aggressive cleanup
        del flat_param, mask
        self._ultra_aggressive_memory_management()
        
        # Increment operation count
        self._increment_operation_count()
    
    def _ultra_aggressive_memory_management(self):
        """Ultra-aggressive memory management with multiple techniques."""
        if not torch.cuda.is_available():
            return
            
        # For high-spec systems, use less aggressive cleanup
        if hasattr(self, 'gpu_memory_fraction') and self.gpu_memory_fraction >= 0.99:
            # Ultra-enterprise system with 96GB VRAM - minimal cleanup to preserve maximum performance
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            import gc
            gc.collect()
            
            # Set ultra-high-performance memory fraction for 96GB VRAM
            if hasattr(torch.cuda, 'set_per_process_memory_fraction'):
                try:
                    torch.cuda.set_per_process_memory_fraction(self.gpu_memory_fraction)
                except:
                    pass
        elif hasattr(self, 'gpu_memory_fraction') and self.gpu_memory_fraction >= 0.98:
            # Ultra-enterprise system - minimal cleanup to preserve maximum performance
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            import gc
            gc.collect()
            
            # Set ultra-high-performance memory fraction
            if hasattr(torch.cuda, 'set_per_process_memory_fraction'):
                try:
                    torch.cuda.set_per_process_memory_fraction(self.gpu_memory_fraction)
                except:
                    pass
        elif hasattr(self, 'gpu_memory_fraction') and self.gpu_memory_fraction >= 0.90:
            # High-spec system - minimal cleanup to preserve performance
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            import gc
            gc.collect()
            
            # Set high-performance memory fraction
            if hasattr(torch.cuda, 'set_per_process_memory_fraction'):
                try:
                    torch.cuda.set_per_process_memory_fraction(self.gpu_memory_fraction)
                except:
                    pass
        else:
            # Standard system - aggressive cleanup
            # 1. Clear all caches
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            
            # 2. Force garbage collection
            import gc
            gc.collect()
            
            # 3. Reset peak memory stats
            torch.cuda.reset_peak_memory_stats()
            
            # 4. Set memory fraction to prevent fragmentation
            if hasattr(torch.cuda, 'set_per_process_memory_fraction'):
                try:
                    torch.cuda.set_per_process_memory_fraction(0.95)  # Use 95% of GPU memory
                except:
                    pass
        
        # 5. Log memory status (only in verbose mode)
        if hasattr(self, '_verbose') and self._verbose:
            allocated = torch.cuda.memory_allocated() / (1024**3)
            cached = torch.cuda.memory_reserved() / (1024**3)
            self.log_debug(f"Memory after aggressive cleanup: {allocated:.2f}GB allocated, {cached:.2f}GB cached")
    
    def _check_memory_pressure(self):
        """Check if we're under memory pressure and take action."""
        if not torch.cuda.is_available():
            return
            
        allocated = torch.cuda.memory_allocated()
        total = torch.cuda.get_device_properties(0).total_memory
        usage_ratio = allocated / total
        
        # Use dynamic threshold based on mode
        if self.pico_chunking:
            threshold = self.pico_memory_threshold
        elif self.nano_chunking:
            threshold = self.nano_memory_threshold
        elif self.mega_ultra_conservative:
            threshold = self.pinhole_memory_threshold
        elif self.extreme_memory_mode:
            threshold = self.memory_threshold
        else:
            threshold = 0.9
        
        # If using more than threshold of GPU memory, take aggressive action
        if usage_ratio > threshold:
            self.log_warning(f"High memory usage detected: {usage_ratio*100:.1f}% (threshold: {threshold*100:.1f}%)")
            if self.pico_chunking:
                self._pico_memory_management()
            elif self.nano_chunking:
                self._nano_memory_management()
            elif self.mega_ultra_conservative:
                self._mega_ultra_conservative_memory_management()
            elif self.extreme_memory_mode:
                self._extreme_memory_management()
            else:
                self._emergency_memory_cleanup()
    
    def _emergency_memory_cleanup(self):
        """Emergency memory cleanup when under extreme pressure."""
        # DETERMINISTIC OPTIMIZATION: Cache CUDA availability to prevent redundant checks
        if not hasattr(self, '_cuda_available_cached'):
            self._cuda_available_cached = torch.cuda.is_available()
            self.log_debug(f"CUDA availability cached: {self._cuda_available_cached}")
        
        if not self._cuda_available_cached:
            return
            
        # Reduced logging frequency - only log at debug level to avoid spam
        self.log_debug("Performing memory cleanup...")
        
        # 1. Clear all caches multiple times
        for _ in range(3):
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        
        # 2. Force garbage collection multiple times
        import gc
        for _ in range(3):
            gc.collect()
        
        # 3. Reset memory stats
        torch.cuda.reset_peak_memory_stats()
        
        # 4. Log final memory status (only in verbose mode)
        if hasattr(self, '_verbose') and self._verbose:
            allocated = torch.cuda.memory_allocated() / (1024**3)
            cached = torch.cuda.memory_reserved() / (1024**3)
            self.log_info(f"Emergency cleanup complete: {allocated:.2f}GB allocated, {cached:.2f}GB cached")
    
    def _increment_operation_count(self):
        """Increment operation count and check memory if needed."""
        self.operation_count += 1
        
        # For high-spec systems, reduce memory management frequency
        if hasattr(self, 'gpu_memory_fraction') and self.gpu_memory_fraction >= 0.99:
            # Ultra-enterprise system with 96GB VRAM - only check memory every 3000 operations
            if self.operation_count % 3000 == 0:
                self._check_memory_pressure()
        elif hasattr(self, 'gpu_memory_fraction') and self.gpu_memory_fraction >= 0.98:
            # Ultra-enterprise system - only check memory every 2000 operations
            if self.operation_count % 2000 == 0:
                self._check_memory_pressure()
        elif hasattr(self, 'gpu_memory_fraction') and self.gpu_memory_fraction >= 0.90:
            # High-spec system - only check memory every 1000 operations
            if self.operation_count % 1000 == 0:
                self._check_memory_pressure()
        else:
            # Standard system - use original logic
            if self.pico_chunking:
                check_interval = self.pico_check_interval
            elif self.nano_chunking:
                check_interval = self.nano_check_interval
            elif self.mega_ultra_conservative:
                check_interval = self.pinhole_check_interval
            else:
                check_interval = self.memory_check_interval
            
            if self.operation_count % check_interval == 0:
                self._check_memory_pressure()
    
    def _pico_memory_management(self):
        """Pico memory management for ultimate OOM prevention with maximum cleanup."""
        if not torch.cuda.is_available():
            return
            
        # ULTRA-OPTIMIZATION: Reduced cleanup rounds for better performance
        # 1. Efficient cache clearing (3 rounds instead of 30)
        for _ in range(3):
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        
        # 2. Efficient garbage collection (3 rounds instead of 30)
        import gc
        for _ in range(3):
            gc.collect()
        
        # 3. Reset all memory stats
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.reset_accumulated_memory_stats()
        
        # 4. Set ultra-conservative memory fraction
        if hasattr(torch.cuda, 'set_per_process_memory_fraction'):
            try:
                torch.cuda.set_per_process_memory_fraction(self.pico_memory_fraction)
            except:
                pass
        
        # 5. Log detailed memory status (only in verbose mode)
        if hasattr(self, '_verbose') and self._verbose:
            allocated = torch.cuda.memory_allocated() / (1024**3)
            cached = torch.cuda.memory_reserved() / (1024**3)
            total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            self.log_debug(f"Pico cleanup: {allocated:.2f}GB/{total:.2f}GB allocated, {cached:.2f}GB cached")
    
    def _nano_memory_management(self):
        """Nano memory management for extreme OOM situations with maximum cleanup."""
        if not torch.cuda.is_available():
            return
            
        # ULTRA-OPTIMIZATION: Reduced cleanup rounds for better performance
        # 1. Efficient cache clearing (3 rounds instead of 20)
        for _ in range(3):
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        
        # 2. Efficient garbage collection (3 rounds instead of 20)
        import gc
        for _ in range(3):
            gc.collect()
        
        # 3. Reset all memory stats
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.reset_accumulated_memory_stats()
        
        # 4. Set ultra-conservative memory fraction
        if hasattr(torch.cuda, 'set_per_process_memory_fraction'):
            try:
                torch.cuda.set_per_process_memory_fraction(self.nano_memory_fraction)
            except:
                pass
        
        # 5. Log detailed memory status (only in verbose mode)
        if hasattr(self, '_verbose') and self._verbose:
            allocated = torch.cuda.memory_allocated() / (1024**3)
            cached = torch.cuda.memory_reserved() / (1024**3)
            total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            self.log_debug(f"Nano cleanup: {allocated:.2f}GB/{total:.2f}GB allocated, {cached:.2f}GB cached")
    
    def _mega_ultra_conservative_memory_management(self):
        """Mega ultra-conservative memory management with pinhole chunking and maximum speed."""
        if not torch.cuda.is_available():
            return
            
        # ULTRA-OPTIMIZATION: Reduced cleanup rounds for better performance
        # 1. Efficient cache clearing (3 rounds instead of 10)
        for _ in range(3):
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        
        # 2. Efficient garbage collection (3 rounds instead of 10)
        import gc
        for _ in range(3):
            gc.collect()
        
        # 3. Reset all memory stats
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.reset_accumulated_memory_stats()
        
        # 4. Set ultra-conservative memory fraction
        if hasattr(torch.cuda, 'set_per_process_memory_fraction'):
            try:
                torch.cuda.set_per_process_memory_fraction(self.pinhole_memory_fraction)
            except:
                pass
        
        # 5. Log detailed memory status (only in verbose mode)
        if hasattr(self, '_verbose') and self._verbose:
            allocated = torch.cuda.memory_allocated() / (1024**3)
            cached = torch.cuda.memory_reserved() / (1024**3)
            total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            self.log_debug(f"Pinhole cleanup: {allocated:.2f}GB/{total:.2f}GB allocated, {cached:.2f}GB cached")
    
    def _extreme_memory_management(self):
        """Extreme memory management with micro-chunking and dynamic allocation."""
        if not torch.cuda.is_available():
            return
            
        # 1. Multiple rounds of aggressive cleanup
        for _ in range(5):
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        
        # 2. Force garbage collection multiple times
        import gc
        for _ in range(5):
            gc.collect()
        
        # 3. Reset all memory stats
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.reset_accumulated_memory_stats()
        
        # 4. Set very conservative memory fraction
        if hasattr(torch.cuda, 'set_per_process_memory_fraction'):
            try:
                torch.cuda.set_per_process_memory_fraction(0.80)  # Use only 80% of GPU memory
            except:
                pass
        
        # 5. Log detailed memory status (only in verbose mode)
        if hasattr(self, '_verbose') and self._verbose:
            allocated = torch.cuda.memory_allocated() / (1024**3)
            cached = torch.cuda.memory_reserved() / (1024**3)
            total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            self.log_debug(f"Extreme cleanup: {allocated:.2f}GB/{total:.2f}GB allocated, {cached:.2f}GB cached")
    
    def _get_dynamic_chunk_size(self, total_params: int) -> int:
        """Dynamically calculate chunk size based on available memory."""
        if not torch.cuda.is_available():
            return self.micro_chunk_size
            
        # Get current memory usage
        allocated = torch.cuda.memory_allocated()
        total = torch.cuda.get_device_properties(0).total_memory
        free_memory = total - allocated
        
        # Calculate chunk size based on available memory
        # Use only 10% of free memory for each chunk
        memory_per_chunk = free_memory * 0.1
        
        # Estimate parameters per GB (rough estimate: 4 bytes per parameter)
        bytes_per_param = 4
        params_per_gb = (1024**3) // bytes_per_param
        
        # Calculate dynamic chunk size
        dynamic_chunk_size = int(memory_per_chunk * params_per_gb / (1024**3))
        
        # Clamp between micro_chunk_size and 10M
        dynamic_chunk_size = max(self.micro_chunk_size, min(dynamic_chunk_size, 10000000))
        
        # FINAL OPTIMIZATION: Cache verbose flag to prevent redundant hasattr checks
        if not hasattr(self, '_verbose_cached'):
            self._verbose_cached = hasattr(self, '_verbose') and self._verbose
        
        # Only log in verbose mode to reduce noise
        if self._verbose_cached:
            self.log_debug(f"Dynamic chunk size: {dynamic_chunk_size:,} parameters (free memory: {free_memory/(1024**3):.2f}GB)")
        return dynamic_chunk_size
    
    def _pico_chunked_pruning(self, param: torch.nn.Parameter, sparsity: float):
        """Apply pico-chunked pruning for ultimate OOM prevention with parameter-by-parameter processing."""
        total_params = param.numel()
        
        # Use ultra-small pico chunks
        chunk_size = self.pico_chunk_size
        
        # Pico memory cleanup before starting
        self._pico_memory_management()
        
        # Calculate threshold using minimal sampling for speed
        sample_size = min(5000, total_params)  # Reduced to 5k for speed
        indices = torch.randperm(total_params)[:sample_size]
        sample = torch.abs(param.data.flatten()[indices])
        # Convert to float32 for quantile operation if needed
        if sample.dtype not in [torch.float32, torch.float64]:
            sample = sample.float()
        threshold = torch.quantile(sample, sparsity)
        
        # Clear sample immediately
        del sample, indices
        self._pico_memory_management()
        
        # Process in pico chunks with maximum memory management
        flat_param = param.data.flatten()
        total_pruned = 0
        
        for i in range(0, total_params, chunk_size):
            # Check memory pressure before each pico chunk
            self._check_memory_pressure()
            
            end_idx = min(i + chunk_size, total_params)
            chunk = flat_param[i:end_idx]
            
            # Create mask for this pico chunk
            mask = torch.abs(chunk) > threshold
            chunk *= mask.float()
            
            # Count pruned in this pico chunk
            chunk_pruned = (~mask).sum().item()
            total_pruned += chunk_pruned
            
            # Pico cleanup after each pico chunk
            del chunk, mask
            self._pico_memory_management()
            
            # Increment operation count
            self._increment_operation_count()
        
        # Log results
        actual_sparsity = total_pruned / total_params
        self.log_debug(f"Pico chunked pruning: {total_pruned}/{total_params} parameters ({actual_sparsity*100:.1f}% sparsity)")
        
        # Final cleanup
        del flat_param
        self._pico_memory_management()
    
    def _nano_chunked_pruning(self, param: torch.nn.Parameter, sparsity: float):
        """Apply nano-chunked pruning for extreme OOM situations with parameter-by-parameter processing."""
        total_params = param.numel()
        
        # Use ultra-small nano chunks
        chunk_size = self.nano_chunk_size
        
        # Nano memory cleanup before starting
        self._nano_memory_management()
        
        # Calculate threshold using minimal sampling for speed
        sample_size = min(10000, total_params)  # Reduced to 10k for speed
        indices = torch.randperm(total_params)[:sample_size]
        sample = torch.abs(param.data.flatten()[indices])
        # Convert to float32 for quantile operation if needed
        if sample.dtype not in [torch.float32, torch.float64]:
            sample = sample.float()
        threshold = torch.quantile(sample, sparsity)
        
        # Clear sample immediately
        del sample, indices
        self._nano_memory_management()
        
        # Process in nano chunks with maximum memory management
        flat_param = param.data.flatten()
        total_pruned = 0
        
        for i in range(0, total_params, chunk_size):
            # Check memory pressure before each nano chunk
            self._check_memory_pressure()
            
            end_idx = min(i + chunk_size, total_params)
            chunk = flat_param[i:end_idx]
            
            # Create mask for this nano chunk
            mask = torch.abs(chunk) > threshold
            chunk *= mask.float()
            
            # Count pruned in this nano chunk
            chunk_pruned = (~mask).sum().item()
            total_pruned += chunk_pruned
            
            # Nano cleanup after each nano chunk
            del chunk, mask
            self._nano_memory_management()
            
            # Increment operation count
            self._increment_operation_count()
        
        # Log results
        actual_sparsity = total_pruned / total_params
        self.log_debug(f"Nano chunked pruning: {total_pruned}/{total_params} parameters ({actual_sparsity*100:.1f}% sparsity)")
        
        # Final cleanup
        del flat_param
        self._nano_memory_management()
    
    def _pinhole_chunked_pruning(self, param: torch.nn.Parameter, sparsity: float):
        """Apply pinhole chunked pruning for absolute pinhole memory management with maximum speed."""
        total_params = param.numel()
        
        # Use ultra-small pinhole chunks
        chunk_size = self.pinhole_chunk_size
        
        # Mega ultra-conservative memory cleanup before starting
        self._mega_ultra_conservative_memory_management()
        
        # Calculate threshold using minimal sampling for speed
        sample_size = min(25000, total_params)  # Reduced to 25k for speed
        indices = torch.randperm(total_params)[:sample_size]
        sample = torch.abs(param.data.flatten()[indices])
        # Convert to float32 for quantile operation if needed
        if sample.dtype not in [torch.float32, torch.float64]:
            sample = sample.float()
        threshold = torch.quantile(sample, sparsity)
        
        # Clear sample immediately
        del sample, indices
        self._mega_ultra_conservative_memory_management()
        
        # Process in pinhole chunks with maximum speed optimization
        flat_param = param.data.flatten()
        total_pruned = 0
        
        for i in range(0, total_params, chunk_size):
            # Check memory pressure before each pinhole chunk
            self._check_memory_pressure()
            
            end_idx = min(i + chunk_size, total_params)
            chunk = flat_param[i:end_idx]
            
            # Create mask for this pinhole chunk
            mask = torch.abs(chunk) > threshold
            chunk *= mask.float()
            
            # Count pruned in this pinhole chunk
            chunk_pruned = (~mask).sum().item()
            total_pruned += chunk_pruned
            
            # Mega ultra-conservative cleanup after each pinhole chunk
            del chunk, mask
            self._mega_ultra_conservative_memory_management()
            
            # Increment operation count
            self._increment_operation_count()
        
        # Log results
        actual_sparsity = total_pruned / total_params
        self.log_debug(f"Pinhole chunked pruning: {total_pruned}/{total_params} parameters ({actual_sparsity*100:.1f}% sparsity)")
        
        # Final cleanup
        del flat_param
        self._mega_ultra_conservative_memory_management()
    
    def _generate_unique_model_name(self, base_path: str, config: PruningConfig) -> str:
        """Generate a unique model name with timestamp and pruning details."""
        import datetime
        import os
        
        # Get current timestamp
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Extract base directory and name
        # If base_path is a directory (ends with / or is just a directory name), use it as base_dir
        if base_path.endswith('/') or not os.path.basename(base_path):
            base_dir = base_path.rstrip('/')
            base_name = "pruned_model"
        else:
            # Check if this is a simple directory name like "output" or "/output"
            if base_path in ['output', '/output'] or (base_path.startswith('/') and len(base_path.split('/')) == 2):
                # This is a directory path, not a file path
                base_dir = base_path
                base_name = "pruned_model"
            else:
                base_dir = os.path.dirname(base_path)
                base_name = os.path.basename(base_path)
        
        # Create descriptive suffix based on pruning configuration
        suffix_parts = []
        
        # Add strategy
        suffix_parts.append(config.strategy.value.lower())
        
        # Add sparsity information
        sparsities = []
        if config.text_encoder_sparsity > 0:
            sparsities.append(f"te{config.text_encoder_sparsity:.1f}")
        if config.transformer_sparsity > 0:
            sparsities.append(f"tr{config.transformer_sparsity:.1f}")
        if config.vae_sparsity > 0:
            sparsities.append(f"vae{config.vae_sparsity:.1f}")
        
        if sparsities:
            suffix_parts.append("_".join(sparsities))
        
        # Add layer removal information
        if config.text_encoder_layers_to_remove:
            suffix_parts.append(f"tel{len(config.text_encoder_layers_to_remove)}")
        if config.transformer_layers_to_remove:
            suffix_parts.append(f"trl{len(config.transformer_layers_to_remove)}")
        if config.attention_heads_to_remove:
            total_heads = sum(len(heads) for heads in config.attention_heads_to_remove.values())
            suffix_parts.append(f"ah{total_heads}")
        
        # Combine all parts
        suffix = "_".join(suffix_parts) if suffix_parts else "pruned"
        
        # Create unique name
        unique_name = f"{base_name}_{suffix}_{timestamp}"
        unique_path = os.path.join(base_dir, unique_name)
        
        self.log_info(f"Generated unique model name: {unique_name}")
        return unique_path
    
    def _run_diffusers_test(self, model_path: str):
        """Run diffusers test on the pruned model."""
        try:
            self.log_info("Running diffusers test on pruned model...")
            from diffusers_test import run_diffusers_test
            
            # Get the directory containing the model
            if os.path.isdir(model_path):
                output_dir = model_path
            else:
                output_dir = os.path.dirname(model_path)
            
            # Find the actual model file
            if os.path.isdir(model_path):
                # Look for safetensors file in the directory
                safetensors_files = [f for f in os.listdir(model_path) if f.endswith('.safetensors')]
                if safetensors_files:
                    model_file = os.path.join(model_path, safetensors_files[0])
                else:
                    self.log_warning("No safetensors file found in directory")
                    return
            else:
                model_file = model_path
            
            # Run the test
            success = run_diffusers_test(model_file, output_dir)
            
            if success:
                self.log_info("✅ Diffusers test completed successfully")
            else:
                self.log_warning("⚠️ Diffusers test completed with warnings")
                
        except Exception as e:
            self.log_error(f"Diffusers test failed: {e}")
            # Don't fail the overall pruning if test fails
    
    def _micro_chunked_pruning(self, param: torch.nn.Parameter, sparsity: float):
        """Apply micro-chunked pruning for extreme memory constraints."""
        total_params = param.numel()
        
        # Use dynamic chunk sizing if enabled
        if self.dynamic_chunk_sizing:
            chunk_size = self._get_dynamic_chunk_size(total_params)
        else:
            chunk_size = self.micro_chunk_size
        
        # Extreme memory cleanup before starting
        self._extreme_memory_management()
        
        # Calculate threshold using very small sampling
        sample_size = min(50000, total_params)  # Reduced from 100k to 50k
        indices = torch.randperm(total_params)[:sample_size]
        sample = torch.abs(param.data.flatten()[indices])
        # Convert to float32 for quantile operation if needed
        if sample.dtype not in [torch.float32, torch.float64]:
            sample = sample.float()
        threshold = torch.quantile(sample, sparsity)
        
        # Clear sample immediately
        del sample, indices
        self._extreme_memory_management()
        
        # Process in micro-chunks with extreme memory management
        flat_param = param.data.flatten()
        total_pruned = 0
        
        for i in range(0, total_params, chunk_size):
            # Check memory pressure before each micro-chunk
            self._check_memory_pressure()
            
            end_idx = min(i + chunk_size, total_params)
            chunk = flat_param[i:end_idx]
            
            # Create mask for this micro-chunk
            mask = torch.abs(chunk) > threshold
            chunk *= mask.float()
            
            # Count pruned in this micro-chunk
            chunk_pruned = (~mask).sum().item()
            total_pruned += chunk_pruned
            
            # Extreme cleanup after each micro-chunk
            del chunk, mask
            self._extreme_memory_management()
            
            # Increment operation count
            self._increment_operation_count()
        
        # Log results
        actual_sparsity = total_pruned / total_params
        self.log_debug(f"Micro-chunked pruning: {total_pruned}/{total_params} parameters ({actual_sparsity*100:.1f}% sparsity)")
        
        # Final cleanup
        del flat_param
        self._extreme_memory_management()
    
    def _chunked_magnitude_pruning(self, param: torch.nn.Parameter, sparsity: float):
        """Apply chunked magnitude-based pruning for very large parameters."""
        total_params = param.numel()
        
        # Use pico chunking for ultimate OOM prevention
        if self.pico_chunking or total_params > 200000000:  # 200M parameters
            self.log_debug(f"Using pico chunked pruning for very large parameter ({total_params:,} params)")
            self._pico_chunked_pruning(param, sparsity)
            return
        
        # Use nano chunking for extreme OOM situations
        if self.nano_chunking or total_params > 100000000:  # 100M parameters
            self.log_debug(f"Using nano chunked pruning for very large parameter ({total_params:,} params)")
            self._nano_chunked_pruning(param, sparsity)
            return
        
        # Use pinhole chunking for mega ultra-conservative mode
        if self.mega_ultra_conservative or total_params > 50000000:  # 50M parameters
            self.log_debug(f"Using pinhole chunked pruning for very large parameter ({total_params:,} params)")
            self._pinhole_chunked_pruning(param, sparsity)
            return
        
        # Use micro-chunking for extreme memory constraints
        if self.extreme_memory_mode or total_params > 100000000:  # 100M parameters
            self.log_debug(f"Using micro-chunked pruning for very large parameter ({total_params:,} params)")
            self._micro_chunked_pruning(param, sparsity)
            return
        
        # Standard chunked pruning for moderately large parameters
        chunk_size = 5000000  # 5M parameters per chunk
        self.log_debug(f"Using standard chunked pruning ({total_params:,} params)")
        
        # Initial aggressive memory cleanup
        self._ultra_aggressive_memory_management()
        
        # First pass: calculate threshold using sampling
        sample_size = min(100000, total_params)
        indices = torch.randperm(total_params)[:sample_size]
        sample = torch.abs(param.data.flatten()[indices])
        # Convert to float32 for quantile operation if needed
        if sample.dtype not in [torch.float32, torch.float64]:
            sample = sample.float()
        threshold = torch.quantile(sample, sparsity)
        
        # Clear sample
        del sample, indices
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Second pass: apply pruning in chunks with ultra-aggressive memory management
        flat_param = param.data.flatten()
        total_pruned = 0
        
        for i in range(0, total_params, chunk_size):
            # Check memory pressure before each chunk
            self._check_memory_pressure()
            
            end_idx = min(i + chunk_size, total_params)
            chunk = flat_param[i:end_idx]
            
            # Create mask for this chunk
            mask = torch.abs(chunk) > threshold
            chunk *= mask.float()
            
            # Count pruned in this chunk
            chunk_pruned = (~mask).sum().item()
            total_pruned += chunk_pruned
            
            # Ultra-aggressive cleanup after each chunk
            del chunk, mask
            self._ultra_aggressive_memory_management()
            
            # Increment operation count and check memory
            self._increment_operation_count()
        
        # Log results
        actual_sparsity = total_pruned / total_params
        self.log_debug(f"Chunked pruning: {total_pruned}/{total_params} parameters ({actual_sparsity*100:.1f}% sparsity)")
        
        # Clear final variables
        del flat_param
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def _create_step_config(self, base_config: PruningConfig, step: int) -> PruningConfig:
        """Create configuration for a specific progressive step."""
        # Calculate step ratio (how much of the total pruning to apply)
        step_ratio = (step + 1) / base_config.progressive_steps
        
        # Create step configuration
        step_config = PruningConfig()
        step_config.strategy = PruningStrategy.HYBRID  # Use hybrid for progressive
        step_config.method = base_config.method
        
        # Scale down structured pruning
        if base_config.text_encoder_layers_to_remove:
            num_layers = len(base_config.text_encoder_layers_to_remove)
            layers_to_remove = int(num_layers * step_ratio)
            step_config.text_encoder_layers_to_remove = base_config.text_encoder_layers_to_remove[:layers_to_remove]
        
        if base_config.transformer_layers_to_remove:
            num_layers = len(base_config.transformer_layers_to_remove)
            layers_to_remove = int(num_layers * step_ratio)
            step_config.transformer_layers_to_remove = base_config.transformer_layers_to_remove[:layers_to_remove]
        
        # Scale down attention head removal
        for layer_idx, heads in base_config.attention_heads_to_remove.items():
            num_heads = len(heads)
            heads_to_remove = int(num_heads * step_ratio)
            step_config.attention_heads_to_remove[layer_idx] = heads[:heads_to_remove]
        
        # Scale down sparsity
        step_config.text_encoder_sparsity = base_config.text_encoder_sparsity * step_ratio
        step_config.transformer_sparsity = base_config.transformer_sparsity * step_ratio
        step_config.vae_sparsity = base_config.vae_sparsity * step_ratio
        
        # Copy other settings
        step_config.target_memory_gb = base_config.target_memory_gb
        step_config.max_quality_loss = base_config.max_quality_loss
        
        return step_config
    
    def _execute_pruning_step(self, model: torch.nn.Module, 
                             step_config: PruningConfig, step: int) -> Dict[str, Any]:
        """Execute a single pruning step."""
        start_time = time.time()
        
        try:
            # Apply pruning using hybrid approach
            result = self._apply_hybrid_pruning(model, step_config)
            
            execution_time = time.time() - start_time
            
            if result.success:
                self.log_info(f"Step {step + 1} completed successfully in {execution_time:.2f}s")
                return {
                    'step': step + 1,
                    'success': True,
                    'pruned_model': result.pruned_model,
                    'metrics': result.metrics,
                    'execution_time': execution_time
                }
            else:
                self.log_error(f"Step {step + 1} failed: {result.error_message}")
                return {
                    'step': step + 1,
                    'success': False,
                    'error': result.error_message
                }
                
        except Exception as e:
            error_msg = f"Error in step {step + 1}: {e}"
            self.log_error(error_msg)
            return {
                'step': step + 1,
                'success': False,
                'error': error_msg
            }
    
    def _should_continue_pruning(self, quality_score: float, 
                                max_quality_loss: float, step: int) -> Tuple[bool, str]:
        """Determine if progressive pruning should continue."""
        quality_loss = 1.0 - quality_score
        
        if quality_loss > max_quality_loss:
            return False, f"Quality loss ({quality_loss:.3f}) exceeds maximum ({max_quality_loss:.3f})"
        
        return True, "Quality within acceptable range"
    
    def _find_component(self, model: torch.nn.Module, component_name: str) -> Optional[nn.Module]:
        """Find a specific component in the model."""
        if component_name == 'text_encoder':
            return self._find_text_encoder(model)
        elif component_name == 'transformer':
            return self._find_transformer(model)
        elif component_name == 'vae':
            return self._find_vae(model)
        else:
            return None
    
    def _find_text_encoder(self, model: torch.nn.Module) -> Optional[nn.Module]:
        """Find text encoder component in model."""
        # For Qwen-Image models, text processing is integrated into the main transformer
        # Check if this is a Qwen-Image model by looking for characteristic components
        model_class_name = type(model).__name__.lower()
        if 'qwen' in model_class_name and ('image' in model_class_name or 'transformer' in model_class_name):
            self.log_debug("Detected Qwen-Image model - text processing is integrated into main transformer")
            # For Qwen-Image, the text processing is part of the main model
            # Look for text-related components within the model
            for name, module in model.named_modules():
                if any(name_part in name.lower() for name_part in ['txt_', 'text_', 'language_', 'time_text_']):
                    self.log_debug(f"Found Qwen-Image text component: {name}")
                    return module
            # If no specific text component found, return the main model itself
            self.log_debug("No specific text component found, using main model for text processing")
            return model
        
        # FINAL OPTIMIZATION: Cache module discovery to prevent redundant traversals
        cache_key = f"text_encoder_modules_{id(model)}"
        if not hasattr(self, '_module_cache'):
            self._module_cache = {}
        
        if cache_key in self._module_cache:
            return self._module_cache[cache_key]
        
        # Traditional text encoder detection for other model types
        for name, module in model.named_modules():
            if any(name_part in name.lower() for name_part in ['text_encoder', 'text_model', 'encoder']):
                self._module_cache[cache_key] = module
                return module
        
        # Try direct attribute access
        for attr_name in ['text_encoder', 'text_model', 'encoder']:
            if hasattr(model, attr_name):
                return getattr(model, attr_name)
        
        return None
    
    def _find_transformer(self, model: torch.nn.Module) -> Optional[nn.Module]:
        """Find transformer component in model."""
        # For Qwen-Image models, the main model IS the transformer
        model_class_name = type(model).__name__.lower()
        if 'qwen' in model_class_name and ('image' in model_class_name or 'transformer' in model_class_name):
            self.log_debug("Detected Qwen-Image model - main model is the transformer")
            return model
        
        # Look for transformer blocks or main transformer components
        for name, module in model.named_modules():
            if any(name_part in name.lower() for name_part in ['transformer_blocks', 'transformer', 'unet', 'diffusion_model']):
                self.log_debug(f"Found transformer component: {name}")
                return module
        
        # Try direct attribute access
        for attr_name in ['transformer', 'unet', 'diffusion_model']:
            if hasattr(model, attr_name):
                return getattr(model, attr_name)
        
        return None
    
    def _find_vae(self, model: torch.nn.Module) -> Optional[nn.Module]:
        """Find VAE component in model."""
        for name, module in model.named_modules():
            if any(name_part in name.lower() for name_part in ['vae', 'autoencoder', 'first_stage_model']):
                return module
        
        # Try direct attribute access
        for attr_name in ['vae', 'autoencoder', 'first_stage_model']:
            if hasattr(model, attr_name):
                return getattr(model, attr_name)
        
        return None
    
    def _find_attention_modules(self, model: torch.nn.Module) -> List[nn.Module]:
        """Find all attention modules in the model."""
        attention_modules = []
        
        for name, module in model.named_modules():
            if 'attention' in name.lower() or 'attn' in name.lower():
                attention_modules.append(module)
        
        return attention_modules
    
    def _find_component_with_mapping(self, model: torch.nn.Module, component_name: str) -> Optional[torch.nn.Module]:
        """Find component with proper name mapping for different model architectures."""
        # Map component names to actual model component names
        name_mapping = {
            'text_encoder': ['text_encoder', 'text_model', 'encoder', 'language_model', 'conditioner'],
            'transformer': ['transformer', 'unet', 'diffusion_model', 'visual', 'model'],
            'vae': ['vae', 'autoencoder', 'first_stage_model']
        }
        
        search_names = name_mapping.get(component_name, [component_name])
        component = self.analyzer._find_component(model, search_names)
        
        # If component not found, try direct attribute access for Qwen-Image models
        if component is None:
            if component_name == 'text_encoder' and hasattr(model, 'language_model'):
                self.log_debug(f"Found component 'language_model' as direct attribute for text_encoder")
                return getattr(model, 'language_model')
            elif component_name == 'transformer' and hasattr(model, 'visual'):
                self.log_debug(f"Found component 'visual' as direct attribute for transformer")
                return getattr(model, 'visual')
        
        # If still not found, check if this is a diffusion pipeline with separate components
        if component is None and hasattr(model, 'components'):
            self.log_debug(f"Checking pipeline components for {component_name}")
            if component_name in model.components:
                component = model.components[component_name]
                self.log_debug(f"Found component '{component_name}' in pipeline components")
                return component
        
        # If still not found, try to find the component in the model's attributes
        if component is None:
            for attr_name in dir(model):
                if not attr_name.startswith('_') and hasattr(model, attr_name):
                    attr_value = getattr(model, attr_name)
                    if hasattr(attr_value, 'parameters') and component_name in attr_name.lower():
                        self.log_debug(f"Found component '{attr_name}' for {component_name}")
                        return attr_value
        
        return component
    
    def _fallback_parameter_pruning(self, model: torch.nn.Module, config: Dict[int, List[int]]):
        """Fallback pruning method that prunes parameters directly when components aren't found."""
        self.log_info("Using fallback parameter pruning method")
        
        # Disable gradients during pruning to prevent autograd issues
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        
        # FINAL OPTIMIZATION: Cache parameter list to prevent redundant iterations
        if not hasattr(self, '_cached_all_params'):
            self._cached_all_params = list(model.parameters())
            self.log_debug(f"Cached {len(self._cached_all_params)} parameters for efficient processing")
        
        all_params = self._cached_all_params
        if not all_params:
            self.log_warning("No parameters found for fallback pruning")
            return
        
        # ULTRA-OPTIMIZATION: Cache parameter count to prevent redundant calculations
        if not hasattr(self, '_cached_param_count'):
            self._cached_param_count = sum(p.numel() for p in all_params)
            self.log_debug(f"Cached total parameter count: {self._cached_param_count:,}")
        total_params = self._cached_param_count
        target_reduction = 0.1  # 10% reduction as fallback
        
        # Prune parameters by setting smallest ones to zero
        for param in all_params:
            if param.dim() > 1:  # Only prune multi-dimensional parameters
                # Get the smallest values
                flat_param = param.view(-1)
                num_to_prune = int(flat_param.numel() * target_reduction)
                
                if num_to_prune > 0:
                    # Find smallest values
                    _, indices = torch.topk(flat_param.abs(), num_to_prune, largest=False)
                    
                    # Create a mask for zeroing out parameters (non-in-place operation)
                    mask = torch.ones_like(flat_param)
                    mask[indices] = 0
                    
                    # Apply the mask (non-in-place operation)
                    with torch.no_grad():
                        param.data = param.data * mask.view(param.shape)
        
        self.log_info(f"Applied fallback pruning with {target_reduction*100:.1f}% parameter reduction")
    
    def _apply_direct_parameter_pruning(self, model: torch.nn.Module, component_type: str, layers_to_remove: List[int]):
        """Apply direct parameter pruning when component structure is not found."""
        self.log_info(f"Applying graceful parameter pruning for {component_type} layers: {layers_to_remove}")
        
        # DETERMINISTIC OPTIMIZATION: Cache parameter discovery to prevent redundant searches
        cache_key = f"direct_params_{component_type}_{id(model)}"
        if not hasattr(self, '_direct_params_cache'):
            self._direct_params_cache = {}
        
        if cache_key in self._direct_params_cache:
            target_params = self._direct_params_cache[cache_key]
            self.log_debug(f"Using cached parameter discovery for {component_type}")
        else:
            target_params = self._discover_relevant_parameters(model, component_type)
            self._direct_params_cache[cache_key] = target_params
        
        if not target_params:
            self.log_warning(f"No relevant parameters found for {component_type}, using adaptive fallback")
            # Use adaptive fallback that works with any model structure
            self._apply_adaptive_fallback_pruning(model, component_type)
            return
        
        # Calculate total parameters for this component
        total_params = sum(p.numel() for _, p in target_params)
        if total_params == 0:
            self.log_warning(f"No parameters to prune for {component_type}")
            return
        
        # Apply adaptive magnitude-based pruning
        pruned_count = self._apply_adaptive_magnitude_pruning(target_params, component_type)
        
        reduction_percentage = (pruned_count / total_params) * 100
        self.log_info(f"Applied graceful parameter pruning to {component_type}: {pruned_count}/{total_params} parameters ({reduction_percentage:.1f}% reduction)")
    
    def _discover_relevant_parameters(self, model: torch.nn.Module, component_type: str) -> List[Tuple[str, torch.Tensor]]:
        """Discover parameters relevant to the component type without hard assumptions - OPTIMIZED."""
        relevant_params = []
        
        # OPTIMIZATION: Limit parameter analysis to prevent excessive processing
        max_params_to_analyze = 100  # Limit to prevent slowdown on very large models
        param_count = 0
        
        # Analyze parameter patterns to understand model structure (cached after first use)
        if not hasattr(self, '_cached_param_analysis'):
            self._cached_param_analysis = self._analyze_parameter_patterns(model)
        param_analysis = self._cached_param_analysis
        
        # Find parameters that might be relevant to the component type
        for name, param in model.named_parameters():
            if param.numel() < 100:  # Skip very small parameters
                continue
            
            param_count += 1
            if param_count > max_params_to_analyze:
                # For very large models, limit analysis to prevent slowdown
                break
            
            # Use semantic analysis instead of hard-coded patterns
            relevance_score = self._calculate_parameter_relevance(name, param, component_type, param_analysis)
            
            if relevance_score > 0.3:  # Threshold for relevance
                relevant_params.append((name, param))
        
        # If no specific matches, fall back to size-based selection
        if not relevant_params:
            self.log_debug("No semantic matches found, using size-based parameter selection")
            # Select the largest parameters as fallback
            all_params = [(name, p) for name, p in model.named_parameters() if p.numel() > 1000]
            all_params.sort(key=lambda x: x[1].numel(), reverse=True)
            relevant_params = all_params[:min(5, len(all_params))]  # Take top 5 largest for speed
        
        return relevant_params
    
    def _analyze_parameter_patterns(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Analyze parameter patterns to understand model structure - OPTIMIZED VERSION."""
        patterns = {
            'parameter_shapes': {},
            'parameter_sizes': [],
            'naming_patterns': {},
            'layer_depths': {}
        }
        
        # OPTIMIZATION: Use more efficient data collection
        total_params = 0
        param_count = 0
        
        for name, param in model.named_parameters():
            param_size = param.numel()
            total_params += param_size
            param_count += 1
            
            # Analyze shapes (only for significant parameters to reduce overhead)
            if param_size > 100:  # Skip tiny parameters
                shape_key = str(param.shape)
                if shape_key not in patterns['parameter_shapes']:
                    patterns['parameter_shapes'][shape_key] = 0
                patterns['parameter_shapes'][shape_key] += 1
            
            # OPTIMIZATION: Only collect sizes for significant parameters
            if param_size > 1000:  # Only track meaningful parameter sizes
                patterns['parameter_sizes'].append(param_size)
            
            # Analyze naming patterns (only for significant parameters)
            if param_size > 100:
                name_parts = name.split('.')
                for i, part in enumerate(name_parts):
                    if part not in patterns['naming_patterns']:
                        patterns['naming_patterns'][part] = {'count': 0, 'depths': set()}
                    patterns['naming_patterns'][part]['count'] += 1
                    patterns['naming_patterns'][part]['depths'].add(i)
        
        # OPTIMIZATION: Calculate statistics more efficiently
        if patterns['parameter_sizes']:
            sorted_sizes = sorted(patterns['parameter_sizes'])
            patterns['size_stats'] = {
                'min': sorted_sizes[0],
                'max': sorted_sizes[-1],
                'mean': total_params / param_count,  # Use total count for mean
                'median': sorted_sizes[len(sorted_sizes)//2]
            }
        else:
            # Fallback for models with only small parameters
            patterns['size_stats'] = {
                'min': 0,
                'max': 0,
                'mean': total_params / param_count if param_count > 0 else 0,
                'median': 0
            }
        
        return patterns
    
    def _calculate_parameter_relevance(self, param_name: str, param: torch.Tensor, 
                                     component_type: str, analysis: Dict[str, Any]) -> float:
        """Calculate how relevant a parameter is to the component type."""
        relevance_score = 0.0
        param_name_lower = param_name.lower()
        component_type_lower = component_type.lower()
        
        # Direct name matching
        if component_type_lower in param_name_lower:
            relevance_score += 0.4
        
        # Semantic matching
        semantic_patterns = {
            'text_encoder': ['text', 'embed', 'token', 'vocab', 'language'],
            'transformer': ['transformer', 'attention', 'layer', 'block', 'head'],
            'vae': ['vae', 'encoder', 'decoder', 'latent'],
            'attention': ['attention', 'attn', 'head', 'query', 'key', 'value']
        }
        
        if component_type in semantic_patterns:
            for pattern in semantic_patterns[component_type]:
                if pattern in param_name_lower:
                    relevance_score += 0.2
        
        # Size-based relevance (larger parameters are often more important)
        size_ratio = param.numel() / analysis['size_stats']['mean']
        if size_ratio > 1.0:
            relevance_score += min(0.2, size_ratio * 0.1)
        
        # Shape-based relevance
        if len(param.shape) >= 2:  # Multi-dimensional parameters are often more important
            relevance_score += 0.1
        
        return min(1.0, relevance_score)  # Cap at 1.0
    
    def _apply_adaptive_magnitude_pruning(self, target_params: List[Tuple[str, torch.Tensor]], 
                                        component_type: str) -> int:
        """Apply magnitude-based pruning with adaptive threshold calculation."""
        if not target_params:
            return 0
        
        # OPTIMIZATION: Use tensor operations instead of Python lists for massive performance improvement
        # Collect magnitudes efficiently using torch operations
        all_magnitudes_tensor = None
        
        for name, param in target_params:
            if param.dim() > 1:  # Only prune multi-dimensional parameters
                magnitudes = param.abs().flatten()
                if all_magnitudes_tensor is None:
                    all_magnitudes_tensor = magnitudes
                else:
                    all_magnitudes_tensor = torch.cat([all_magnitudes_tensor, magnitudes])
        
        if all_magnitudes_tensor is None or all_magnitudes_tensor.numel() == 0:
            return 0
        
        # Use different pruning strategies based on component type
        if component_type == 'text_encoder':
            target_reduction = 0.15  # 15% for text encoder
        elif component_type == 'transformer':
            target_reduction = 0.20  # 20% for transformer
        elif component_type == 'attention':
            target_reduction = 0.25  # 25% for attention
        else:
            target_reduction = 0.10  # 10% for others
        
        # OPTIMIZATION: Use torch.quantile instead of sorting all values - 100x faster!
        threshold = torch.quantile(all_magnitudes_tensor, target_reduction).item()
        
        # Apply pruning
        pruned_count = 0
        for name, param in target_params:
            if param.dim() > 1:
                mask = param.abs() > threshold
                layer_pruned = (~mask).sum().item()
                pruned_count += layer_pruned
                param.data *= mask.float()
                self.log_debug(f"Pruned {layer_pruned} parameters from {name}")
        
        # Clean up the large tensor to free memory immediately
        del all_magnitudes_tensor
        torch.cuda.empty_cache()
        
        return pruned_count
    
    def _apply_adaptive_fallback_pruning(self, model: torch.nn.Module, component_type: str):
        """Apply adaptive fallback pruning when no specific parameters are found."""
        self.log_info(f"Applying adaptive fallback pruning for {component_type}")
        
        # Find the most significant parameters in the model
        all_params = [(name, p) for name, p in model.named_parameters() if p.numel() > 1000]
        
        if not all_params:
            self.log_warning("No significant parameters found for fallback pruning")
            return
        
        # Sort by parameter count (largest first)
        all_params.sort(key=lambda x: x[1].numel(), reverse=True)
        
        # Take a subset of the largest parameters
        target_count = min(5, len(all_params))  # Take up to 5 largest parameters
        target_params = all_params[:target_count]
        
        # Apply conservative pruning
        pruned_count = 0
        for name, param in target_params:
            if param.dim() > 1:
                # Use a conservative threshold
                threshold = param.abs().quantile(0.1)  # Prune bottom 10%
                mask = param.abs() > threshold
                layer_pruned = (~mask).sum().item()
                pruned_count += layer_pruned
                param.data *= mask.float()
                self.log_debug(f"Fallback pruned {layer_pruned} parameters from {name}")
        
        self.log_info(f"Adaptive fallback pruning: {pruned_count} parameters")
    
    def _compute_pruning_metrics(self, original_model: torch.nn.Module, 
                                pruned_model: torch.nn.Module, 
                                config: PruningConfig) -> PruningMetrics:
        """Compute metrics for the pruning operation."""
        # FINAL OPTIMIZATION: Cache parameter counting to prevent redundant calculations
        if not hasattr(self, '_cached_original_params'):
            self._cached_original_params = sum(p.numel() for p in original_model.parameters())
            self.log_debug(f"Cached original parameter count: {self._cached_original_params:,}")
        
        original_params = self._cached_original_params
        pruned_params = sum((p != 0).sum().item() for p in pruned_model.parameters())
        parameter_reduction = (original_params - pruned_params) / original_params if original_params > 0 else 0.0
        
        # Estimate memory usage based on actual model dtype
        original_memory = self._estimate_memory_from_dtype(original_model, original_params)
        pruned_memory = self._estimate_memory_from_dtype(pruned_model, pruned_params)
        memory_reduction = (original_memory - pruned_memory) / original_memory if original_memory > 0 else 0.0
        
        # Count removed components
        layers_removed = len(config.text_encoder_layers_to_remove) + len(config.transformer_layers_to_remove)
        attention_heads_removed = sum(len(heads) for heads in config.attention_heads_to_remove.values())
        
        # Calculate actual sparsity achieved
        total_original_params = sum(p.numel() for p in original_model.parameters())
        total_zero_params = sum((p == 0).sum().item() for p in pruned_model.parameters())
        actual_sparsity = total_zero_params / total_original_params if total_original_params > 0 else 0.0
        
        # Debug logging
        self.log_debug(f"Parameter counting: Original={total_original_params:,}, Non-zero={pruned_params:,}, Zero={total_zero_params:,}")
        self.log_debug(f"Actual sparsity achieved: {actual_sparsity*100:.2f}%")
        
        # Calculate average sparsity applied (use actual sparsity achieved)
        sparsity_values = [config.text_encoder_sparsity, config.transformer_sparsity, config.vae_sparsity]
        sparsity_values = [s for s in sparsity_values if s > 0]  # Only non-zero sparsities
        avg_sparsity = actual_sparsity  # Use actual sparsity achieved rather than target
        
        return PruningMetrics(
            original_parameters=original_params,
            pruned_parameters=pruned_params,
            parameter_reduction=parameter_reduction,
            original_memory_gb=original_memory,
            pruned_memory_gb=pruned_memory,
            memory_reduction=memory_reduction,
            inference_time_seconds=self._measure_inference_time(pruned_model),
            memory_peak_gb=pruned_memory,
            quality_score=self.quality_evaluator.evaluate_model_quality(pruned_model),
            layers_removed=layers_removed,
            attention_heads_removed=attention_heads_removed,
            sparsity_applied=avg_sparsity
        )
    
    def _compute_model_metrics(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Compute original model metrics for comparison."""
        total_params = sum(p.numel() for p in model.parameters())
        memory_estimate = self.memory_utils.estimate_model_memory(model)
        
        return {
            'total_parameters': total_params,
            'memory_gb': memory_estimate,
            'model_size_mb': total_params * 4 / (1024 * 1024)  # Assuming float32
        }
    
    def print_analysis_results(self, analysis: ModelAnalysis):
        """Print model analysis results."""
        print("\n" + "="*50)
        print("MODEL ANALYSIS RESULTS")
        print("="*50)
        
        print(f"Total parameters: {analysis.total_parameters:,} ({analysis.total_parameters/1e9:.2f}B)")
        
        print(f"\nMemory usage:")
        for component, memory in analysis.memory_usage.items():
            print(f"  {component}: {memory:.2f} GB")
        
        print(f"\nText encoder:")
        text_encoder_estimated = analysis.text_encoder.get('estimated', False)
        print(f"  Layers: {analysis.text_encoder.get('num_layers', 'N/A')}{' (estimated)' if text_encoder_estimated else ''}")
        print(f"  Hidden size: {analysis.text_encoder.get('hidden_size', 'N/A')}{' (estimated)' if text_encoder_estimated else ''}")
        print(f"  Attention heads: {analysis.text_encoder.get('num_attention_heads', 'N/A')}{' (estimated)' if text_encoder_estimated else ''}")
        
        print(f"\nTransformer:")
        transformer_estimated = analysis.transformer.get('estimated', False)
        print(f"  Layers: {analysis.transformer.get('num_layers', 'N/A')}{' (estimated)' if transformer_estimated else ''}")
        print(f"  Attention heads: {analysis.transformer.get('num_attention_heads', 'N/A')}{' (estimated)' if transformer_estimated else ''}")
        print(f"  Head dimension: {analysis.transformer.get('attention_head_dim', 'N/A')}{' (estimated)' if transformer_estimated else ''}")
        
        print(f"\nVAE:")
        vae_estimated = analysis.vae.get('estimated', False)
        vae_params = analysis.vae.get('num_parameters', 'N/A')
        if isinstance(vae_params, int):
            print(f"  Parameters: {vae_params:,}{' (estimated)' if vae_estimated else ''}")
        else:
            print(f"  Parameters: {vae_params}{' (estimated)' if vae_estimated else ''}")
        print(f"  Latent dim: {analysis.vae.get('latent_dim', 'N/A')}{' (estimated)' if vae_estimated else ''}")
        
        print("="*50)
    
    def print_pruning_results(self, result: PruningResult):
        """Print pruning operation results."""
        if not result.success:
            print(f"\n❌ Pruning failed: {result.error_message}")
            return
        
        metrics = result.metrics
        if metrics is None:
            print("\n✅ Pruning completed successfully!")
            return
        
        print("\n" + "="*50)
        print("PRUNING RESULTS")
        print("="*50)
        
        print(f"Parameters:")
        print(f"  Original: {metrics.original_parameters:,} ({metrics.original_parameters/1e9:.2f}B)")
        print(f"  Pruned: {metrics.pruned_parameters:,} ({metrics.pruned_parameters/1e9:.2f}B)")
        print(f"  Reduction: {metrics.parameter_reduction*100:.1f}%")
        
        print(f"\nMemory Usage:")
        print(f"  Original: {metrics.original_memory_gb:.2f} GB")
        print(f"  Pruned: {metrics.pruned_memory_gb:.2f} GB")
        print(f"  Reduction: {metrics.memory_reduction*100:.1f}%")
        
        print(f"\nQuality Score: {metrics.quality_score:.3f}")
        print(f"Layers Removed: {metrics.layers_removed}")
        print(f"Attention Heads Removed: {metrics.attention_heads_removed}")
        
        print("="*50)


def create_pruning_config_from_args(args) -> PruningConfig:
    """Create pruning configuration from command line arguments."""
    # Start with preset if provided
    if args.preset:
        presets = create_pruning_presets()
        config = presets[args.preset]
    else:
        # Create custom configuration
        config = PruningConfig()
    
    # Override with command line arguments
    config.strategy = PruningStrategy(args.strategy)
    config.method = PruningMethod(args.method)
    
    # Structured pruning options
    if args.text_encoder_layers:
        config.text_encoder_layers_to_remove = args.text_encoder_layers
    if args.transformer_layers:
        config.transformer_layers_to_remove = args.transformer_layers
    if args.attention_heads:
        config.attention_heads_to_remove = parse_attention_heads(args.attention_heads)
    
    # Unstructured pruning options
    if args.text_encoder_sparsity > 0:
        config.text_encoder_sparsity = args.text_encoder_sparsity
    if args.transformer_sparsity > 0:
        config.transformer_sparsity = args.transformer_sparsity
    if args.vae_sparsity > 0:
        config.vae_sparsity = args.vae_sparsity
    
    # Progressive pruning options
    config.progressive_steps = args.progressive_steps
    config.evaluation_interval = args.evaluation_interval
    
    # Memory and quality options
    if args.target_memory:
        config.target_memory_gb = args.target_memory
    config.max_quality_loss = args.max_quality_loss
    
    # Architecture preservation
    config.preserve_architecture = args.preserve_architecture
    
    # Data type options
    config.model_dtype = args.model_dtype
    config.use_mixed_precision = args.use_mixed_precision
    
    # Additional optimization options
    config.enable_quantization = args.enable_quantization
    config.enable_compilation = args.enable_compilation
    config.enable_memory_optimization = args.enable_memory_optimization
    config.enable_inference_optimization = args.enable_inference_optimization
    config.quantization_type = args.quantization_type
    config.compilation_method = args.compilation_method
    config.enable_gradient_checkpointing = args.enable_gradient_checkpointing
    config.enable_attention_optimization = args.enable_attention_optimization
    config.enable_fast_math = args.enable_fast_math
    config.enable_module_fusion = args.enable_module_fusion
    
    # Testing options
    config.run_diffusers_test = args.run_diffusers_test
    
    return config


def parse_attention_heads(heads_str: str) -> dict:
    """Parse attention heads string into dictionary."""
    heads_dict = {}
    
    # Format: "layer_idx:head1,head2;layer_idx:head3,head4"
    for layer_spec in heads_str.split(';'):
        if ':' in layer_spec:
            layer_idx, heads = layer_spec.split(':', 1)
            layer_idx = int(layer_idx)
            heads_list = [int(h) for h in heads.split(',')]
            heads_dict[layer_idx] = heads_list
    
    return heads_dict


def print_pruning_config(config: PruningConfig):
    """Print the pruning configuration."""
    print("\n" + "="*50)
    print("PRUNING CONFIGURATION")
    print("="*50)
    print(f"Strategy: {config.strategy.value}")
    print(f"Method: {config.method.value}")
    
    if config.text_encoder_layers_to_remove:
        print(f"Text encoder layers to remove: {config.text_encoder_layers_to_remove}")
    if config.transformer_layers_to_remove:
        print(f"Transformer layers to remove: {config.transformer_layers_to_remove}")
    if config.attention_heads_to_remove:
        print(f"Attention heads to remove: {config.attention_heads_to_remove}")
    
    print(f"Text encoder sparsity: {config.text_encoder_sparsity*100:.1f}%")
    print(f"Transformer sparsity: {config.transformer_sparsity*100:.1f}%")
    print(f"VAE sparsity: {config.vae_sparsity*100:.1f}%")
    
    if config.target_memory_gb:
        print(f"Target memory: {config.target_memory_gb:.1f} GB")
    print(f"Max quality loss: {config.max_quality_loss*100:.1f}%")
    print("="*50)


def list_presets():
    """List available pruning presets."""
    presets = create_pruning_presets()
    descriptions = get_preset_descriptions()
    
    print("\nAvailable Pruning Presets:")
    print("="*50)
    
    for name, config in presets.items():
        description = descriptions.get(name, "No description available")
        print(f"\n{name.upper()}:")
        print(f"  Description: {description}")
        print(f"  Strategy: {config.strategy.value}")
        print(f"  Target memory: {config.target_memory_gb:.1f} GB")
        print(f"  Max quality loss: {config.max_quality_loss*100:.1f}%")
        print(f"  Text encoder sparsity: {config.text_encoder_sparsity*100:.1f}%")
        print(f"  Transformer sparsity: {config.transformer_sparsity*100:.1f}%")
        print(f"  VAE sparsity: {config.vae_sparsity*100:.1f}%")
    
    print("="*50)


def main():
    """Main entry point for the unified pruning system."""
    parser = argparse.ArgumentParser(
        description="Unified Qwen-Image Model Pruning System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic pruning with preset
  python unified_pruner.py --model_path ../qwen-image-model --preset aggressive

  # Custom pruning configuration
  python unified_pruner.py --model_path ../qwen-image-model --text_encoder_sparsity 0.3 --transformer_sparsity 0.4

  # Target memory optimization
  python unified_pruner.py --model_path ../qwen-image-model --target_memory 4.0

  # Analyze model only
  python unified_pruner.py --model_path ../qwen-image-model --analyze_only

  # List available presets
  python unified_pruner.py --list_presets
        """
    )
    
    # Model and output options
    parser.add_argument("--model_path", default="../qwen-image-model", 
                       help="Path to Qwen-Image model")
    parser.add_argument("--output_path", default="../qwen-image-model-pruned", 
                       help="Output path for pruned model")
    
    # Pruning strategy options
    parser.add_argument("--preset", choices=list(create_pruning_presets().keys()),
                       help="Use a predefined pruning preset")
    parser.add_argument("--strategy", choices=["structured", "unstructured", "hybrid", "progressive"],
                       default="hybrid", help="Pruning strategy")
    parser.add_argument("--method", choices=["magnitude", "gradient", "activation", "taylor", "snip", "grasp"],
                       default="magnitude", help="Pruning method")
    
    # Structured pruning options
    parser.add_argument("--text_encoder_layers", type=int, nargs="+",
                       help="Text encoder layers to remove (indices)")
    parser.add_argument("--transformer_layers", type=int, nargs="+",
                       help="Transformer layers to remove (indices)")
    parser.add_argument("--attention_heads", type=str,
                       help="Attention heads to remove (format: 'layer_idx:head1,head2;layer_idx:head3,head4')")
    
    # Unstructured pruning options
    parser.add_argument("--text_encoder_sparsity", type=float, default=0.0,
                       help="Text encoder sparsity (0.0-1.0)")
    parser.add_argument("--transformer_sparsity", type=float, default=0.0,
                       help="Transformer sparsity (0.0-1.0)")
    parser.add_argument("--vae_sparsity", type=float, default=0.0,
                       help="VAE sparsity (0.0-1.0)")
    
    # Progressive pruning options
    parser.add_argument("--progressive_steps", type=int, default=5,
                       help="Number of progressive pruning steps")
    parser.add_argument("--evaluation_interval", type=int, default=1,
                       help="Evaluation interval for progressive pruning")
    
    # Memory and quality options
    parser.add_argument("--target_memory", type=float,
                       help="Target memory usage in GB")
    parser.add_argument("--max_quality_loss", type=float, default=0.15,
                       help="Maximum acceptable quality loss (0.0-1.0)")
    
    # Analysis and utility options
    parser.add_argument("--analyze_only", action="store_true",
                       help="Only analyze the model, don't prune")
    parser.add_argument("--list_presets", action="store_true",
                       help="List available pruning presets")
    parser.add_argument("--preserve_architecture", action="store_true", default=True,
                       help="Preserve model architecture during pruning (default: True)")
    
    # Data type options
    parser.add_argument("--model_dtype", choices=["float32", "float16", "bfloat16"], default="float32",
                       help="Model data type (default: float32)")
    parser.add_argument("--use_mixed_precision", action="store_true",
                       help="Enable mixed precision training/inference")
    
    # Testing options
    parser.add_argument("--use_dummy_model", action="store_true",
                       help="Use dummy model for testing when real model can't be loaded")
    
    # Memory management options
    parser.add_argument("--force_cpu", action="store_true",
                       help="Force CPU usage instead of GPU (useful when GPU memory is low)")
    parser.add_argument("--clear_gpu_cache", action="store_true",
                       help="Clear GPU cache before loading model")
    parser.add_argument("--memory_efficient", action="store_true",
                       help="Use memory-efficient pruning (in-place, chunked processing)")
    parser.add_argument("--ultra_aggressive_memory", action="store_true",
                       help="Use ultra-aggressive memory management (emergency cleanup, smaller chunks)")
    parser.add_argument("--extreme_memory", action="store_true",
                       help="Use extreme memory management (micro-chunking, dynamic allocation, 85% threshold)")
    parser.add_argument("--pinhole_memory", action="store_true",
                       help="Use mega ultra-conservative pinhole memory management (100K chunks, 75% threshold, 70% memory limit)")
    parser.add_argument("--nano_memory", action="store_true",
                       help="Use nano chunking for extreme OOM situations (10K chunks, 70% threshold, 60% memory limit)")
    parser.add_argument("--pico_memory", action="store_true",
                       help="Use pico chunking for ultimate OOM prevention (1K chunks, 65% threshold, 50% memory limit)")
    parser.add_argument("--advanced_cpu", action="store_true",
                       help="Use advanced CPU-based pruning with chunked processing and memory management")
    parser.add_argument("--cpu_chunk_size", type=int, default=1000000,
                       help="CPU chunk size for large parameter processing (default: 1M)")
    parser.add_argument("--cpu_sample_size", type=int, default=100000,
                       help="CPU sample size for threshold calculation (default: 100K)")
    parser.add_argument("--cpu_optimization", type=int, choices=[0, 1, 2, 3, 4], default=2,
                       help="CPU optimization level: 0=basic, 1=memory, 2=balanced, 3=performance, 4=high-performance (default: 2)")
    parser.add_argument("--high_performance_cpu", action="store_true",
                       help="Enable high-performance CPU mode for systems with 200GB+ RAM (auto-detects and optimizes)")
    
    # Model saving options
    parser.add_argument("--no_unique_names", action="store_true",
                       help="Disable unique model naming (models will overwrite existing ones)")
    
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    
    # Additional optimization options
    parser.add_argument("--enable_quantization", action="store_true",
                       help="Enable quantization optimization")
    parser.add_argument("--enable_compilation", action="store_true",
                       help="Enable model compilation optimization")
    parser.add_argument("--enable_memory_optimization", action="store_true", default=True,
                       help="Enable memory optimization (default: True)")
    parser.add_argument("--enable_inference_optimization", action="store_true", default=True,
                       help="Enable inference optimization (default: True)")
    parser.add_argument("--quantization_type", choices=["dynamic", "static", "mixed_precision", "bfloat16", "int8", "int4"], 
                       default="dynamic", help="Type of quantization to apply")
    parser.add_argument("--compilation_method", choices=["trace", "script", "onnx"], 
                       default="trace", help="Method for model compilation")
    parser.add_argument("--enable_gradient_checkpointing", action="store_true",
                       help="Enable gradient checkpointing for memory efficiency")
    parser.add_argument("--enable_attention_optimization", action="store_true", default=True,
                       help="Enable attention mechanism optimization (default: True)")
    parser.add_argument("--enable_fast_math", action="store_true", default=True,
                       help="Enable fast math operations (default: True)")
    parser.add_argument("--enable_module_fusion", action="store_true",
                       help="Enable module fusion optimization")
    
    # Testing options
    parser.add_argument("--run_diffusers_test", action="store_true",
                       help="Run diffusers test after pruning completes")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger(verbose=args.verbose)
    logger = get_logger()
    
    # Handle special commands
    if args.list_presets:
        list_presets()
        return 0
    
    # Validate model path
    if not os.path.exists(args.model_path):
        print(f"Error: Model path '{args.model_path}' does not exist")
        return 1
    
    # Initialize memory utils
    memory_utils = MemoryUtils()
    memory_utils.print_memory_usage("Initial")
    
    try:
        # Clear GPU cache if requested
        if args.clear_gpu_cache and torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("GPU cache cleared")
        
        # Initialize unified pruner
        pruner = UnifiedPruner(args.model_path, force_cpu=args.force_cpu)
        
        # Enable memory-efficient pruning if requested
        if args.memory_efficient:
            pruner.log_info("Memory-efficient pruning enabled")
        
        # Enable ultra-aggressive memory management if requested
        if args.ultra_aggressive_memory:
            pruner.ultra_aggressive_memory = True
            pruner.memory_check_interval = 25  # Check memory every 25 operations
            pruner.log_info("Ultra-aggressive memory management enabled")
        
        # Enable extreme memory management if requested
        if args.extreme_memory:
            pruner.extreme_memory_mode = True
            pruner.ultra_aggressive_memory = True
            pruner.memory_check_interval = 10  # Check memory every 10 operations
            pruner.memory_threshold = 0.85  # Trigger cleanup at 85% usage
            pruner.micro_chunk_size = 500000  # 500K parameters per micro-chunk
            pruner.log_info("Extreme memory management enabled (micro-chunking, 85% threshold)")
        
        # Enable mega ultra-conservative pinhole memory management if requested
        if args.pinhole_memory:
            pruner.mega_ultra_conservative = True
            pruner.extreme_memory_mode = True
            pruner.ultra_aggressive_memory = True
            pruner.memory_check_interval = 5  # Check memory every 5 operations
            pruner.pinhole_memory_threshold = 0.75  # Trigger cleanup at 75% usage
            pruner.pinhole_chunk_size = 100000  # 100K parameters per pinhole chunk
            pruner.pinhole_memory_fraction = 0.70  # Use only 70% of GPU memory
            pruner.log_info("Mega ultra-conservative pinhole memory management enabled (100K chunks, 75% threshold, 70% memory limit)")
        
        # Enable nano chunking for extreme OOM situations if requested
        if args.nano_memory:
            pruner.nano_chunking = True
            pruner.mega_ultra_conservative = True
            pruner.extreme_memory_mode = True
            pruner.ultra_aggressive_memory = True
            pruner.memory_check_interval = 1  # Check memory every operation
            pruner.nano_memory_threshold = 0.70  # Trigger cleanup at 70% usage
            pruner.nano_chunk_size = 10000  # 10K parameters per nano chunk
            pruner.nano_memory_fraction = 0.60  # Use only 60% of GPU memory
            pruner.log_info("Nano chunking for extreme OOM situations enabled (10K chunks, 70% threshold, 60% memory limit)")
        
        # Enable pico chunking for ultimate OOM prevention if requested
        if args.pico_memory:
            pruner.pico_chunking = True
            pruner.nano_chunking = True
            pruner.mega_ultra_conservative = True
            pruner.extreme_memory_mode = True
            pruner.ultra_aggressive_memory = True
            pruner.memory_check_interval = 1  # Check memory every operation
            pruner.pico_memory_threshold = 0.65  # Trigger cleanup at 65% usage
            pruner.pico_chunk_size = 1000  # 1K parameters per pico chunk
            pruner.pico_memory_fraction = 0.50  # Use only 50% of GPU memory
            pruner.log_info("Pico chunking for ultimate OOM prevention enabled (1K chunks, 65% threshold, 50% memory limit)")
        
        # Enable advanced CPU-based pruning if requested
        if args.advanced_cpu or args.high_performance_cpu:
            pruner.cpu_memory_management = True
            pruner.cpu_parallel_processing = True
            pruner.cpu_chunk_size = args.cpu_chunk_size
            pruner.cpu_sample_size = args.cpu_sample_size
            pruner.cpu_optimization_level = args.cpu_optimization
            
            # Override with high-performance settings if requested
            if args.high_performance_cpu:
                pruner.log_info("High-performance CPU mode enabled - auto-optimizing for large memory systems")
                pruner.cpu_optimization_level = 4
                pruner.cpu_chunk_size = 10000000  # 10M chunks
                pruner.cpu_sample_size = 1000000  # 1M samples
            else:
                # Configure optimization level
                if args.cpu_optimization == 0:  # Basic
                    pruner.cpu_memory_management = False
                    pruner.cpu_parallel_processing = False
                elif args.cpu_optimization == 1:  # Memory
                    pruner.cpu_chunk_size = min(pruner.cpu_chunk_size, 500000)  # 500K chunks
                    pruner.cpu_sample_size = min(pruner.cpu_sample_size, 50000)  # 50K samples
                elif args.cpu_optimization == 3:  # Performance
                    pruner.cpu_chunk_size = max(pruner.cpu_chunk_size, 2000000)  # 2M chunks
                    pruner.cpu_sample_size = max(pruner.cpu_sample_size, 200000)  # 200K samples
                elif args.cpu_optimization == 4:  # High-Performance
                    pruner.cpu_chunk_size = max(pruner.cpu_chunk_size, 10000000)  # 10M chunks
                    pruner.cpu_sample_size = max(pruner.cpu_sample_size, 1000000)  # 1M samples
            
            pruner.log_info(f"Advanced CPU-based pruning enabled (chunk: {pruner.cpu_chunk_size:,}, sample: {pruner.cpu_sample_size:,}, optimization: {pruner.cpu_optimization_level})")
        
        # Set verbose flag for memory management logging
        pruner._verbose = args.verbose
        
        if args.analyze_only:
            # Only analyze the model
            print("Analyzing model structure...")
            analysis = pruner.analyze_model(use_dummy_model=args.use_dummy_model)
            pruner.print_analysis_results(analysis)
            return 0
        
        # Create pruning configuration
        config = create_pruning_config_from_args(args)
        
        # Print configuration
        print_pruning_config(config)
        
        # Perform pruning
        print("Starting unified model pruning...")
        use_unique_names = not args.no_unique_names
        result = pruner.prune_model(config, args.output_path, use_dummy_model=args.use_dummy_model, use_unique_names=use_unique_names)
        
        # Print results
        pruner.print_pruning_results(result)
        
        if result.success:
            print(f"\n✅ Pruning completed successfully!")
            if result.saved_path:
                print(f"Pruned model saved to: {result.saved_path}")
            else:
                print(f"Pruned model saved to: {args.output_path}")
        else:
            print(f"\n❌ Pruning failed: {result.error_message}")
            return 1
        
        # Print final memory usage
        memory_utils.print_memory_usage("Final")
        
        return 0
        
    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
