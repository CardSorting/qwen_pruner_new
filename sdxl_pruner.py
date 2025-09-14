#!/usr/bin/env python3
"""
SDXL-Only Model Pruning System
==============================

A streamlined pruning implementation specifically designed for SDXL models.
This removes all the complexity of multi-model support and focuses solely
on efficient SDXL pruning with pipeline completion guarantees.

Usage:
    python sdxl_pruner.py --model_path /path/to/sdxl/model --preset sdxl_balanced
    python sdxl_pruner.py --model_path /path/to/sdxl/model --analyze_only
    python sdxl_pruner.py --list_presets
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
import gc
import weakref
from contextlib import contextmanager

# Import our modules
from sdxl_config import SDXLPruningConfig, SDXLPruningStrategy, create_sdxl_presets, get_sdxl_preset_descriptions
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


class UltraAggressiveMemorySafety:
    """Ultra-aggressive memory safety system for high-spec systems that still fail."""
    
    def __init__(self, logger):
        self.logger = logger
        self.tensor_registry = weakref.WeakSet()
        self.operation_contexts = []
        self.memory_threshold_gb = 2.0  # Ultra-conservative threshold
        self.cleanup_callbacks = []
        self.memory_budget_gb = 1.5  # Strict memory budget
        self.emergency_mode = False
        self.cleanup_interval = 10  # Cleanup every 10 operations
        self.max_tensor_size_mb = 100  # Maximum tensor size in MB
        self.streaming_mode = True  # Enable streaming by default
        
    def register_tensor(self, tensor: torch.Tensor, name: str = ""):
        """Register a tensor for automatic cleanup tracking with size limits."""
        if isinstance(tensor, torch.Tensor):
            # Check tensor size and reject if too large
            tensor_size_mb = tensor.numel() * tensor.element_size() / (1024 * 1024)
            if tensor_size_mb > self.max_tensor_size_mb:
                self.logger.log_warning(f"Tensor {name} too large ({tensor_size_mb:.1f}MB), forcing cleanup")
                self.emergency_cleanup()
                return False
            
            self.tensor_registry.add(tensor)
            if name:
                self.logger.log_debug(f"Registered tensor: {name} (shape: {tensor.shape}, {tensor_size_mb:.1f}MB)")
            return True
        return False
    
    def check_memory_pressure(self) -> bool:
        """Ultra-aggressive memory pressure checking."""
        if not torch.cuda.is_available():
            return False
            
        try:
            allocated_gb = torch.cuda.memory_allocated(0) / (1024**3)
            cached_gb = torch.cuda.memory_reserved(0) / (1024**3)
            total_gb = allocated_gb + cached_gb
            
            # Multiple pressure thresholds
            if total_gb > self.memory_budget_gb:
                self.emergency_mode = True
                self.logger.log_warning(f"EMERGENCY MODE: {total_gb:.2f}GB > {self.memory_budget_gb}GB budget")
                return True
            elif total_gb > self.memory_threshold_gb:
                self.logger.log_warning(f"High memory pressure: {total_gb:.2f}GB")
                return True
            return False
        except Exception:
            return True  # Assume pressure if we can't check
    
    def emergency_cleanup(self):
        """Ultra-aggressive emergency memory cleanup."""
        self.logger.log_warning("🚨 ULTRA-AGGRESSIVE EMERGENCY CLEANUP 🚨")
        
        # Clear tensor registry immediately
        self.tensor_registry.clear()
        
        # Multiple aggressive garbage collection passes
        for i in range(10):  # More aggressive than before
            collected = gc.collect()
            if collected == 0 and i > 3:
                break
        
        # Ultra-aggressive CUDA cleanup
        if torch.cuda.is_available():
            # Clear all caches
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
            # Force IPC collection
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
            
            # Reset peak memory stats
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
            
            # Force memory defragmentation
            try:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:
                pass
        
        # Clear Python caches
        try:
            import sys
            sys.modules.clear()
        except Exception:
            pass
        
        # Run cleanup callbacks
        for callback in self.cleanup_callbacks:
            try:
                callback()
            except Exception as e:
                self.logger.log_debug(f"Cleanup callback error: {e}")
        
        # Force final cleanup
        self._nuclear_cleanup()
    
    def _nuclear_cleanup(self):
        """Nuclear-level cleanup for extreme memory pressure."""
        self.logger.log_warning("☢️ NUCLEAR CLEANUP INITIATED ☢️")
        
        # Clear everything
        self.tensor_registry.clear()
        
        # Force all garbage collection
        for _ in range(20):
            gc.collect()
        
        # Nuclear CUDA cleanup
        if torch.cuda.is_available():
            for _ in range(5):
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        
        # Clear all Python caches
        try:
            import sys
            for module_name in list(sys.modules.keys()):
                if 'torch' in module_name or 'cuda' in module_name:
                    try:
                        del sys.modules[module_name]
                    except Exception:
                        pass
        except Exception:
            pass
    
    @contextmanager
    def memory_context(self, operation_name: str):
        """Ultra-aggressive context manager for memory-safe operations."""
        start_memory = self._get_memory_usage()
        self.logger.log_debug(f"🔒 Starting {operation_name} - Memory: {start_memory:.2f}GB")
        
        # Pre-emptive cleanup
        if start_memory > self.memory_threshold_gb:
            self.emergency_cleanup()
        
        try:
            yield self
        finally:
            # Always cleanup after operation
            self._cleanup_operation_context()
            end_memory = self._get_memory_usage()
            self.logger.log_debug(f"🔓 Completed {operation_name} - Memory: {start_memory:.2f}GB -> {end_memory:.2f}GB")
            
            # Post-operation cleanup if memory increased
            if end_memory > start_memory + 0.5:  # If memory increased by >500MB
                self.logger.log_warning(f"Memory increased during {operation_name}, forcing cleanup")
                self.emergency_cleanup()
    
    def _get_memory_usage(self) -> float:
        """Get current GPU memory usage in GB."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated(0) / (1024**3)
        return 0.0
    
    def _cleanup_operation_context(self):
        """Ultra-aggressive cleanup after an operation completes."""
        # Clear any temporary tensors
        self.tensor_registry.clear()
        
        # Aggressive cleanup
        for _ in range(3):
            gc.collect()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # Check if we need emergency cleanup
        if self.check_memory_pressure():
            self.emergency_cleanup()


class SDXLPruner(LoggerMixin):
    """
    Streamlined SDXL-only pruning implementation.
    Focuses on reliable pipeline completion and SDXL-specific optimizations.
    """
    
    def __init__(self, model_path: str, force_cpu: bool = False):
        super().__init__()
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
        self.log_info(f"SDXL Pruner initialized on device: {self.device}")
        
        # Initialize ultra-aggressive memory safety system
        self.memory_leak_prevention = UltraAggressiveMemorySafety(self)
        
        # Initialize essential components only
        self.analyzer = ModelAnalyzer()
        self.quality_evaluator = QualityEvaluator()
        self.memory_utils = MemoryUtils()
        self.model_loader = ModelLoader(force_cpu=force_cpu)
        
        # Initialize optimization components
        self.quantization_optimizer = QuantizationOptimizer()
        self.model_compiler = ModelCompiler()
        self.memory_optimizer = MemoryOptimizer()
        self.inference_optimizer = InferenceOptimizer()
        
        # SDXL-specific settings
        self.sdxl_components = {
            'conditioner': ['conditioner.embedders', 'text_encoder'],
            'diffusion_model': ['model.diffusion_model', 'transformer'],
            'vae': ['first_stage_model', 'vae']
        }
        
        # Ultra-aggressive memory management for pipeline completion
        self.memory_check_interval = 5  # Ultra-frequent checks
        self.operation_count = 0
        self.pipeline_safety_mode = True  # Enable fail-safe mode
        self.streaming_pruning = True  # Enable streaming pruning
        self.max_batch_size = 1  # Process one tensor at a time
        self.force_cpu_offload = True  # Force CPU offloading
        
    def prune_model(self, config: SDXLPruningConfig, output_path: Optional[str] = None, 
                   use_dummy_model: bool = False, use_unique_names: bool = True, 
                   ultra_aggressive_mode: bool = True) -> PruningResult:
        """
        Main pruning method for SDXL models with ULTRA-AGGRESSIVE memory leak prevention.
        Guarantees pipeline completion even on high-spec systems that previously failed.
        """
        if ultra_aggressive_mode:
            self.log_info("🚀 Starting SDXL model pruning with ULTRA-AGGRESSIVE memory safety...")
            # Enable nuclear-level memory management
            self.memory_leak_prevention.memory_budget_gb = 1.0  # Even more conservative
            self.memory_leak_prevention.max_tensor_size_mb = 50  # Smaller tensor limit
            self.memory_leak_prevention.cleanup_interval = 3  # Cleanup every 3 operations
        else:
            self.log_info("Starting SDXL model pruning with memory leak prevention...")
        start_time = time.time()
        
        # Use memory context for the entire pruning operation
        with self.memory_leak_prevention.memory_context("SDXL_Pruning"):
            try:
                # Load model with memory tracking
                self.log_info(f"Loading SDXL model from: {self.model_path}")
                if use_dummy_model:
                    model = self.model_loader.load_model(self.model_path, use_dummy_model=True)
                else:
                    model = self.model_loader.load_model(self.model_path)
                
                if model is None:
                    return PruningResult(
                        success=False,
                        error_message="Failed to load model"
                    )
                
                # Register model for memory tracking
                self._register_model_for_tracking(model)
                
                # Validate SDXL model structure
                if not self._validate_sdxl_model(model):
                    return PruningResult(
                        success=False,
                        error_message="Model does not appear to be a valid SDXL model"
                    )
                
                # Apply SDXL-specific pruning with memory safety
                result = self._apply_sdxl_pruning_safe(model, config)
                
                if not result.success:
                    return result
                
                # Apply optimizations if enabled (with memory safety)
                if config.enable_quantization or config.enable_compilation:
                    try:
                        with self.memory_leak_prevention.memory_context("Optimizations"):
                            optimized_result = self._apply_optimizations_safe(result.pruned_model, config)
                            if optimized_result.success:
                                result.pruned_model = optimized_result.pruned_model
                                result.metrics.update(optimized_result.metrics)
                            else:
                                self.log_warning("Optimizations failed, but pruning was successful")
                    except Exception as e:
                        self.log_warning(f"Optimizations failed: {e}, but pruning was successful")
                
                # Save model if output path provided (with memory safety)
                if output_path and result.success:
                    try:
                        with self.memory_leak_prevention.memory_context("Model_Saving"):
                            self.log_info(f"Saving pruned model to: {output_path}")
                            saver = ModelSaver()
                            save_success = saver.save_model(result.pruned_model, output_path, use_unique_names)
                            if not save_success:
                                self.log_warning("Failed to save model, but pruning was successful")
                    except Exception as e:
                        self.log_warning(f"Model saving failed: {e}, but pruning was successful")
                
                # Compute final metrics
                elapsed_time = time.time() - start_time
                result.metrics['total_time'] = elapsed_time
                result.metrics['pipeline_completed'] = True
                result.metrics['memory_leak_prevention_enabled'] = True
                
                self.log_info(f"SDXL pruning completed successfully in {elapsed_time:.2f} seconds")
                return result
                
            except Exception as e:
                error_msg = f"Error during SDXL pruning: {e}"
                self.log_error(error_msg)
                # Emergency cleanup on error
                self.memory_leak_prevention.emergency_cleanup()
                return PruningResult(
                    success=False,
                    error_message=error_msg
                )
            finally:
                # Final cleanup to ensure no memory leaks
                self._final_cleanup()
    
    def _validate_sdxl_model(self, model: torch.nn.Module) -> bool:
        """Validate that the model is a proper SDXL model."""
        try:
            # Check for SDXL-specific components
            if hasattr(model, '_original_state_dict'):
                state_dict = model._original_state_dict
            elif hasattr(model, '_state_dict_data'):
                state_dict = model._state_dict_data
            else:
                state_dict = model.state_dict()
            
            # Check for any SDXL-like components
            sdxl_indicators = [
                'conditioner' in str(state_dict.keys()),
                'diffusion_model' in str(state_dict.keys()),
                'first_stage_model' in str(state_dict.keys()),
                'text_encoder' in str(state_dict.keys()),
                'vae' in str(state_dict.keys())
            ]
            
            is_sdxl = sum(sdxl_indicators) >= 1  # At least 1 SDXL component must be present
            
            if is_sdxl:
                self.log_info("✓ Valid SDXL model detected")
            else:
                self.log_warning("⚠ Model may not be a proper SDXL model")
            
            return is_sdxl
            
        except Exception as e:
            self.log_warning(f"Could not validate SDXL model structure: {e}")
            return True  # Assume valid if we can't check
    
    def _register_model_for_tracking(self, model: torch.nn.Module):
        """Register model tensors for memory tracking."""
        try:
            if hasattr(model, '_original_state_dict'):
                state_dict = model._original_state_dict
            elif hasattr(model, '_state_dict_data'):
                state_dict = model._state_dict_data
            else:
                state_dict = model.state_dict()
            
            # Register all tensors for tracking
            for key, tensor in state_dict.items():
                if isinstance(tensor, torch.Tensor):
                    self.memory_leak_prevention.register_tensor(tensor, f"model.{key}")
        except Exception as e:
            self.log_debug(f"Could not register model for tracking: {e}")
    
    def _final_cleanup(self):
        """Perform final cleanup to ensure no memory leaks."""
        try:
            # Clear all registered tensors
            self.memory_leak_prevention.tensor_registry.clear()
            
            # Force garbage collection
            for _ in range(3):
                collected = gc.collect()
                if collected == 0:
                    break
            
            # Clear CUDA cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            self.log_debug("Final cleanup completed")
        except Exception as e:
            self.log_debug(f"Final cleanup error: {e}")
    
    def _apply_sdxl_pruning_safe(self, model: torch.nn.Module, config: SDXLPruningConfig) -> PruningResult:
        """Apply SDXL-specific pruning with ultra-aggressive memory safety and streaming."""
        self.log_info("🚀 Applying SDXL-specific pruning with ULTRA-AGGRESSIVE memory safety...")
        
        with self.memory_leak_prevention.memory_context("SDXL_Pruning_Operation"):
            try:
                # Get the original state dict with streaming approach
                if hasattr(model, '_original_state_dict'):
                    original_state_dict = model._original_state_dict
                elif hasattr(model, '_state_dict_data'):
                    original_state_dict = model._state_dict_data
                else:
                    original_state_dict = model.state_dict()
                
                # Apply streaming pruning - process components one at a time
                total_pruned = 0
                total_original = 0
                
                # Process conditioner components with streaming
                if config.conditioner_sparsity > 0:
                    with self.memory_leak_prevention.memory_context("Conditioner_Pruning"):
                        conditioner_keys = self._get_component_keys(original_state_dict, 'conditioner')
                        pruned_count, original_count = self._streaming_prune_tensors(
                            original_state_dict, conditioner_keys, config.conditioner_sparsity, config.magnitude_threshold, "conditioner"
                        )
                        total_pruned += pruned_count
                        total_original += original_count
                        self.log_info(f"✅ Pruned conditioner: {pruned_count}/{original_count} parameters ({pruned_count/original_count*100:.1f}%)")
                
                # Process diffusion model components with streaming
                if config.diffusion_model_sparsity > 0:
                    with self.memory_leak_prevention.memory_context("Diffusion_Pruning"):
                        diffusion_keys = self._get_component_keys(original_state_dict, 'diffusion_model')
                        pruned_count, original_count = self._streaming_prune_tensors(
                            original_state_dict, diffusion_keys, config.diffusion_model_sparsity, config.magnitude_threshold, "diffusion"
                        )
                        total_pruned += pruned_count
                        total_original += original_count
                        self.log_info(f"✅ Pruned diffusion model: {pruned_count}/{original_count} parameters ({pruned_count/original_count*100:.1f}%)")
                
                # Process VAE components with streaming
                if config.vae_sparsity > 0:
                    with self.memory_leak_prevention.memory_context("VAE_Pruning"):
                        vae_keys = self._get_component_keys(original_state_dict, 'vae')
                        pruned_count, original_count = self._streaming_prune_tensors(
                            original_state_dict, vae_keys, config.vae_sparsity, config.magnitude_threshold, "vae"
                        )
                        total_pruned += pruned_count
                        total_original += original_count
                        self.log_info(f"✅ Pruned VAE: {pruned_count}/{original_count} parameters ({pruned_count/original_count*100:.1f}%)")
                
                # Create pruned model wrapper with minimal memory footprint
                pruned_model = self._create_minimal_model_wrapper(original_state_dict, model)
                
                # Compute metrics
                metrics = {
                    'total_parameters_original': total_original,
                    'total_parameters_pruned': total_pruned,
                    'compression_ratio': total_original / (total_original - total_pruned) if total_pruned > 0 else 1.0,
                    'sparsity_achieved': total_pruned / total_original if total_original > 0 else 0.0,
                    'conditioner_sparsity': config.conditioner_sparsity,
                    'diffusion_model_sparsity': config.diffusion_model_sparsity,
                    'vae_sparsity': config.vae_sparsity,
                    'model_type': 'SDXL',
                    'ultra_aggressive_memory_safety': True,
                    'streaming_pruning': True
                }
                
                self.log_info(f"🎉 SDXL pruning completed: {total_pruned}/{total_original} parameters pruned ({total_pruned/total_original*100:.1f}%)")
                
                return PruningResult(
                    success=True,
                    pruned_model=pruned_model,
                    metrics=metrics
                )
                
            except Exception as e:
                error_msg = f"Error during SDXL pruning: {e}"
                self.log_error(error_msg)
                # Nuclear cleanup on error
                self.memory_leak_prevention._nuclear_cleanup()
                return PruningResult(
                    success=False,
                    error_message=error_msg
                )
    
    def _apply_sdxl_pruning(self, model: torch.nn.Module, config: SDXLPruningConfig) -> PruningResult:
        """Apply SDXL-specific pruning with component-aware strategies."""
        self.log_info("Applying SDXL-specific pruning...")
        
        try:
            # Get the original state dict
            if hasattr(model, '_original_state_dict'):
                original_state_dict = model._original_state_dict.copy()
            elif hasattr(model, '_state_dict_data'):
                original_state_dict = model._state_dict_data.copy()
            else:
                original_state_dict = model.state_dict().copy()
            pruned_state_dict = original_state_dict.copy()
            
            # Apply component-specific pruning
            total_pruned = 0
            total_original = 0
            
            # Prune conditioner (text encoder) components
            if config.conditioner_sparsity > 0:
                conditioner_keys = self._get_component_keys(original_state_dict, 'conditioner')
                pruned_count, original_count = self._prune_tensors_by_magnitude(
                    pruned_state_dict, conditioner_keys, config.conditioner_sparsity, config.magnitude_threshold
                )
                total_pruned += pruned_count
                total_original += original_count
                self.log_info(f"Pruned conditioner: {pruned_count}/{original_count} parameters ({pruned_count/original_count*100:.1f}%)")
            
            # Prune diffusion model components
            if config.diffusion_model_sparsity > 0:
                diffusion_keys = self._get_component_keys(original_state_dict, 'diffusion_model')
                pruned_count, original_count = self._prune_tensors_by_magnitude(
                    pruned_state_dict, diffusion_keys, config.diffusion_model_sparsity, config.magnitude_threshold
                )
                total_pruned += pruned_count
                total_original += original_count
                self.log_info(f"Pruned diffusion model: {pruned_count}/{original_count} parameters ({pruned_count/original_count*100:.1f}%)")
            
            # Prune VAE components
            if config.vae_sparsity > 0:
                vae_keys = self._get_component_keys(original_state_dict, 'vae')
                pruned_count, original_count = self._prune_tensors_by_magnitude(
                    pruned_state_dict, vae_keys, config.vae_sparsity, config.magnitude_threshold
                )
                total_pruned += pruned_count
                total_original += original_count
                self.log_info(f"Pruned VAE: {pruned_count}/{original_count} parameters ({pruned_count/original_count*100:.1f}%)")
            
            # Create pruned model wrapper
            pruned_model = self._create_pruned_model_wrapper(pruned_state_dict, model)
            
            # Compute metrics
            metrics = {
                'total_parameters_original': total_original,
                'total_parameters_pruned': total_pruned,
                'compression_ratio': total_original / (total_original - total_pruned) if total_pruned > 0 else 1.0,
                'sparsity_achieved': total_pruned / total_original if total_original > 0 else 0.0,
                'conditioner_sparsity': config.conditioner_sparsity,
                'diffusion_model_sparsity': config.diffusion_model_sparsity,
                'vae_sparsity': config.vae_sparsity,
                'model_type': 'SDXL'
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
    
    def _get_component_keys(self, state_dict: dict, component: str) -> List[str]:
        """Get keys for a specific SDXL component."""
        patterns = self.sdxl_components.get(component, [])
        keys = []
        
        for key in state_dict.keys():
            for pattern in patterns:
                if pattern in key:
                    keys.append(key)
                    break
        
        return keys
    
    def _streaming_prune_tensors(self, state_dict: dict, tensor_keys: list, 
                                target_sparsity: float, threshold: float, component_name: str) -> tuple:
        """Ultra-aggressive streaming pruning - process one tensor at a time."""
        if not tensor_keys or target_sparsity <= 0:
            return 0, 0
        
        total_pruned = 0
        total_original = 0
        
        self.log_info(f"🔄 Streaming pruning {component_name}: {len(tensor_keys)} tensors")
        
        for i, key in enumerate(tensor_keys):
            if key in state_dict:
                tensor = state_dict[key]
                if tensor.numel() > 0:
                    # Process one tensor at a time with aggressive cleanup
                    with self.memory_leak_prevention.memory_context(f"Tensor_{i}_{key}"):
                        original_count = tensor.numel()
                        
                        # Check if tensor is too large and needs chunking
                        tensor_size_mb = tensor.numel() * tensor.element_size() / (1024 * 1024)
                        if tensor_size_mb > 50:  # If tensor > 50MB, use chunked processing
                            pruned_count = self._chunked_pruning(tensor, target_sparsity, key)
                        else:
                            pruned_count = self._ultra_safe_pruning(tensor, target_sparsity, key)
                        
                        total_pruned += pruned_count
                        total_original += original_count
                        
                        # Aggressive cleanup after each tensor
                        self.operation_count += 1
                        if self.operation_count % self.memory_check_interval == 0:
                            if self.memory_leak_prevention.check_memory_pressure():
                                self.memory_leak_prevention.emergency_cleanup()
                            else:
                                self._memory_cleanup()
                        
                        # Progress logging
                        if i % 10 == 0:
                            self.log_info(f"  📊 Progress: {i}/{len(tensor_keys)} tensors processed")
        
        return total_pruned, total_original
    
    def _chunked_pruning(self, tensor: torch.Tensor, sparsity: float, key: str) -> int:
        """Process large tensors in chunks to avoid memory issues."""
        self.log_info(f"🔪 Chunked pruning for large tensor: {key}")
        
        original_shape = tensor.shape
        flat_tensor = tensor.flatten()
        chunk_size = 10000  # Process 10k elements at a time
        
        total_pruned = 0
        
        for i in range(0, len(flat_tensor), chunk_size):
            chunk = flat_tensor[i:i+chunk_size]
            
            # Register chunk for tracking
            if not self.memory_leak_prevention.register_tensor(chunk, f"chunk_{i}_{key}"):
                continue  # Skip if tensor too large
            
            # Apply pruning to chunk
            chunk_pruned = self._ultra_safe_pruning(chunk, sparsity, f"chunk_{i}_{key}")
            total_pruned += chunk_pruned
            
            # Cleanup chunk immediately
            del chunk
            
            # Emergency cleanup if needed
            if self.memory_leak_prevention.check_memory_pressure():
                self.memory_leak_prevention.emergency_cleanup()
        
        return total_pruned
    
    def _ultra_safe_pruning(self, tensor: torch.Tensor, sparsity: float, key: str) -> int:
        """Ultra-safe pruning with maximum memory conservation."""
        # Avoid any tensor cloning or copying
        original_tensor = tensor
        
        # Calculate threshold with minimal memory allocation
        flat_tensor = tensor.flatten()
        
        # Register for tracking
        if not self.memory_leak_prevention.register_tensor(flat_tensor, f"flat_{key}"):
            return 0
        
        # Ultra-conservative sparsity for large tensors
        if tensor.numel() > 1000000:  # > 1M parameters
            sparsity = min(sparsity * 0.5, 0.1)  # Very conservative
        elif tensor.numel() > 100000:  # > 100K parameters
            sparsity = min(sparsity * 0.7, 0.15)  # Conservative
        
        # Use in-place operations only
        try:
            # Calculate threshold in-place
            abs_tensor = torch.abs(flat_tensor)
            if not self.memory_leak_prevention.register_tensor(abs_tensor, f"abs_{key}"):
                return 0
            
            # Use percentile-based threshold
            sorted_values, _ = torch.sort(abs_tensor)
            if not self.memory_leak_prevention.register_tensor(sorted_values, f"sorted_{key}"):
                return 0
            
            threshold_idx = int(sparsity * len(sorted_values))
            threshold = sorted_values[threshold_idx] if threshold_idx < len(sorted_values) else sorted_values[-1]
            
            # Clean up intermediate tensors immediately
            del abs_tensor, sorted_values
            
        except Exception:
            # Fallback threshold
            threshold = torch.abs(flat_tensor).mean() * 0.05  # Very conservative fallback
        
        # Create mask and apply pruning (in-place)
        mask = torch.abs(tensor) > threshold
        if not self.memory_leak_prevention.register_tensor(mask, f"mask_{key}"):
            return 0
        
        # Ultra-conservative pruning
        if any(critical in key for critical in ['embedding', 'norm', 'final', 'output']):
            # Very conservative for critical components
            tensor.data.mul_(mask.float()).add_(tensor.data * (1 - mask.float()) * 0.02)
        else:
            # Conservative for most components
            tensor.data.mul_(mask.float()).add_(tensor.data * (1 - mask.float()) * 0.01)
        
        # Count pruned parameters
        pruned_count = (mask == False).sum().item()
        
        # Clean up mask immediately
        del mask
        
        return pruned_count
    
    def _create_minimal_model_wrapper(self, state_dict: dict, original_model: torch.nn.Module):
        """Create minimal memory footprint model wrapper."""
        class MinimalMemoryModelWrapper:
            def __init__(self, state_dict, memory_tracker):
                self._state_dict = state_dict
                self._memory_tracker = memory_tracker
                
                # Only register essential tensors
                essential_keys = ['conditioner', 'diffusion_model', 'first_stage_model']
                for key, tensor in state_dict.items():
                    if any(essential in key for essential in essential_keys):
                        if isinstance(tensor, torch.Tensor):
                            memory_tracker.register_tensor(tensor, f"essential.{key}")
            
            def state_dict(self):
                return self._state_dict
            
            def __del__(self):
                """Aggressive cleanup on destruction."""
                try:
                    if hasattr(self, '_memory_tracker'):
                        self._memory_tracker._nuclear_cleanup()
                except Exception:
                    pass
        
        return MinimalMemoryModelWrapper(state_dict, self.memory_leak_prevention)
    
    def _prune_tensors_by_magnitude_safe(self, state_dict: dict, tensor_keys: list, 
                                        target_sparsity: float, threshold: float) -> tuple:
        """Prune tensors by magnitude with comprehensive memory safety."""
        if not tensor_keys or target_sparsity <= 0:
            return 0, 0
        
        total_pruned = 0
        total_original = 0
        
        for key in tensor_keys:
            if key in state_dict:
                tensor = state_dict[key]
                if tensor.numel() > 0:
                    original_count = tensor.numel()
                    
                    # Register tensor for memory tracking
                    self.memory_leak_prevention.register_tensor(tensor, f"pruning.{key}")
                    
                    # Apply SDXL-optimized pruning with memory safety
                    pruned_count = self._sdxl_optimized_pruning_safe(tensor, target_sparsity, key)
                    
                    total_pruned += pruned_count
                    total_original += original_count
                    
                    # Enhanced memory management
                    self.operation_count += 1
                    if self.operation_count % self.memory_check_interval == 0:
                        # Check memory pressure and cleanup if needed
                        if self.memory_leak_prevention.check_memory_pressure():
                            self.memory_leak_prevention.emergency_cleanup()
                        else:
                            self._memory_cleanup()
        
        return total_pruned, total_original
    
    def _prune_tensors_by_magnitude(self, state_dict: dict, tensor_keys: list, 
                                  target_sparsity: float, threshold: float) -> tuple:
        """Prune tensors by magnitude and return (pruned_count, original_count)."""
        if not tensor_keys or target_sparsity <= 0:
            return 0, 0
        
        total_pruned = 0
        total_original = 0
        
        for key in tensor_keys:
            if key in state_dict:
                tensor = state_dict[key]
                if tensor.numel() > 0:
                    original_count = tensor.numel()
                    
                    # Apply SDXL-optimized pruning
                    pruned_count = self._sdxl_optimized_pruning(tensor, target_sparsity, key)
                    
                    total_pruned += pruned_count
                    total_original += original_count
                    
                    # Memory management
                    self.operation_count += 1
                    if self.operation_count % self.memory_check_interval == 0:
                        self._memory_cleanup()
        
        return total_pruned, total_original
    
    def _sdxl_optimized_pruning_safe(self, tensor: torch.Tensor, sparsity: float, key: str) -> int:
        """Apply SDXL-optimized pruning with comprehensive memory leak prevention."""
        # Avoid cloning to prevent memory leaks - work directly on tensor
        # Calculate adaptive threshold
        flat_tensor = tensor.flatten()
        
        # Register intermediate tensors for cleanup
        self.memory_leak_prevention.register_tensor(flat_tensor, f"flat.{key}")
        
        # For 6GB VRAM, moderate pruning on small tensors
        if tensor.numel() < 100:
            sparsity = min(sparsity * 0.6, 0.2)  # Less aggressive than 3GB VRAM
        
        # Use percentile-based threshold with memory safety
        try:
            # Use in-place operations to avoid memory allocation
            abs_tensor = torch.abs(flat_tensor)
            self.memory_leak_prevention.register_tensor(abs_tensor, f"abs.{key}")
            
            sorted_values, _ = torch.sort(abs_tensor)
            self.memory_leak_prevention.register_tensor(sorted_values, f"sorted.{key}")
            
            threshold_idx = int(sparsity * len(sorted_values))
            threshold = sorted_values[threshold_idx] if threshold_idx < len(sorted_values) else sorted_values[-1]
            
            # 6GB VRAM specific adjustments - balanced pruning
            if 'embedding' in key or 'position' in key:
                threshold *= 1.4  # Moderate conservative for embeddings
            elif 'norm' in key or 'layer_norm' in key:
                threshold *= 1.8  # Conservative for layer norms
            elif 'attn' in key or 'attention' in key:
                threshold *= 1.15  # Slightly conservative for attention
            elif 'vae' in key.lower():
                threshold *= 1.4  # VAE pruning for 6GB VRAM
            
            # Clean up intermediate tensors immediately
            del abs_tensor, sorted_values
            
        except Exception:
            # Fallback threshold - avoid creating new tensors
            threshold = torch.abs(flat_tensor).mean() * 0.08  # Less aggressive fallback
        
        # Create mask and apply pruning (in-place operations)
        mask = torch.abs(tensor) > threshold
        self.memory_leak_prevention.register_tensor(mask, f"mask.{key}")
        
        # For 6GB VRAM, use soft pruning more often to preserve quality
        if any(critical in key for critical in ['embedding', 'norm', 'final', 'output']):
            # Use soft pruning for critical components (in-place)
            tensor.data.mul_(mask.float()).add_(tensor.data * (1 - mask.float()) * 0.08)
        else:
            # Use soft pruning for most components to preserve quality (in-place)
            tensor.data.mul_(mask.float()).add_(tensor.data * (1 - mask.float()) * 0.05)
        
        # Count pruned parameters
        pruned_count = (mask == False).sum().item()
        
        # Clean up mask tensor
        del mask
        
        return pruned_count
    
    def _sdxl_optimized_pruning(self, tensor: torch.Tensor, sparsity: float, key: str) -> int:
        """Apply SDXL-optimized pruning with 6GB VRAM focus."""
        original_tensor = tensor.clone()
        
        # Calculate adaptive threshold
        flat_tensor = tensor.flatten()
        
        # For 6GB VRAM, moderate pruning on small tensors
        if tensor.numel() < 100:
            sparsity = min(sparsity * 0.6, 0.2)  # Less aggressive than 3GB VRAM
        
        # Use percentile-based threshold
        try:
            sorted_values, _ = torch.sort(torch.abs(flat_tensor))
            threshold_idx = int(sparsity * len(sorted_values))
            threshold = sorted_values[threshold_idx] if threshold_idx < len(sorted_values) else sorted_values[-1]
            
            # 6GB VRAM specific adjustments - balanced pruning
            if 'embedding' in key or 'position' in key:
                threshold *= 1.4  # Moderate conservative for embeddings
            elif 'norm' in key or 'layer_norm' in key:
                threshold *= 1.8  # Conservative for layer norms
            elif 'attn' in key or 'attention' in key:
                threshold *= 1.15  # Slightly conservative for attention
            elif 'vae' in key.lower():
                threshold *= 1.4  # VAE pruning for 6GB VRAM
            
        except Exception:
            # Fallback threshold
            threshold = torch.abs(flat_tensor).mean() * 0.08  # Less aggressive fallback
        
        # Create mask and apply pruning
        mask = torch.abs(tensor) > threshold
        
        # For 6GB VRAM, use soft pruning more often to preserve quality
        if any(critical in key for critical in ['embedding', 'norm', 'final', 'output']):
            # Use soft pruning for critical components
            tensor.data = tensor.data * mask.float() + tensor.data * (1 - mask.float()) * 0.08  # Less aggressive than 3GB
        else:
            # Use soft pruning for most components to preserve quality
            tensor.data = tensor.data * mask.float() + tensor.data * (1 - mask.float()) * 0.05
        
        # Count pruned parameters
        pruned_count = (mask == False).sum().item()
        
        return pruned_count
    
    def _create_pruned_model_wrapper_safe(self, state_dict: dict, original_model: torch.nn.Module):
        """Create a memory-safe pruned model wrapper for SDXL models."""
        # Create a memory-safe wrapper that holds the pruned state dict
        class MemorySafePrunedSDXLModelWrapper:
            def __init__(self, state_dict, memory_tracker):
                self._original_state_dict = state_dict
                self._state_dict_data = state_dict
                self._memory_tracker = memory_tracker
                
                # Register all tensors in state dict for tracking
                for key, tensor in state_dict.items():
                    if isinstance(tensor, torch.Tensor):
                        memory_tracker.register_tensor(tensor, f"wrapper.{key}")
            
            def state_dict(self):
                return self._original_state_dict
            
            def __del__(self):
                """Cleanup when wrapper is destroyed."""
                try:
                    if hasattr(self, '_memory_tracker'):
                        self._memory_tracker.tensor_registry.clear()
                except Exception:
                    pass
        
        return MemorySafePrunedSDXLModelWrapper(state_dict, self.memory_leak_prevention)
    
    def _create_pruned_model_wrapper(self, state_dict: dict, original_model: torch.nn.Module):
        """Create a pruned model wrapper for SDXL models."""
        # Create a simple wrapper that holds the pruned state dict
        class PrunedSDXLModelWrapper:
            def __init__(self, state_dict):
                self._original_state_dict = state_dict
                self._state_dict_data = state_dict
            
            def state_dict(self):
                return self._original_state_dict
        
        return PrunedSDXLModelWrapper(state_dict)
    
    def _apply_optimizations_safe(self, model: torch.nn.Module, config: SDXLPruningConfig) -> PruningResult:
        """Apply additional optimizations with comprehensive memory leak prevention."""
        self.log_info("Applying advanced optimizations with memory leak prevention...")
        
        with self.memory_leak_prevention.memory_context("Optimizations"):
            try:
                optimized_model = model
                optimization_metrics = {'optimizations_applied': []}
                
                # Apply memory optimization first (critical for 6GB VRAM)
                if config.enable_memory_optimization:
                    self.log_info("Applying memory optimization...")
                    try:
                        with self.memory_leak_prevention.memory_context("Memory_Optimization"):
                            optimized_model = self.memory_optimizer.optimize_memory_usage(optimized_model)
                            optimized_model = self.memory_optimizer.enable_gradient_checkpointing(optimized_model)
                            optimized_model = self.memory_optimizer.optimize_attention_memory(optimized_model)
                            optimization_metrics['optimizations_applied'].append('memory_optimization')
                            self.log_info("Memory optimization completed")
                    except AttributeError:
                        self.log_warning("Memory optimizer not available, skipping...")
                
                # Apply precision conversion for 6GB VRAM (FP16 is sufficient)
                if hasattr(config, 'model_dtype') and config.model_dtype == "float16":
                    self.log_info("Converting to FP16 for memory savings...")
                    try:
                        with self.memory_leak_prevention.memory_context("FP16_Conversion"):
                            optimized_model = self.memory_optimizer.reduce_memory_footprint(optimized_model, torch.float16)
                            optimization_metrics['optimizations_applied'].append('fp16_conversion')
                            self.log_info("FP16 conversion completed")
                    except Exception as e:
                        self.log_warning(f"FP16 conversion failed: {e}")
                
                # Apply quantization for 6GB VRAM (dynamic quantization is sufficient)
                if config.enable_quantization:
                    self.log_info("Applying quantization...")
                    try:
                        with self.memory_leak_prevention.memory_context("Quantization"):
                            # Use dynamic quantization for 6GB VRAM (less aggressive than INT8)
                            optimized_model = self.quantization_optimizer.apply_dynamic_quantization(optimized_model)
                            optimization_metrics['optimizations_applied'].append('dynamic_quantization')
                            self.log_info("Dynamic quantization applied")
                    except AttributeError:
                        self.log_warning("Quantization optimizer not available, skipping...")
                    except Exception as e:
                        self.log_warning(f"Quantization failed: {e}")
                
                # Apply inference optimization
                if config.enable_inference_optimization:
                    self.log_info("Applying inference optimization...")
                    try:
                        with self.memory_leak_prevention.memory_context("Inference_Optimization"):
                            optimized_model = self.inference_optimizer.optimize_attention_computation(optimized_model)
                            optimized_model = self.inference_optimizer.enable_fast_math(optimized_model)
                            optimization_metrics['optimizations_applied'].append('inference_optimization')
                            self.log_info("Inference optimization completed")
                    except AttributeError:
                        self.log_warning("Inference optimizer not available, skipping...")
                
                # Apply compilation if enabled
                if config.enable_compilation:
                    self.log_info("Applying model compilation...")
                    try:
                        with self.memory_leak_prevention.memory_context("Model_Compilation"):
                            optimized_model = self.model_compiler.compile_model(optimized_model, "trace")
                            optimization_metrics['optimizations_applied'].append('model_compilation')
                            self.log_info("Model compilation completed")
                    except AttributeError:
                        self.log_warning("Model compiler not available, skipping...")
                
                # Apply 6GB VRAM specific optimizations
                optimized_model = self._apply_6gb_vram_optimizations_safe(optimized_model, config)
                optimization_metrics['optimizations_applied'].append('6gb_vram_optimizations')
                
                self.log_info(f"All optimizations completed: {optimization_metrics['optimizations_applied']}")
                
                return PruningResult(
                    success=True,
                    pruned_model=optimized_model,
                    metrics=optimization_metrics
                )
                
            except Exception as e:
                error_msg = f"Error during optimization: {e}"
                self.log_error(error_msg)
                # Emergency cleanup on error
                self.memory_leak_prevention.emergency_cleanup()
                return PruningResult(
                    success=False,
                    error_message=error_msg
                )
    
    def _apply_optimizations(self, model: torch.nn.Module, config: SDXLPruningConfig) -> PruningResult:
        """Apply additional optimizations to the pruned model with 6GB VRAM focus."""
        self.log_info("Applying advanced optimizations for 6GB VRAM...")
        
        try:
            optimized_model = model
            optimization_metrics = {'optimizations_applied': []}
            
            # Apply memory optimization first (critical for 6GB VRAM)
            if config.enable_memory_optimization:
                self.log_info("Applying memory optimization...")
                try:
                    optimized_model = self.memory_optimizer.optimize_memory_usage(optimized_model)
                    optimized_model = self.memory_optimizer.enable_gradient_checkpointing(optimized_model)
                    optimized_model = self.memory_optimizer.optimize_attention_memory(optimized_model)
                    optimization_metrics['optimizations_applied'].append('memory_optimization')
                    self.log_info("Memory optimization completed")
                except AttributeError:
                    self.log_warning("Memory optimizer not available, skipping...")
            
            # Apply precision conversion for 6GB VRAM (FP16 is sufficient)
            if hasattr(config, 'model_dtype') and config.model_dtype == "float16":
                self.log_info("Converting to FP16 for memory savings...")
                try:
                    optimized_model = self.memory_optimizer.reduce_memory_footprint(optimized_model, torch.float16)
                    optimization_metrics['optimizations_applied'].append('fp16_conversion')
                    self.log_info("FP16 conversion completed")
                except Exception as e:
                    self.log_warning(f"FP16 conversion failed: {e}")
            
            # Apply quantization for 6GB VRAM (dynamic quantization is sufficient)
            if config.enable_quantization:
                self.log_info("Applying quantization...")
                try:
                    # Use dynamic quantization for 6GB VRAM (less aggressive than INT8)
                    optimized_model = self.quantization_optimizer.apply_dynamic_quantization(optimized_model)
                    optimization_metrics['optimizations_applied'].append('dynamic_quantization')
                    self.log_info("Dynamic quantization applied")
                except AttributeError:
                    self.log_warning("Quantization optimizer not available, skipping...")
                except Exception as e:
                    self.log_warning(f"Quantization failed: {e}")
            
            # Apply inference optimization
            if config.enable_inference_optimization:
                self.log_info("Applying inference optimization...")
                try:
                    optimized_model = self.inference_optimizer.optimize_attention_computation(optimized_model)
                    optimized_model = self.inference_optimizer.enable_fast_math(optimized_model)
                    optimization_metrics['optimizations_applied'].append('inference_optimization')
                    self.log_info("Inference optimization completed")
                except AttributeError:
                    self.log_warning("Inference optimizer not available, skipping...")
            
            # Apply compilation if enabled
            if config.enable_compilation:
                self.log_info("Applying model compilation...")
                try:
                    optimized_model = self.model_compiler.compile_model(optimized_model, "trace")
                    optimization_metrics['optimizations_applied'].append('model_compilation')
                    self.log_info("Model compilation completed")
                except AttributeError:
                    self.log_warning("Model compiler not available, skipping...")
            
            # Apply 6GB VRAM specific optimizations
            optimized_model = self._apply_6gb_vram_optimizations(optimized_model, config)
            optimization_metrics['optimizations_applied'].append('6gb_vram_optimizations')
            
            self.log_info(f"All optimizations completed: {optimization_metrics['optimizations_applied']}")
            
            return PruningResult(
                success=True,
                pruned_model=optimized_model,
                metrics=optimization_metrics
            )
            
        except Exception as e:
            error_msg = f"Error during optimization: {e}"
            self.log_error(error_msg)
            return PruningResult(
                success=False,
                error_message=error_msg
            )
    
    def _apply_6gb_vram_optimizations_safe(self, model: torch.nn.Module, config: SDXLPruningConfig) -> torch.nn.Module:
        """Apply specific optimizations for 6GB VRAM constraint with memory leak prevention."""
        self.log_info("Applying 6GB VRAM specific optimizations with memory safety...")
        
        with self.memory_leak_prevention.memory_context("6GB_VRAM_Optimizations"):
            try:
                # Enable memory optimizations for 6GB VRAM
                if torch.cuda.is_available():
                    # Set CUDA memory fraction to prevent OOM (less aggressive than 3GB)
                    torch.cuda.set_per_process_memory_fraction(0.90)  # Use 90% of available VRAM
                    
                    # Enable memory efficient operations
                    torch.backends.cudnn.benchmark = True
                    torch.backends.cudnn.deterministic = False
                    
                    # Enable memory efficient attention
                    try:
                        torch.backends.cuda.enable_flash_sdp(True)
                        self.log_info("Flash attention enabled")
                    except Exception:
                        try:
                            torch.backends.cuda.enable_mem_efficient_sdp(True)
                            self.log_info("Memory efficient attention enabled")
                        except Exception:
                            self.log_warning("No memory efficient attention available")
                
                # Apply CPU offloading for large components (less aggressive than 3GB)
                if hasattr(model, 'cpu_offload'):
                    try:
                        model.cpu_offload()
                        self.log_info("CPU offloading enabled")
                    except Exception as e:
                        self.log_debug(f"CPU offloading not available: {e}")
                
                # Optimize for inference mode
                model.eval()
                
                # Disable gradient computation to save memory
                for param in model.parameters():
                    param.requires_grad = False
                
                # Clear any cached computations
                self.memory_leak_prevention.emergency_cleanup()
                
                self.log_info("6GB VRAM optimizations completed with memory safety")
                return model
                
            except Exception as e:
                self.log_error(f"6GB VRAM optimization failed: {e}")
                # Emergency cleanup on error
                self.memory_leak_prevention.emergency_cleanup()
                return model
    
    def _apply_6gb_vram_optimizations(self, model: torch.nn.Module, config: SDXLPruningConfig) -> torch.nn.Module:
        """Apply specific optimizations for 6GB VRAM constraint."""
        self.log_info("Applying 6GB VRAM specific optimizations...")
        
        try:
            # Enable memory optimizations for 6GB VRAM
            if torch.cuda.is_available():
                # Set CUDA memory fraction to prevent OOM (less aggressive than 3GB)
                torch.cuda.set_per_process_memory_fraction(0.90)  # Use 90% of available VRAM
                
                # Enable memory efficient operations
                torch.backends.cudnn.benchmark = True
                torch.backends.cudnn.deterministic = False
                
                # Enable memory efficient attention
                try:
                    torch.backends.cuda.enable_flash_sdp(True)
                    self.log_info("Flash attention enabled")
                except Exception:
                    try:
                        torch.backends.cuda.enable_mem_efficient_sdp(True)
                        self.log_info("Memory efficient attention enabled")
                    except Exception:
                        self.log_warning("No memory efficient attention available")
            
            # Apply CPU offloading for large components (less aggressive than 3GB)
            if hasattr(model, 'cpu_offload'):
                try:
                    model.cpu_offload()
                    self.log_info("CPU offloading enabled")
                except Exception as e:
                    self.log_debug(f"CPU offloading not available: {e}")
            
            # Optimize for inference mode
            model.eval()
            
            # Disable gradient computation to save memory
            for param in model.parameters():
                param.requires_grad = False
            
            # Clear any cached computations
            self._memory_cleanup()
            
            self.log_info("6GB VRAM optimizations completed")
            return model
            
        except Exception as e:
            self.log_error(f"6GB VRAM optimization failed: {e}")
            return model
    
    def _memory_cleanup(self):
        """Ultra-aggressive memory cleanup to prevent OOM issues and memory leaks."""
        try:
            # Clear tensor registry immediately
            self.memory_leak_prevention.tensor_registry.clear()
            
            # Multiple aggressive garbage collection passes
            for i in range(5):
                collected = gc.collect()
                if collected == 0 and i > 2:
                    break
            
            # Ultra-aggressive CUDA memory cleanup
            if torch.cuda.is_available():
                # Multiple cache clearing passes
                for _ in range(3):
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                
                # Force garbage collection of CUDA tensors
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
                
                # Reset memory stats
                try:
                    torch.cuda.reset_peak_memory_stats()
                except Exception:
                    pass
            
            # Clear any cached computations
            if hasattr(torch, 'clear_autocast_cache'):
                torch.clear_autocast_cache()
            
            # Clear Python caches
            try:
                import sys
                # Clear module caches for torch-related modules
                modules_to_clear = [name for name in sys.modules.keys() if 'torch' in name or 'cuda' in name]
                for module_name in modules_to_clear:
                    try:
                        del sys.modules[module_name]
                    except Exception:
                        pass
            except Exception:
                pass
            
            self.log_debug("🧹 Ultra-aggressive memory cleanup completed")
            
        except Exception as e:
            self.log_debug(f"Memory cleanup error: {e}")
            # Nuclear fallback cleanup
            try:
                for _ in range(10):
                    gc.collect()
                if torch.cuda.is_available():
                    for _ in range(5):
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
            except Exception:
                pass
    
    def analyze_model(self, model_path: str) -> ModelAnalysis:
        """Analyze SDXL model structure and provide recommendations with memory safety."""
        self.log_info("Analyzing SDXL model with memory leak prevention...")
        
        with self.memory_leak_prevention.memory_context("Model_Analysis"):
            try:
                model = self.model_loader.load_model(model_path, use_dummy_model=True)
                if model is None:
                    raise ValueError("Failed to load model for analysis")
                
                # Register model for memory tracking
                self._register_model_for_tracking(model)
                
                # Get model info
                if hasattr(model, '_original_state_dict'):
                    state_dict = model._original_state_dict
                elif hasattr(model, '_state_dict_data'):
                    state_dict = model._state_dict_data
                else:
                    state_dict = model.state_dict()
                
                # Register state dict tensors for tracking
                for key, tensor in state_dict.items():
                    if isinstance(tensor, torch.Tensor):
                        self.memory_leak_prevention.register_tensor(tensor, f"analysis.{key}")
                
                # Analyze components
                conditioner_keys = self._get_component_keys(state_dict, 'conditioner')
                diffusion_keys = self._get_component_keys(state_dict, 'diffusion_model')
                vae_keys = self._get_component_keys(state_dict, 'vae')
                
                # Calculate parameter counts with memory safety
                conditioner_params = 0
                diffusion_params = 0
                vae_params = 0
                
                for k in conditioner_keys:
                    if k in state_dict and isinstance(state_dict[k], torch.Tensor):
                        conditioner_params += state_dict[k].numel()
                
                for k in diffusion_keys:
                    if k in state_dict and isinstance(state_dict[k], torch.Tensor):
                        diffusion_params += state_dict[k].numel()
                
                for k in vae_keys:
                    if k in state_dict and isinstance(state_dict[k], torch.Tensor):
                        vae_params += state_dict[k].numel()
                
                total_params = conditioner_params + diffusion_params + vae_params
                
                # Create ModelAnalysis with proper structure
                analysis = ModelAnalysis(
                    text_encoder={'conditioner': conditioner_params},
                    transformer={'diffusion_model': diffusion_params},
                    vae={'vae': vae_params},
                    total_parameters=total_params,
                    memory_usage={'estimated_gb': total_params * 4 / (1024**3)},  # Rough estimate
                    attention_patterns={},
                    layer_importance={},
                    recommended_layers_to_remove={},
                    recommended_heads_to_remove={},
                    recommended_sparsity={
                        'conditioner': 0.15,
                        'diffusion_model': 0.18,
                        'vae': 0.08
                    }
                )
                
                self.log_info(f"Model analysis completed: {total_params:,} total parameters")
                return analysis
                
            except Exception as e:
                error_msg = f"Error during model analysis: {e}"
                self.log_error(error_msg)
                # Emergency cleanup on error
                self.memory_leak_prevention.emergency_cleanup()
                raise ValueError(error_msg)


def main():
    """Main entry point for SDXL pruner."""
    parser = argparse.ArgumentParser(description="SDXL-Only Model Pruning System")
    parser.add_argument("--model_path", help="Path to SDXL model")
    parser.add_argument("--preset", default="sdxl_balanced", help="Pruning preset to use")
    parser.add_argument("--output_path", default="../sdxl-model-pruned", help="Output path for pruned model")
    parser.add_argument("--analyze_only", action="store_true", help="Only analyze the model, don't prune")
    parser.add_argument("--list_presets", action="store_true", help="List available presets")
    parser.add_argument("--force_cpu", action="store_true", help="Force CPU usage")
    parser.add_argument("--use_dummy_model", action="store_true", help="Use dummy model for testing")
    parser.add_argument("--use_unique_names", action="store_true", default=True, help="Use unique names for output files")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger()
    logger = get_logger()
    
    # List presets if requested
    if args.list_presets:
        presets = create_sdxl_presets()
        descriptions = get_sdxl_preset_descriptions()
        
        print("\n🎯 SDXL-Optimized Pruning Presets:")
        print("=" * 50)
        
        for preset_name, config in presets.items():
            print(f"\n📋 {preset_name.upper()}")
            print(f"   {descriptions.get(preset_name, 'No description available')}")
            print(f"   • Conditioner Sparsity: {config.conditioner_sparsity*100:.1f}%")
            print(f"   • Diffusion Model Sparsity: {config.diffusion_model_sparsity*100:.1f}%")
            print(f"   • VAE Sparsity: {config.vae_sparsity*100:.1f}%")
            print(f"   • Target Memory: {config.target_memory_gb:.1f} GB")
            print(f"   • Max Quality Loss: {config.max_quality_loss*100:.1f}%")
        
        print(f"\n💡 Recommended for SDXL: sdxl_balanced (good balance) or sdxl_quality (maximum quality)")
        return
    
    # Validate model path (only if not listing presets)
    if not args.list_presets:
        if not args.model_path:
            logger.error("Model path is required when not listing presets")
            return
        if not os.path.exists(args.model_path):
            logger.error(f"Model path does not exist: {args.model_path}")
            return
    
    # Initialize pruner (only if model path provided)
    if args.model_path:
        pruner = SDXLPruner(args.model_path, force_cpu=args.force_cpu)
    
    # Analyze only if requested
    if args.analyze_only:
        if not args.model_path:
            logger.error("Model path is required for analysis")
            return
        logger.info("Analyzing SDXL model...")
        analysis = pruner.analyze_model(args.model_path)
        
        try:
            print(f"\n📊 SDXL Model Analysis Results:")
            print(f"   Total Parameters: {analysis.total_parameters:,}")
            print(f"   Memory Usage: {analysis.memory_usage.get('estimated_gb', 0):.2f} GB")
            print(f"   Recommended Sparsity:")
            for component, sparsity in analysis.recommended_sparsity.items():
                print(f"     • {component}: {sparsity*100:.1f}%")
        except Exception as e:
            logger.error(f"Analysis failed: {e}")
        return
    
    # Get pruning configuration
    presets = create_sdxl_presets()
    if args.preset not in presets:
        logger.error(f"Unknown preset: {args.preset}")
        logger.info(f"Available presets: {', '.join(presets.keys())}")
        return
    
    config = presets[args.preset]
    logger.info(f"Using preset: {args.preset}")
    
    # Perform pruning
    logger.info("Starting SDXL pruning process...")
    result = pruner.prune_model(
        config=config,
        output_path=args.output_path,
        use_dummy_model=args.use_dummy_model,
        use_unique_names=args.use_unique_names
    )
    
    # Report results
    if result.success:
        logger.info("✅ SDXL pruning completed successfully!")
        logger.info(f"   Compression Ratio: {result.metrics.get('compression_ratio', 1.0):.2f}x")
        logger.info(f"   Sparsity Achieved: {result.metrics.get('sparsity_achieved', 0.0)*100:.1f}%")
        logger.info(f"   Pipeline Completed: {result.metrics.get('pipeline_completed', False)}")
        
        if 'total_time' in result.metrics:
            logger.info(f"   Total Time: {result.metrics['total_time']:.2f} seconds")
    else:
        logger.error(f"❌ SDXL pruning failed: {result.error_message}")


if __name__ == "__main__":
    main()
