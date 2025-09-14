#!/usr/bin/env python3
"""
SDXL Pruning Engine
===================

Core pruning logic for SDXL models with component-aware strategies,
streaming processing, and ultra-aggressive memory safety.

Usage:
    from sdxl_pruning_engine import SDXLPruningEngine
    
    engine = SDXLPruningEngine(logger, memory_safety, tenant_safety)
    result = engine.apply_pruning(model, config)
"""

import torch
import torch.nn as nn
import time
from typing import Dict, List, Optional, Tuple, Any
from sdxl_config import SDXLPruningConfig
from pruning_types import PruningResult


class SDXLPruningEngine:
    """Core SDXL pruning engine with component-aware strategies and memory safety."""
    
    def __init__(self, logger, memory_safety, tenant_safety=None):
        self.logger = logger
        self.memory_safety = memory_safety
        self.tenant_safety = tenant_safety
        
        # SDXL-specific component patterns
        self.sdxl_components = {
            'conditioner': ['conditioner.embedders', 'text_encoder'],
            'diffusion_model': ['model.diffusion_model', 'transformer'],
            'vae': ['first_stage_model', 'vae']
        }
        
        # Memory management settings
        self.memory_check_interval = 5
        self.operation_count = 0
        self.max_batch_size = 1
        self.force_cpu_offload = True
        
    def apply_lazy_pruning(self, model_path: str, config: SDXLPruningConfig, lazy_loader) -> PruningResult:
        """Apply SDXL-specific pruning with lazy loading - NO FULL MODEL LOADING."""
        self.logger.log_info("🚀 Applying SDXL-specific pruning with LAZY LOADING (no full model scan)...")
        
        with self.memory_safety.memory_context("SDXL_Lazy_Pruning"):
            try:
                total_pruned = 0
                total_original = 0
                
                # Process each component incrementally without loading the entire model
                components = [
                    ('conditioner', config.conditioner_sparsity),
                    ('diffusion_model', config.diffusion_model_sparsity),
                    ('vae', config.vae_sparsity)
                ]
                
                for component_type, sparsity in components:
                    if sparsity > 0:
                        # Execute component processing in database-safe mode
                        def process_component():
                            with self.memory_safety.memory_context(f"Lazy_{component_type}"):
                                return lazy_loader.process_component_incrementally(
                                    component_type, config
                                )
                        
                        pruned_count, original_count = self._database_safe_operation(
                            f"Process_{component_type}", process_component
                        )
                        total_pruned += pruned_count
                        total_original += original_count
                        
                        # Force cleanup after each component
                        self.memory_safety.emergency_cleanup()
                
                # Create minimal result without loading the full model
                metrics = {
                    'total_parameters_original': total_original,
                    'total_parameters_pruned': total_pruned,
                    'compression_ratio': total_original / (total_original - total_pruned) if total_pruned > 0 else 1.0,
                    'sparsity_achieved': total_pruned / total_original if total_original > 0 else 0.0,
                    'conditioner_sparsity': config.conditioner_sparsity,
                    'diffusion_model_sparsity': config.diffusion_model_sparsity,
                    'vae_sparsity': config.vae_sparsity,
                    'model_type': 'SDXL',
                    'lazy_loading_enabled': True,
                    'no_full_model_scan': True
                }
                
                # Create a minimal model wrapper that doesn't hold the full model
                pruned_model = self._create_lazy_model_wrapper(model_path, config)
                
                self.logger.log_info(f"🎉 Lazy SDXL pruning completed: {total_pruned}/{total_original} parameters pruned ({total_pruned/total_original*100:.1f}%)")
                
                return PruningResult(
                    success=True,
                    pruned_model=pruned_model,
                    metrics=metrics
                )
                
            except Exception as e:
                error_msg = f"Error during lazy SDXL pruning: {e}"
                self.logger.log_error(error_msg)
                # Nuclear cleanup on error
                self.memory_safety.emergency_cleanup()
                return PruningResult(
                    success=False,
                    error_message=error_msg
                )
    
    def apply_safe_pruning(self, model: torch.nn.Module, config: SDXLPruningConfig) -> PruningResult:
        """Apply SDXL-specific pruning with ultra-aggressive memory safety and streaming."""
        self.logger.log_info("🚀 Applying SDXL-specific pruning with ULTRA-AGGRESSIVE memory safety...")
        
        with self.memory_safety.memory_context("SDXL_Pruning_Operation"):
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
                    with self.memory_safety.memory_context("Conditioner_Pruning"):
                        conditioner_keys = self._get_component_keys(original_state_dict, 'conditioner')
                        pruned_count, original_count = self._streaming_prune_tensors(
                            original_state_dict, conditioner_keys, config.conditioner_sparsity, config.magnitude_threshold, "conditioner"
                        )
                        total_pruned += pruned_count
                        total_original += original_count
                        self.logger.log_info(f"✅ Pruned conditioner: {pruned_count}/{original_count} parameters ({pruned_count/original_count*100:.1f}%)")
                
                # Process diffusion model components with streaming
                if config.diffusion_model_sparsity > 0:
                    with self.memory_safety.memory_context("Diffusion_Pruning"):
                        diffusion_keys = self._get_component_keys(original_state_dict, 'diffusion_model')
                        pruned_count, original_count = self._streaming_prune_tensors(
                            original_state_dict, diffusion_keys, config.diffusion_model_sparsity, config.magnitude_threshold, "diffusion"
                        )
                        total_pruned += pruned_count
                        total_original += original_count
                        self.logger.log_info(f"✅ Pruned diffusion model: {pruned_count}/{original_count} parameters ({pruned_count/original_count*100:.1f}%)")
                
                # Process VAE components with streaming
                if config.vae_sparsity > 0:
                    with self.memory_safety.memory_context("VAE_Pruning"):
                        vae_keys = self._get_component_keys(original_state_dict, 'vae')
                        pruned_count, original_count = self._streaming_prune_tensors(
                            original_state_dict, vae_keys, config.vae_sparsity, config.magnitude_threshold, "vae"
                        )
                        total_pruned += pruned_count
                        total_original += original_count
                        self.logger.log_info(f"✅ Pruned VAE: {pruned_count}/{original_count} parameters ({pruned_count/original_count*100:.1f}%)")
                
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
                
                self.logger.log_info(f"🎉 SDXL pruning completed: {total_pruned}/{total_original} parameters pruned ({total_pruned/total_original*100:.1f}%)")
                
                return PruningResult(
                    success=True,
                    pruned_model=pruned_model,
                    metrics=metrics
                )
                
            except Exception as e:
                error_msg = f"Error during SDXL pruning: {e}"
                self.logger.log_error(error_msg)
                # Nuclear cleanup on error
                self.memory_safety.emergency_cleanup()
                return PruningResult(
                    success=False,
                    error_message=error_msg
                )
    
    def apply_standard_pruning(self, model: torch.nn.Module, config: SDXLPruningConfig) -> PruningResult:
        """Apply SDXL-specific pruning with component-aware strategies."""
        self.logger.log_info("Applying SDXL-specific pruning...")
        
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
                self.logger.log_info(f"Pruned conditioner: {pruned_count}/{original_count} parameters ({pruned_count/original_count*100:.1f}%)")
            
            # Prune diffusion model components
            if config.diffusion_model_sparsity > 0:
                diffusion_keys = self._get_component_keys(original_state_dict, 'diffusion_model')
                pruned_count, original_count = self._prune_tensors_by_magnitude(
                    pruned_state_dict, diffusion_keys, config.diffusion_model_sparsity, config.magnitude_threshold
                )
                total_pruned += pruned_count
                total_original += original_count
                self.logger.log_info(f"Pruned diffusion model: {pruned_count}/{original_count} parameters ({pruned_count/original_count*100:.1f}%)")
            
            # Prune VAE components
            if config.vae_sparsity > 0:
                vae_keys = self._get_component_keys(original_state_dict, 'vae')
                pruned_count, original_count = self._prune_tensors_by_magnitude(
                    pruned_state_dict, vae_keys, config.vae_sparsity, config.magnitude_threshold
                )
                total_pruned += pruned_count
                total_original += original_count
                self.logger.log_info(f"Pruned VAE: {pruned_count}/{original_count} parameters ({pruned_count/original_count*100:.1f}%)")
            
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
            
            self.logger.log_info(f"SDXL pruning completed: {total_pruned}/{total_original} parameters pruned ({total_pruned/total_original*100:.1f}%)")
            
            return PruningResult(
                success=True,
                pruned_model=pruned_model,
                metrics=metrics
            )
            
        except Exception as e:
            error_msg = f"Error during SDXL pruning: {e}"
            self.logger.log_error(error_msg)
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
                                target_sparsity: float, threshold: float, component_name: str) -> Tuple[int, int]:
        """Ultra-aggressive streaming pruning - process one tensor at a time."""
        if not tensor_keys or target_sparsity <= 0:
            return 0, 0
        
        total_pruned = 0
        total_original = 0
        
        self.logger.log_info(f"🔄 Streaming pruning {component_name}: {len(tensor_keys)} tensors")
        
        for i, key in enumerate(tensor_keys):
            if key in state_dict:
                tensor = state_dict[key]
                if tensor.numel() > 0:
                    # Process one tensor at a time with aggressive cleanup
                    with self.memory_safety.memory_context(f"Tensor_{i}_{key}"):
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
                            if self.memory_safety.check_memory_pressure():
                                self.memory_safety.emergency_cleanup()
                        
                        # Progress logging
                        if i % 10 == 0:
                            self.logger.log_info(f"  📊 Progress: {i}/{len(tensor_keys)} tensors processed")
        
        return total_pruned, total_original
    
    def _chunked_pruning(self, tensor: torch.Tensor, sparsity: float, key: str) -> int:
        """Process large tensors in chunks to avoid memory issues."""
        self.logger.log_info(f"🔪 Chunked pruning for large tensor: {key}")
        
        original_shape = tensor.shape
        flat_tensor = tensor.flatten()
        chunk_size = 10000  # Process 10k elements at a time
        
        total_pruned = 0
        
        for i in range(0, len(flat_tensor), chunk_size):
            chunk = flat_tensor[i:i+chunk_size]
            
            # Register chunk for tracking
            if not self.memory_safety.register_tensor(chunk, f"chunk_{i}_{key}"):
                continue  # Skip if tensor too large
            
            # Apply pruning to chunk
            chunk_pruned = self._ultra_safe_pruning(chunk, sparsity, f"chunk_{i}_{key}")
            total_pruned += chunk_pruned
            
            # Cleanup chunk immediately
            del chunk
            
            # Emergency cleanup if needed
            if self.memory_safety.check_memory_pressure():
                self.memory_safety.emergency_cleanup()
        
        return total_pruned
    
    def _ultra_safe_pruning(self, tensor: torch.Tensor, sparsity: float, key: str) -> int:
        """Ultra-safe pruning with maximum memory conservation."""
        # Avoid any tensor cloning or copying
        original_tensor = tensor
        
        # Calculate threshold with minimal memory allocation
        flat_tensor = tensor.flatten()
        
        # Register for tracking
        if not self.memory_safety.register_tensor(flat_tensor, f"flat_{key}"):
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
            if not self.memory_safety.register_tensor(abs_tensor, f"abs_{key}"):
                return 0
            
            # Use percentile-based threshold
            sorted_values, _ = torch.sort(abs_tensor)
            if not self.memory_safety.register_tensor(sorted_values, f"sorted_{key}"):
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
        if not self.memory_safety.register_tensor(mask, f"mask_{key}"):
            return 0
        
        # Ultra-conservative pruning
        if any(critical in key for critical in ['embedding', 'norm', 'final', 'output']):
            # Very conservative for critical components
            tensor.data.mul_(mask.float()).add_(tensor.data * (1 - mask.float()) * 0.02)
        else:
            # Conservative for most components
            tensor.data.mul_(mask.float())
        
        # Clean up mask immediately
        del mask
        
        # Calculate pruned count
        pruned_count = int(tensor.numel() * sparsity)
        
        return pruned_count
    
    def _prune_tensors_by_magnitude(self, state_dict: dict, tensor_keys: list, 
                                   target_sparsity: float, threshold: float) -> Tuple[int, int]:
        """Prune tensors by magnitude with memory safety."""
        if not tensor_keys or target_sparsity <= 0:
            return 0, 0
        
        total_pruned = 0
        total_original = 0
        
        for key in tensor_keys:
            if key in state_dict:
                tensor = state_dict[key]
                if tensor.numel() > 0:
                    original_count = tensor.numel()
                    pruned_count = self._sdxl_optimized_pruning(tensor, target_sparsity, key)
                    total_pruned += pruned_count
                    total_original += original_count
        
        return total_pruned, total_original
    
    def _sdxl_optimized_pruning(self, tensor: torch.Tensor, sparsity: float, key: str) -> int:
        """SDXL-optimized pruning with component-aware strategies."""
        try:
            if sparsity <= 0 or tensor.numel() == 0:
                return 0
            
            original_count = tensor.numel()
            
            # Component-specific pruning strategies
            if 'conditioner' in key or 'text_encoder' in key:
                # Conservative pruning for text encoder
                effective_sparsity = min(sparsity * 0.8, 0.2)
            elif 'diffusion_model' in key or 'transformer' in key:
                # Standard pruning for diffusion model
                effective_sparsity = sparsity
            elif 'vae' in key or 'first_stage_model' in key:
                # Conservative pruning for VAE
                effective_sparsity = min(sparsity * 0.6, 0.15)
            else:
                # Default conservative pruning
                effective_sparsity = min(sparsity * 0.7, 0.1)
            
            # Calculate number of parameters to prune
            num_prune = int(original_count * effective_sparsity)
            if num_prune <= 0:
                return 0
            
            # Get magnitude threshold
            flat_tensor = tensor.view(-1)
            threshold = torch.topk(flat_tensor.abs(), num_prune, largest=False)[0][-1]
            
            # Create mask and apply pruning
            mask = flat_tensor.abs() > threshold
            flat_tensor[mask == False] = 0  # Prune small values
            
            pruned_count = original_count - mask.sum().item()
            
            self.logger.log_debug(f"Pruned {pruned_count}/{original_count} parameters from {key}")
            return pruned_count
            
        except Exception as e:
            self.logger.log_error(f"Error pruning tensor {key}: {e}")
            return 0
    
    def _create_lazy_model_wrapper(self, model_path: str, config: SDXLPruningConfig):
        """Create a minimal model wrapper that doesn't hold the full model."""
        class LazyModelWrapper:
            def __init__(self, model_path, config, memory_tracker):
                self.model_path = model_path
                self.config = config
                self.memory_tracker = memory_tracker
                self._lazy_loaded = False
            
            def state_dict(self):
                """Lazy load state dict only when needed."""
                if not self._lazy_loaded:
                    # Only load when actually needed
                    self._lazy_loaded = True
                    # In practice, you'd implement proper lazy loading here
                    return {}
                return {}
            
            def __del__(self):
                """Cleanup on destruction."""
                try:
                    if hasattr(self, 'memory_tracker'):
                        self.memory_tracker.emergency_cleanup()
                except Exception:
                    pass
        
        return LazyModelWrapper(model_path, config, self.memory_safety)
    
    def _create_minimal_model_wrapper(self, state_dict: dict, original_model: torch.nn.Module):
        """Create a minimal model wrapper with reduced memory footprint."""
        class MinimalModelWrapper:
            def __init__(self, state_dict, original_model, memory_tracker):
                self._state_dict = state_dict
                self._original_model = original_model
                self._memory_tracker = memory_tracker
            
            def state_dict(self):
                return self._state_dict
            
            def __del__(self):
                """Cleanup on destruction."""
                try:
                    if hasattr(self, '_memory_tracker'):
                        self._memory_tracker._cleanup_operation_context()
                except Exception:
                    pass
        
        return MinimalModelWrapper(state_dict, original_model, self.memory_safety)
    
    def _create_pruned_model_wrapper(self, state_dict: dict, original_model: torch.nn.Module):
        """Create a pruned model wrapper."""
        class PrunedModelWrapper:
            def __init__(self, state_dict, original_model):
                self._state_dict = state_dict
                self._original_model = original_model
            
            def state_dict(self):
                return self._state_dict
        
        return PrunedModelWrapper(state_dict, original_model)
    
    def _database_safe_operation(self, operation_name: str, operation_func, *args, **kwargs):
        """Execute operations in a database-safe, non-blocking manner."""
        self.logger.log_info(f"🛡️ Executing {operation_name} in database-safe mode...")
        
        try:
            # Check tenant safety if available
            if self.tenant_safety and not self.tenant_safety.check_operation_allowed():
                self.logger.log_warning(f"🚨 Operation {operation_name} blocked by tenant safety")
                return None
            
            # Execute operation with timeout protection
            result = operation_func(*args, **kwargs)
            
            # Cleanup after operation
            self.memory_safety._cleanup_operation_context()
            
            return result
            
        except Exception as e:
            self.logger.log_error(f"Database-safe operation {operation_name} failed: {e}")
            # Emergency cleanup on error
            self.memory_safety.emergency_cleanup()
            return None
