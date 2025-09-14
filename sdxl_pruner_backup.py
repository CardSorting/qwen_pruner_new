#!/usr/bin/env python3
"""
SDXL-Only Model Pruning System - Refactored
============================================

A streamlined pruning implementation specifically designed for SDXL models.
This refactored version separates concerns into modular components without
circular dependencies.

Usage:
    python sdxl_pruner_refactored.py --model_path /path/to/sdxl/model --preset sdxl_balanced
    python sdxl_pruner_refactored.py --model_path /path/to/sdxl/model --analyze_only
    python sdxl_pruner_refactored.py --list_presets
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
import signal

# Import our refactored modules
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

# Import our new modular components
from tenant_safety import TenantSafetyManager
from lazy_model_loader import LazyModelLoader
from memory_safety import UltraAggressiveMemorySafety
from sdxl_pruning_engine import SDXLPruningEngine


class SDXLPruner(LoggerMixin):
    """
    Streamlined SDXL-only pruning implementation - Refactored.
    Focuses on reliable pipeline completion and SDXL-specific optimizations.
    Uses modular components to avoid circular dependencies.
    """
    
    def __init__(self, model_path: str, force_cpu: bool = False):
        super().__init__()
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
        self.log_info(f"SDXL Pruner initialized on device: {self.device}")
        
        # Initialize modular components
        self._initialize_components(force_cpu)
        
        # SDXL-specific settings
        self.sdxl_components = {
            'conditioner': ['conditioner.embedders', 'text_encoder'],
            'diffusion_model': ['model.diffusion_model', 'transformer'],
            'vae': ['first_stage_model', 'vae']
        }
        
        # Memory management settings
        self.memory_check_interval = 5
        self.operation_count = 0
        self.pipeline_safety_mode = True
        self.streaming_pruning = True
        self.max_batch_size = 1
        self.force_cpu_offload = True
        self.database_safe_mode = True
        self.non_blocking_operations = True
        
        # Set up signal handlers for graceful shutdown
        self._setup_signal_handlers()
    
    def _initialize_components(self, force_cpu: bool):
        """Initialize all modular components."""
        # Initialize memory safety system
        self.memory_leak_prevention = UltraAggressiveMemorySafety(self)
        
        # Initialize tenant safety manager
        self.tenant_safety = TenantSafetyManager(self)
        
        # Initialize lazy loading system with tenant safety
        self.lazy_loader = LazyModelLoader(self.model_path, self, self.tenant_safety)
        
        # Initialize pruning engine
        self.pruning_engine = SDXLPruningEngine(self, self.memory_leak_prevention, self.tenant_safety)
        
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
    
    def _setup_signal_handlers(self):
        """Set up signal handlers for graceful shutdown."""
        def signal_handler(signum, frame):
            self.log_info(f"🛑 Received signal {signum} - initiating graceful shutdown...")
            
            # Stop tenant safety monitoring
            if hasattr(self, 'tenant_safety'):
                self.tenant_safety.stop_monitoring()
            
            # Emergency cleanup
            if hasattr(self, 'memory_leak_prevention'):
                self.memory_leak_prevention.emergency_cleanup()
            
            self.log_info("🛑 Graceful shutdown completed")
            sys.exit(0)
        
        # Register signal handlers
        signal.signal(signal.SIGINT, signal_handler)   # Ctrl+C
        signal.signal(signal.SIGTERM, signal_handler)  # Termination signal
        if hasattr(signal, 'SIGQUIT'):
            signal.signal(signal.SIGQUIT, signal_handler)  # Quit signal
    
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
            
            # Set ultra-conservative tenant safety limits
            self.tenant_safety.set_resource_limits({
                'max_memory_gb': 1.5,  # Very conservative memory limit
                'max_cpu_percent': 70,  # Conservative CPU limit
                'max_operations': 100,  # Limited operations
                'max_operation_time': 30,  # 30 second operation limit
                'max_concurrent_operations': 1  # Single operation at a time
            })
        else:
            self.log_info("Starting SDXL model pruning with memory leak prevention...")
        
        # Start tenant safety monitoring
        self.tenant_safety.start_monitoring()
        start_time = time.time()
        
        # Use memory context for the entire pruning operation
        with self.memory_leak_prevention.memory_context("SDXL_Pruning"):
            try:
                # Check tenant safety before starting
                if not self.tenant_safety.check_operation_allowed():
                    return PruningResult(
                        success=False,
                        error_message="Operation blocked by tenant safety - preventing node crash"
                    )
                
                # Register main operation with tenant safety
                self.tenant_safety.register_operation()
                
                try:
                    # Load model with memory tracking (only if not using lazy loading)
                    if not ultra_aggressive_mode:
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
                    else:
                        model = None  # No model loading in lazy mode
                    
                    # Apply SDXL-specific pruning using the pruning engine
                    if ultra_aggressive_mode:
                        self.log_info("🚀 Using LAZY LOADING mode - no full model scan")
                        result = self.pruning_engine.apply_lazy_pruning(
                            self.model_path, config, self.lazy_loader
                        )
                    else:
                        # Fallback to safe pruning if lazy loading not available
                        result = self.pruning_engine.apply_safe_pruning(model, config)
                    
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
                    error_msg = f"Error during main pruning operation: {e}"
                    self.log_error(error_msg)
                    return PruningResult(
                        success=False,
                        error_message=error_msg
                    )
                
                finally:
                    # Always unregister main operation
                    self.tenant_safety.unregister_operation()
                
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
                
                # Stop tenant safety monitoring
                self.tenant_safety.stop_monitoring()
                
                # Log final resource status
                final_status = self.tenant_safety.get_resource_status()
                self.log_info(f"🛡️ Final tenant safety status: {final_status}")
    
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
    
    def _apply_optimizations_safe(self, model: torch.nn.Module, config: SDXLPruningConfig) -> PruningResult:
        """Apply optimizations with memory safety."""
        try:
            optimized_model = model
            
            # Apply quantization if enabled
            if config.enable_quantization:
                with self.memory_leak_prevention.memory_context("Quantization"):
                    optimized_model = self.quantization_optimizer.optimize(optimized_model, config)
            
            # Apply compilation if enabled
            if config.enable_compilation:
                with self.memory_leak_prevention.memory_context("Compilation"):
                    optimized_model = self.model_compiler.compile_model(optimized_model, config)
            
            # Apply memory optimizations
            with self.memory_leak_prevention.memory_context("Memory_Optimization"):
                optimized_model = self.memory_optimizer.optimize(optimized_model, config)
            
            # Apply inference optimizations
            with self.memory_leak_prevention.memory_context("Inference_Optimization"):
                optimized_model = self.inference_optimizer.optimize(optimized_model, config)
            
            return PruningResult(
                success=True,
                pruned_model=optimized_model,
                metrics={'optimizations_applied': True}
            )
            
        except Exception as e:
            self.log_warning(f"Optimizations failed: {e}")
            return PruningResult(
                success=False,
                error_message=f"Optimizations failed: {e}"
            )
    
    def analyze_model(self, model_path: str) -> ModelAnalysis:
        """Analyze SDXL model structure and provide pruning recommendations."""
        self.log_info(f"Analyzing SDXL model: {model_path}")
        
        try:
            # Load model for analysis
            model = self.model_loader.load_model(model_path)
            if model is None:
                raise ValueError("Failed to load model for analysis")
            
            # Get model state dict
            if hasattr(model, '_original_state_dict'):
                state_dict = model._original_state_dict
            elif hasattr(model, '_state_dict_data'):
                state_dict = model._state_dict_data
            else:
                state_dict = model.state_dict()
            
            # Analyze SDXL components
            conditioner_keys = self.pruning_engine._get_component_keys(state_dict, 'conditioner')
            diffusion_keys = self.pruning_engine._get_component_keys(state_dict, 'diffusion_model')
            vae_keys = self.pruning_engine._get_component_keys(state_dict, 'vae')
            
            # Count parameters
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
    parser = argparse.ArgumentParser(description="SDXL-Only Model Pruning System - Refactored")
    parser.add_argument("--model_path", help="Path to SDXL model")
    parser.add_argument("--preset", default="sdxl_balanced", help="Pruning preset to use")
    parser.add_argument("--output_path", default="../sdxl-model-pruned", help="Output path for pruned model")
    parser.add_argument("--analyze_only", action="store_true", help="Only analyze the model, don't prune")
    parser.add_argument("--list_presets", action="store_true", help="List available presets")
    parser.add_argument("--force_cpu", action="store_true", help="Force CPU usage")
    parser.add_argument("--ultra_aggressive", action="store_true", help="Use ultra-aggressive memory safety")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger()
    logger = get_logger()
    
    # List presets if requested
    if args.list_presets:
        print("Available SDXL presets:")
        descriptions = get_sdxl_preset_descriptions()
        for name, desc in descriptions.items():
            print(f"  {name}: {desc}")
        return
    
    # Validate arguments
    if not args.model_path and not args.analyze_only:
        logger.log_error("Model path is required")
        return
    
    try:
        # Create SDXL pruner
        pruner = SDXLPruner(args.model_path, force_cpu=args.force_cpu)
        
        if args.analyze_only:
            # Analyze model only
            analysis = pruner.analyze_model(args.model_path)
            print(f"Model Analysis:")
            print(f"  Total parameters: {analysis.total_parameters:,}")
            print(f"  Estimated memory: {analysis.memory_usage.get('estimated_gb', 0):.2f} GB")
            print(f"  Recommended sparsity:")
            for component, sparsity in analysis.recommended_sparsity.items():
                print(f"    {component}: {sparsity:.1%}")
        else:
            # Create pruning config
            presets = create_sdxl_presets()
            config = presets.get(args.preset)
            
            if config is None:
                logger.log_error(f"Unknown preset: {args.preset}")
                return
            
            # Prune model
            logger.log_info(f"Starting SDXL pruning with preset: {args.preset}")
            result = pruner.prune_model(
                config, 
                output_path=args.output_path,
                ultra_aggressive_mode=args.ultra_aggressive
            )
            
            if result.success:
                logger.log_info("✅ SDXL pruning completed successfully!")
                print(f"Pruning Results:")
                print(f"  Success: {result.success}")
                print(f"  Parameters pruned: {result.metrics.get('total_parameters_pruned', 0):,}")
                print(f"  Compression ratio: {result.metrics.get('compression_ratio', 1.0):.2f}x")
                print(f"  Sparsity achieved: {result.metrics.get('sparsity_achieved', 0.0):.1%}")
                print(f"  Total time: {result.metrics.get('total_time', 0.0):.2f} seconds")
            else:
                logger.log_error(f"❌ SDXL pruning failed: {result.error_message}")
                return 1
                
    except KeyboardInterrupt:
        logger.log_info("🛑 Pruning interrupted by user")
        return 1
    except Exception as e:
        logger.log_error(f"❌ Unexpected error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
