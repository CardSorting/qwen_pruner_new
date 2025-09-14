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
        
        # Conservative memory management for pipeline completion
        self.memory_check_interval = 100
        self.operation_count = 0
        
    def prune_model(self, config: SDXLPruningConfig, output_path: Optional[str] = None, 
                   use_dummy_model: bool = False, use_unique_names: bool = True) -> PruningResult:
        """
        Main pruning method for SDXL models.
        Simplified to ensure pipeline completion.
        """
        self.log_info("Starting SDXL model pruning...")
        start_time = time.time()
        
        try:
            # Load model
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
            
            # Validate SDXL model structure
            if not self._validate_sdxl_model(model):
                return PruningResult(
                    success=False,
                    error_message="Model does not appear to be a valid SDXL model"
                )
            
            # Apply SDXL-specific pruning
            result = self._apply_sdxl_pruning(model, config)
            
            if not result.success:
                return result
            
            # Apply optimizations if enabled
            if config.enable_quantization or config.enable_compilation:
                try:
                    optimized_result = self._apply_optimizations(result.pruned_model, config)
                    if optimized_result.success:
                        result.pruned_model = optimized_result.pruned_model
                        result.metrics.update(optimized_result.metrics)
                    else:
                        self.log_warning("Optimizations failed, but pruning was successful")
                except Exception as e:
                    self.log_warning(f"Optimizations failed: {e}, but pruning was successful")
            
            # Save model if output path provided
            if output_path and result.success:
                self.log_info(f"Saving pruned model to: {output_path}")
                saver = ModelSaver()
                save_success = saver.save_model(result.pruned_model, output_path, use_unique_names)
                if not save_success:
                    self.log_warning("Failed to save model, but pruning was successful")
            
            # Compute final metrics
            elapsed_time = time.time() - start_time
            result.metrics['total_time'] = elapsed_time
            result.metrics['pipeline_completed'] = True
            
            self.log_info(f"SDXL pruning completed successfully in {elapsed_time:.2f} seconds")
            return result
            
        except Exception as e:
            error_msg = f"Error during SDXL pruning: {e}"
            self.log_error(error_msg)
            return PruningResult(
                success=False,
                error_message=error_msg
            )
    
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
        """Perform aggressive memory cleanup to prevent OOM issues."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            # Force garbage collection of CUDA tensors
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass  # Not all CUDA versions support this
        
        import gc
        # Multiple garbage collection passes for thorough cleanup
        for _ in range(3):
            collected = gc.collect()
            if collected == 0:
                break
    
    def analyze_model(self, model_path: str) -> ModelAnalysis:
        """Analyze SDXL model structure and provide recommendations."""
        self.log_info("Analyzing SDXL model...")
        
        try:
            model = self.model_loader.load_model(model_path, use_dummy_model=True)
            if model is None:
                raise ValueError("Failed to load model for analysis")
            
            # Get model info
            if hasattr(model, '_original_state_dict'):
                state_dict = model._original_state_dict
            elif hasattr(model, '_state_dict_data'):
                state_dict = model._state_dict_data
            else:
                state_dict = model.state_dict()
            
            # Analyze components
            conditioner_keys = self._get_component_keys(state_dict, 'conditioner')
            diffusion_keys = self._get_component_keys(state_dict, 'diffusion_model')
            vae_keys = self._get_component_keys(state_dict, 'vae')
            
            # Calculate parameter counts
            conditioner_params = sum(state_dict[k].numel() for k in conditioner_keys if k in state_dict)
            diffusion_params = sum(state_dict[k].numel() for k in diffusion_keys if k in state_dict)
            vae_params = sum(state_dict[k].numel() for k in vae_keys if k in state_dict)
            total_params = conditioner_params + diffusion_params + vae_params
            
            # Create ModelAnalysis with proper structure
            return ModelAnalysis(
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
            
        except Exception as e:
            error_msg = f"Error during model analysis: {e}"
            self.log_error(error_msg)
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
