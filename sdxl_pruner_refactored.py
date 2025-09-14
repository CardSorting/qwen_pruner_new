#!/usr/bin/env python3
"""
Refactored SDXL Pruning Pipeline
===============================

Modular, high-performance SDXL pruning implementation with separated concerns
and flattened batch processing for maximum efficiency.
"""

import torch
import torch.nn as nn
import time
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor
from logger import setup_logger, get_logger, LoggerMixin

# Import modular components
from optimization_config import OptimizationConfig, create_component_configs
from tensor_processor import TensorProcessor, TensorProcessingConfig
from memory_manager import SmartMemoryManager, MemoryConfig
from batch_scheduler import SimpleBatchScheduler, BatchConfig
from performance_monitor import PerformanceMonitor

from sdxl_config import SDXLPruningConfig
from pruning_types import PruningResult, PruningMetrics, ModelAnalysis

# Import worker system components
from worker_system_startup import initialize_worker_system, get_worker_manager
from worker_pool_coordinator import get_worker_pool_coordinator, start_coordinator
from queue_worker_manager import Task, TaskPriority, submit_tensor_task, submit_batch_task


class RefactoredSDXLPruner(LoggerMixin):
    """Refactored SDXL pruner with modular components."""
    
    def __init__(self, model_path: str, force_cpu: bool = False, 
                 optimization_config: Optional[OptimizationConfig] = None):
        super().__init__()
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
        
        # Use provided config or create optimized default
        self.config = optimization_config or OptimizationConfig()
        
        # Disable worker system if using CPU (to avoid hanging)
        if self.device.type == 'cpu':
            self.config.enable_parallel_processing = False
            self.log_info("🚫 Disabled parallel processing for CPU mode")
        
        # Create component configurations
        component_configs = create_component_configs(self.config)
        
        # Initialize modular components
        self.tensor_processor = TensorProcessor(component_configs['tensor_processing'])
        self.memory_manager = SmartMemoryManager(component_configs['memory'])
        self.batch_scheduler = SimpleBatchScheduler(component_configs['batch'])
        self.performance_monitor = PerformanceMonitor()
        
        # Initialize worker system for parallel processing
        self.worker_system_initialized = False
        self.worker_manager = None
        self.coordinator = None
        
        if self.config.enable_parallel_processing:
            self._initialize_worker_system()
        
        # Legacy worker pool for backward compatibility
        if self.config.enable_parallel_processing and not self.worker_system_initialized:
            self.worker_pool = ThreadPoolExecutor(max_workers=self.config.max_workers)
        else:
            self.worker_pool = None
        
        # SDXL component patterns
        self.sdxl_components = {
            'conditioner': ['conditioner.embedders', 'text_encoder'],
            'diffusion_model': ['model.diffusion_model', 'transformer'],
            'vae': ['first_stage_model', 'vae']
        }
        
        self.log_info(f"Refactored SDXL Pruner initialized on device: {self.device}")
        self.log_info(f"Memory budget: {self.config.memory_budget_gb}GB")
        self.log_info(f"Max workers: {self.config.max_workers}")
        self.log_info(f"Parallel processing: {self.config.enable_parallel_processing}")
        self.log_info(f"Worker system initialized: {self.worker_system_initialized}")
    
    def _initialize_worker_system(self):
        """Initialize the worker system for parallel processing."""
        try:
            # Initialize worker system
            self.worker_system_initialized = initialize_worker_system()
            
            if self.worker_system_initialized:
                self.worker_manager = get_worker_manager()
                self.coordinator = get_worker_pool_coordinator()
                self.coordinator.start()
                self.log_info("✅ Worker system initialized successfully")
            else:
                self.log_warning("⚠️ Failed to initialize worker system, falling back to legacy worker pool")
                
        except Exception as e:
            self.log_error(f"Error initializing worker system: {e}")
            self.worker_system_initialized = False
    
    def prune_model(self, config: SDXLPruningConfig, output_path: Optional[str] = None, 
                   use_dummy_model: bool = False, use_unique_names: bool = True, 
                   ultra_aggressive_mode: bool = True) -> PruningResult:
        """Main pruning method with modular components."""
        self.log_info("🚀 Starting refactored SDXL model pruning...")
        
        start_time = time.time()
        self.performance_monitor.start_monitoring()
        
        try:
            # Enable performance optimizations
            self._enable_performance_optimizations()
            
            with self.memory_manager.memory_context("Refactored_Pruning"):
                # Load model efficiently
                model = self._load_model_optimized()
                if model is None:
                    return PruningResult(success=False, error_message="Failed to load model")
                
                # Get state dict once
                state_dict = self._get_state_dict(model)
                
                # Process components with modular approach
                total_pruned = 0
                total_original = 0
                
                components = [
                    ('conditioner', config.conditioner_sparsity),
                    ('diffusion_model', config.diffusion_model_sparsity),
                    ('vae', config.vae_sparsity)
                ]
                
                for component_type, sparsity in components:
                    if sparsity > 0:
                        try:
                            self.log_info(f"🔍 Starting {component_type} processing...")
                            pruned_count, original_count = self._process_component_modular(
                                state_dict, component_type, sparsity
                            )
                            total_pruned += pruned_count
                            total_original += original_count
                            self.log_info(f"✅ {component_type} completed: {pruned_count:,}/{original_count:,}")
                        except Exception as e:
                            self.log_error(f"❌ Error processing {component_type}: {e}")
                            import traceback
                            self.log_error(f"Traceback: {traceback.format_exc()}")
                            raise
                
                # Create optimized result
                remaining_params = total_original - total_pruned
                metrics = {
                    'total_parameters_original': total_original,
                    'total_parameters_pruned': total_pruned,
                    'compression_ratio': total_original / remaining_params if remaining_params > 0 else float('inf'),
                    'sparsity_achieved': total_pruned / total_original if total_original > 0 else 0.0,
                    'total_time': time.time() - start_time,
                    'optimization_level': 'modular_high_performance'
                }
                
                # Add performance metrics
                performance_report = self.performance_monitor.get_performance_report()
                metrics.update({
                    'performance_score': performance_report['performance_score'],
                    'throughput_tensors_per_sec': performance_report['metrics']['throughput_tensors_per_sec'],
                    'memory_efficiency': performance_report['metrics']['memory_efficiency']
                })
                
                self.log_info(f"✅ Refactored pruning completed: {total_pruned:,}/{total_original:,} parameters pruned")
                self.performance_monitor.log_performance_summary()
                
                # Save the pruned model if output path is provided
                if output_path:
                    self.log_info(f"💾 Saving pruned model to: {output_path}")
                    try:
                        from model_utils import ModelSaver
                        saver = ModelSaver()
                        save_success = saver.save_model(
                            model, 
                            output_path, 
                            config=config,
                            original_model_path=self.model_path
                        )
                        if save_success:
                            self.log_info(f"✅ Pruned model saved successfully to: {output_path}")
                        else:
                            self.log_warning(f"⚠️ Failed to save pruned model to: {output_path}")
                    except Exception as e:
                        self.log_error(f"❌ Error saving pruned model: {e}")
                
                return PruningResult(
                    success=True,
                    pruned_model=model,
                    metrics=metrics
                )
                
        except Exception as e:
            self.log_error(f"Refactored pruning failed: {e}")
            return PruningResult(success=False, error_message=str(e))
        finally:
            if hasattr(self, 'worker_pool') and self.worker_pool:
                self.worker_pool.shutdown(wait=True)
    
    def _process_component_modular(self, state_dict: Dict[str, torch.Tensor], 
                                  component_type: str, sparsity: float) -> Tuple[int, int]:
        """Process component tensors using modular components."""
        self.log_info(f"🔥 Processing {component_type} component (sparsity: {sparsity:.1%})")
        
        # Get component keys
        component_keys = self._get_component_keys(state_dict, component_type)
        if not component_keys:
            self.log_warning(f"No {component_type} keys found")
            return 0, 0
        
        # Adaptive batch sizing based on available memory
        available_memory = self.memory_manager._get_memory_usage()
        batch_size = self.memory_manager.adaptive_batch_size(available_memory)
        
        self.log_info(f"📦 Using adaptive batch size: {batch_size} (memory: {available_memory:.2f}GB)")
        
        # Create intelligent batches using batch scheduler
        batches = self.batch_scheduler.create_smart_batches(component_keys, state_dict, batch_size)
        
        total_pruned = 0
        total_original = 0
        
        # Process batches with modular tensor processor
        if self.config.enable_parallel_processing and self.worker_system_initialized:
            results = self._process_batches_with_worker_system(batches, sparsity)
        elif self.config.enable_parallel_processing and self.worker_pool:
            results = self._process_batches_parallel(batches, sparsity)
        else:
            results = self._process_batches_sequential(batches, sparsity)
        
        # Aggregate results
        for batch_pruned, batch_original in results:
            total_pruned += batch_pruned
            total_original += batch_original
        
        # Update batch scheduler statistics
        processing_time = 1.0  # Use a small positive value to avoid division by zero
        self.batch_scheduler.update_batch_stats(len(batches), processing_time, len(component_keys))
        
        self.log_info(f"✅ {component_type}: {total_pruned:,}/{total_original:,} parameters pruned")
        self.log_info(f"📊 Processed {len(batches)} batches")
        
        return total_pruned, total_original
    
    def _process_batches_with_worker_system(self, batches: List[List[Tuple[str, torch.Tensor]]], 
                                          sparsity: float) -> List[Tuple[int, int]]:
        """Process batches using the new worker system."""
        self.log_info(f"🚀 Processing {len(batches)} batches with worker system")
        
        # Create tasks for each batch
        tasks = []
        for i, batch in enumerate(batches):
            task = Task(
                id=f"batch_{i}",
                function=self._process_single_batch,
                args=(batch, sparsity),
                priority=TaskPriority.NORMAL,
                metadata={'batch_index': i, 'batch_size': len(batch)}
            )
            tasks.append(task)
        
        # Submit tasks to worker system
        futures = []
        for task in tasks:
            future = submit_batch_task(
                task.function,
                *task.args,
                priority=task.priority,
                task_id=task.id
            )
            futures.append(future)
        
        # Collect results
        results = []
        for i, future in enumerate(futures):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                self.log_error(f"Batch {i} failed: {e}")
                results.append((0, 0))
        
        return results
    
    def _process_batches_parallel(self, batches: List[List[Tuple[str, torch.Tensor]]], 
                                 sparsity: float) -> List[Tuple[int, int]]:
        """Process batches in parallel using worker pool."""
        self.log_info(f"🚀 Processing {len(batches)} batches in parallel with {self.config.max_workers} workers")
        
        # Submit all batches to worker pool
        future_to_batch = {}
        for i, batch in enumerate(batches):
            future = self.worker_pool.submit(self._process_single_batch, batch, sparsity)
            future_to_batch[future] = i
        
        # Collect results as they complete
        results = [None] * len(batches)
        for future in future_to_batch:
            batch_idx = future_to_batch[future]
            try:
                results[batch_idx] = future.result()
            except Exception as e:
                self.log_error(f"Batch {batch_idx} failed: {e}")
                results[batch_idx] = (0, 0)
        
        return results
    
    def _process_batches_sequential(self, batches: List[List[Tuple[str, torch.Tensor]]], 
                                   sparsity: float) -> List[Tuple[int, int]]:
        """Process batches sequentially with smart scheduling."""
        results = []
        
        for i, batch in enumerate(batches):
            batch_start_time = time.time()
            
            # Process batch using tensor processor
            batch_result = self._process_single_batch(batch, sparsity)
            results.append(batch_result)
            
            # Record performance metrics
            processing_time = time.time() - batch_start_time
            memory_usage = self.memory_manager._get_memory_usage()
            total_params = sum(tensor.numel() for _, tensor in batch if isinstance(tensor, torch.Tensor))
            
            self.performance_monitor.record_batch_processing(
                len(batch), processing_time, total_params, memory_usage
            )
            
            # Smart cleanup
            self.memory_manager.smart_cleanup()
            
            # Log progress for large batches
            if len(batches) > 10 and i % (len(batches) // 10) == 0:
                progress = (i + 1) / len(batches) * 100
                self.log_info(f"📊 Progress: {progress:.1f}% ({i+1}/{len(batches)} batches)")
        
        return results
    
    def _process_single_batch(self, batch: List[Tuple[str, torch.Tensor]], 
                             sparsity: float) -> Tuple[int, int]:
        """Process a single batch using the tensor processor."""
        return self.tensor_processor.process_tensor_batch(batch, sparsity)
    
    def _load_model_optimized(self) -> Optional[nn.Module]:
        """Load model with optimizations enabled."""
        try:
            # Use the proper ModelLoader for safetensors support
            from model_utils import ModelLoader
            loader = ModelLoader(force_cpu=(self.device.type == 'cpu'))
            model = loader.load_model(self.model_path)
            
            return model
            
        except Exception as e:
            self.log_error(f"Model loading failed: {e}")
            return None
    
    def _get_state_dict(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        """Get state dict efficiently."""
        if hasattr(model, '_original_state_dict'):
            return model._original_state_dict
        elif hasattr(model, '_state_dict_data'):
            return model._state_dict_data
        else:
            return model.state_dict()
    
    def _get_component_keys(self, state_dict: Dict[str, torch.Tensor], component: str) -> List[str]:
        """Get keys for a specific SDXL component."""
        patterns = self.sdxl_components.get(component, [])
        keys = []
        
        for key in state_dict.keys():
            for pattern in patterns:
                if pattern in key:
                    keys.append(key)
                    break
        
        return keys
    
    def _enable_performance_optimizations(self):
        """Enable performance optimizations."""
        if self.config.enable_fast_math and torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        
        if self.config.enable_cuda_optimizations and torch.cuda.is_available():
            # Enable memory efficient attention
            try:
                torch.backends.cuda.enable_mem_efficient_sdp(True)
            except Exception:
                pass
    
    def analyze_model(self, model_path: str) -> ModelAnalysis:
        """Analyze SDXL model structure and provide pruning recommendations."""
        self.log_info(f"Analyzing SDXL model: {model_path}")
        
        try:
            # Load model for analysis
            model = self._load_model_optimized()
            if model is None:
                raise ValueError("Failed to load model for analysis")
            
            # Get model state dict
            state_dict = self._get_state_dict(model)
            
            # Analyze SDXL components
            conditioner_keys = self._get_component_keys(state_dict, 'conditioner')
            diffusion_keys = self._get_component_keys(state_dict, 'diffusion_model')
            vae_keys = self._get_component_keys(state_dict, 'vae')
            
            # Count parameters
            conditioner_params = sum(state_dict[k].numel() for k in conditioner_keys if k in state_dict and isinstance(state_dict[k], torch.Tensor))
            diffusion_params = sum(state_dict[k].numel() for k in diffusion_keys if k in state_dict and isinstance(state_dict[k], torch.Tensor))
            vae_params = sum(state_dict[k].numel() for k in vae_keys if k in state_dict and isinstance(state_dict[k], torch.Tensor))
            
            total_params = conditioner_params + diffusion_params + vae_params
            
            # Create ModelAnalysis with proper structure
            analysis = ModelAnalysis(
                text_encoder={'conditioner': conditioner_params},
                transformer={'diffusion_model': diffusion_params},
                vae={'vae': vae_params},
                total_parameters=total_params,
                memory_usage={'estimated_gb': total_params * 4 / (1024**3)},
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
            raise ValueError(error_msg)
    
    def cleanup(self):
        """Cleanup resources and shutdown worker system."""
        try:
            if self.worker_system_initialized and self.coordinator:
                self.coordinator.stop()
                self.log_info("✅ Worker system coordinator stopped")
            
            if hasattr(self, 'worker_pool') and self.worker_pool:
                self.worker_pool.shutdown(wait=True)
                self.log_info("✅ Legacy worker pool shutdown")
            
            # Cleanup memory manager
            if hasattr(self.memory_manager, 'cleanup'):
                self.memory_manager.cleanup()
            
            self.log_info("✅ RefactoredSDXLPruner cleanup completed")
            
        except Exception as e:
            self.log_error(f"Error during cleanup: {e}")
    
    def __del__(self):
        """Destructor to ensure cleanup."""
        try:
            self.cleanup()
        except:
            pass  # Ignore errors during destruction


def main():
    """Main entry point for refactored SDXL pruner."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Refactored SDXL-Only Model Pruning System")
    parser.add_argument("--model_path", help="Path to SDXL model")
    parser.add_argument("--preset", default="sdxl_balanced", help="Pruning preset to use")
    parser.add_argument("--output_path", default="../sdxl-model-pruned", help="Output path for pruned model")
    parser.add_argument("--analyze_only", action="store_true", help="Only analyze the model, don't prune")
    parser.add_argument("--list_presets", action="store_true", help="List available presets")
    parser.add_argument("--force_cpu", action="store_true", help="Force CPU usage")
    parser.add_argument("--config", default="optimized", 
                       choices=["ultra_aggressive", "optimized", "balanced", "conservative"], 
                       help="Optimization configuration")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger()
    logger = get_logger()
    
    # List presets if requested
    if args.list_presets:
        print("Available SDXL presets:")
        from sdxl_config import get_sdxl_preset_descriptions
        descriptions = get_sdxl_preset_descriptions()
        for name, desc in descriptions.items():
            print(f"  {name}: {desc}")
        return
    
    # Validate arguments
    if not args.model_path and not args.analyze_only:
        logger.error("Model path is required")
        return
    
    try:
        # Create optimization configuration
        from optimization_config import get_config_by_name
        opt_config = get_config_by_name(args.config)
        
        # Create refactored SDXL pruner
        pruner = RefactoredSDXLPruner(args.model_path, force_cpu=args.force_cpu, 
                                     optimization_config=opt_config)
        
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
            from sdxl_config import create_sdxl_presets
            presets = create_sdxl_presets()
            config = presets.get(args.preset)
            
            if config is None:
                logger.error(f"Unknown preset: {args.preset}")
                return
            
            # Prune model
            logger.info(f"Starting refactored SDXL pruning with preset: {args.preset}")
            result = pruner.prune_model(config, output_path=args.output_path)
            
            if result.success:
                logger.info("✅ Refactored SDXL pruning completed successfully!")
                print(f"Pruning Results:")
                print(f"  Success: {result.success}")
                print(f"  Parameters pruned: {result.metrics.get('total_parameters_pruned', 0):,}")
                print(f"  Compression ratio: {result.metrics.get('compression_ratio', 1.0):.2f}x")
                print(f"  Sparsity achieved: {result.metrics.get('sparsity_achieved', 0.0):.1%}")
                print(f"  Total time: {result.metrics.get('total_time', 0.0):.2f} seconds")
                print(f"  Performance score: {result.metrics.get('performance_score', 0.0):.1f}/100")
            else:
                logger.error(f"❌ Refactored SDXL pruning failed: {result.error_message}")
                return 1
                
    except KeyboardInterrupt:
        logger.info("🛑 Pruning interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"❌ Unexpected error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
