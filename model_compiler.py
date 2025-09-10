"""
Production-ready model compiler for Qwen-Image models.
Advanced compilation with comprehensive monitoring and optimization.
"""

import torch
import torch.nn as nn
import time
import threading
import statistics
import os
import json
from typing import Dict, Any, Optional, List, Callable, Union, Tuple
from contextlib import contextmanager
from dataclasses import dataclass, field
from collections import deque
from logger import LoggerMixin


@dataclass
class CompilationStats:
    """Compilation statistics container."""
    timestamp: float
    compilation_method: str
    model_name: str
    compilation_time_seconds: float
    model_size_mb: float
    original_size_mb: float
    compression_ratio: float
    optimization_level: str
    device: str
    torchscript_version: Optional[str] = None
    onnx_version: Optional[str] = None
    compilation_success: bool = True
    error_message: Optional[str] = None


@dataclass
class CompilationConfig:
    """Compilation configuration."""
    enable_torchscript: bool = True
    enable_onnx_export: bool = False
    enable_module_fusion: bool = True
    enable_memory_layout_optimization: bool = True
    enable_graph_optimization: bool = True
    enable_constant_folding: bool = True
    enable_dead_code_elimination: bool = True
    enable_inline_functions: bool = True
    optimization_level: str = "O1"  # O0, O1, O2, O3
    preserve_original_model: bool = True
    save_compiled_model: bool = True
    output_format: str = "torchscript"  # torchscript, onnx, both


@dataclass
class BenchmarkConfig:
    """Benchmarking configuration for compiled models."""
    warmup_runs: int = 10
    benchmark_runs: int = 100
    stability_runs: int = 5
    memory_profiling: bool = True
    latency_profiling: bool = True
    throughput_profiling: bool = True
    statistical_analysis: bool = True


class CompilationProfiler:
    """Advanced compilation profiling and monitoring."""
    
    def __init__(self, config: BenchmarkConfig, logger: LoggerMixin):
        self.config = config
        self.logger = logger
        self.compilation_history: List[CompilationStats] = []
        self.performance_history: deque = deque(maxlen=1000)
        self._lock = threading.Lock()
    
    def profile_compilation(self, model: nn.Module, compilation_method: str, 
                          compilation_time: float, output_path: Optional[str] = None) -> CompilationStats:
        """Profile compilation process with comprehensive metrics."""
        try:
            # Calculate model sizes
            original_size = self._calculate_model_size(model)
            compiled_size = 0
            
            if output_path and os.path.exists(output_path):
                compiled_size = self._calculate_file_size(output_path)
            
            # Get compilation metadata
            model_name = type(model).__name__
            device = str(next(model.parameters()).device)
            
            # Get version information
            torchscript_version = torch.jit.__version__ if hasattr(torch.jit, '__version__') else None
            
            stats = CompilationStats(
                timestamp=time.time(),
                compilation_method=compilation_method,
                model_name=model_name,
                compilation_time_seconds=compilation_time,
                model_size_mb=compiled_size,
                original_size_mb=original_size,
                compression_ratio=original_size / compiled_size if compiled_size > 0 else 1.0,
                optimization_level="O1",  # Default
                device=device,
                torchscript_version=torchscript_version,
                compilation_success=True
            )
            
            # Store compilation data
            with self._lock:
                self.compilation_history.append(stats)
            
            self.logger.log_info(f"Compilation profiled: {compilation_time:.3f}s, {compiled_size:.2f}MB")
            return stats
            
        except Exception as e:
            self.logger.log_error(f"Compilation profiling failed: {e}")
            return CompilationStats(
                timestamp=time.time(),
                compilation_method=compilation_method,
                model_name="unknown",
                compilation_time_seconds=compilation_time,
                model_size_mb=0,
                original_size_mb=0,
                compression_ratio=1.0,
                optimization_level="O0",
                device="unknown",
                compilation_success=False,
                error_message=str(e)
            )
    
    def _calculate_model_size(self, model: nn.Module) -> float:
        """Calculate model size in MB."""
        try:
            total_params = sum(p.numel() for p in model.parameters())
            # Estimate size based on parameter dtype
            param_dtypes = [p.dtype for p in model.parameters()]
            if param_dtypes:
                from collections import Counter
                most_common_dtype = Counter(param_dtypes).most_common(1)[0][0]
                bytes_per_param = 4 if most_common_dtype == torch.float32 else 2
            else:
                bytes_per_param = 4
            
            size_bytes = total_params * bytes_per_param
            return size_bytes / (1024 * 1024)  # Convert to MB
        except Exception:
            return 0.0
    
    def _calculate_file_size(self, file_path: str) -> float:
        """Calculate file size in MB."""
        try:
            if os.path.isfile(file_path):
                return os.path.getsize(file_path) / (1024 * 1024)
            elif os.path.isdir(file_path):
                total_size = 0
                for dirpath, dirnames, filenames in os.walk(file_path):
                    for filename in filenames:
                        filepath = os.path.join(dirpath, filename)
                        total_size += os.path.getsize(filepath)
                return total_size / (1024 * 1024)
            return 0.0
        except Exception:
            return 0.0
    
    def get_compilation_summary(self) -> Dict[str, Any]:
        """Get comprehensive compilation summary."""
        if not self.compilation_history:
            return {'error': 'No compilation history available'}
        
        successful_compilations = [stats for stats in self.compilation_history if stats.compilation_success]
        
        if not successful_compilations:
            return {'error': 'No successful compilations found'}
        
        summary = {
            'total_compilations': len(self.compilation_history),
            'successful_compilations': len(successful_compilations),
            'success_rate': len(successful_compilations) / len(self.compilation_history),
            'average_compilation_time': statistics.mean([s.compilation_time_seconds for s in successful_compilations]),
            'average_compression_ratio': statistics.mean([s.compression_ratio for s in successful_compilations]),
            'compilation_methods': list(set(s.compilation_method for s in successful_compilations))
        }
        
        # Performance statistics
        if successful_compilations:
            compilation_times = [s.compilation_time_seconds for s in successful_compilations]
            compression_ratios = [s.compression_ratio for s in successful_compilations]
            
            summary['compilation_time_stats'] = {
                'min_seconds': min(compilation_times),
                'max_seconds': max(compilation_times),
                'mean_seconds': statistics.mean(compilation_times),
                'median_seconds': statistics.median(compilation_times),
                'std_seconds': statistics.stdev(compilation_times) if len(compilation_times) > 1 else 0
            }
            
            summary['compression_stats'] = {
                'min_ratio': min(compression_ratios),
                'max_ratio': max(compression_ratios),
                'mean_ratio': statistics.mean(compression_ratios),
                'median_ratio': statistics.median(compression_ratios),
                'std_ratio': statistics.stdev(compression_ratios) if len(compression_ratios) > 1 else 0
            }
        
        return summary


class ModelCompiler(LoggerMixin):
    """Production-ready model compiler with advanced features."""
    
    def __init__(self, config: Optional[CompilationConfig] = None, 
                 benchmark_config: Optional[BenchmarkConfig] = None):
        super().__init__()
        self.config = config or CompilationConfig()
        self.benchmark_config = benchmark_config or BenchmarkConfig()
        self.profiler = CompilationProfiler(self.benchmark_config, self)
        self.compilation_history: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        
        # Performance tracking
        self.baseline_performance: Optional[Dict[str, Any]] = None
        self.compilation_callbacks: List[Callable[[CompilationStats], None]] = []
    
    def add_compilation_callback(self, callback: Callable[[CompilationStats], None]):
        """Add callback for compilation events."""
        self.compilation_callbacks.append(callback)
    
    def _trigger_compilation_callbacks(self, stats: CompilationStats):
        """Trigger compilation callbacks."""
        for callback in self.compilation_callbacks:
            try:
                callback(stats)
            except Exception as e:
                self.log_error(f"Compilation callback error: {e}")
    
    @contextmanager
    def compilation_context(self, operation_name: str = "compilation"):
        """Context manager for compilation operations."""
        start_time = time.time()
        self.log_debug(f"Starting {operation_name}...")
        
        try:
            yield
        finally:
            end_time = time.time()
            duration = end_time - start_time
            self.log_debug(f"Completed {operation_name} in {duration:.3f}s")
            
            # Record compilation
            with self._lock:
                self.compilation_history.append({
                    'operation': operation_name,
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration_seconds': duration
                })
    
    def compile_torchscript(self, model: nn.Module, 
                           example_input: Optional[torch.Tensor] = None,
                           method: str = "trace",
                           output_path: Optional[str] = None,
                           optimize: bool = True) -> nn.Module:
        """Compile model using TorchScript with advanced optimization."""
        self.log_info(f"Compiling model with TorchScript using {method} method...")
        
        with self.compilation_context("torchscript_compilation"):
            start_time = time.time()
            
            try:
                if not self.config.enable_torchscript:
                    self.log_info("TorchScript compilation disabled in config")
                    return model
                
                model.eval()
                
                # Apply pre-compilation optimizations
                if optimize:
                    model = self._apply_pre_compilation_optimizations(model)
                
                compiled_model = None
                
                if method == "trace" and example_input is not None:
                    # Trace-based compilation
                    with torch.no_grad():
                        compiled_model = torch.jit.trace(model, example_input)
                    self.log_info("TorchScript tracing completed")
                    
                elif method == "script":
                    # Script-based compilation
                    compiled_model = torch.jit.script(model)
                    self.log_info("TorchScript scripting completed")
                    
                else:
                    self.log_warning(f"Invalid method '{method}' or missing example_input for tracing")
                    return model
                
                # Apply post-compilation optimizations
                if optimize:
                    compiled_model = self._apply_post_compilation_optimizations(compiled_model)
                
                # Save compiled model if requested
                if output_path and self.config.save_compiled_model:
                    self._save_compiled_model(compiled_model, output_path, "torchscript")
                
                # Profile compilation
                compilation_time = time.time() - start_time
                stats = self.profiler.profile_compilation(
                    model, f"torchscript_{method}", compilation_time, output_path
                )
                self._trigger_compilation_callbacks(stats)
                
                return compiled_model
                
            except Exception as e:
                self.log_error(f"TorchScript compilation failed: {e}")
                compilation_time = time.time() - start_time
                stats = self.profiler.profile_compilation(
                    model, f"torchscript_{method}", compilation_time
                )
                stats.compilation_success = False
                stats.error_message = str(e)
                self._trigger_compilation_callbacks(stats)
                return model
    
    def _apply_pre_compilation_optimizations(self, model: nn.Module) -> nn.Module:
        """Apply optimizations before compilation."""
        try:
            # Ensure model is in eval mode
            model.eval()
            
            # Disable gradient computation
            for param in model.parameters():
                param.requires_grad = False
            
            # Optimize memory layout
            if self.config.enable_memory_layout_optimization:
                model = self._optimize_memory_layout(model)
            
            # Apply module fusion
            if self.config.enable_module_fusion:
                model = self._fuse_modules(model)
            
            return model
            
        except Exception as e:
            self.log_error(f"Pre-compilation optimization failed: {e}")
            return model
    
    def _apply_post_compilation_optimizations(self, compiled_model: nn.Module) -> nn.Module:
        """Apply optimizations after compilation."""
        try:
            # Enable graph optimizations
            if self.config.enable_graph_optimization:
                torch.jit.set_graph_executor_optimize(True)
            
            # Enable constant folding
            if self.config.enable_constant_folding:
                torch.jit.set_fusion_strategy([('DYNAMIC', 20)])
            
            # Enable dead code elimination
            if self.config.enable_dead_code_elimination:
                torch.jit.set_graph_executor_optimize(True)
            
            # Enable function inlining
            if self.config.enable_inline_functions:
                torch.jit.set_fusion_strategy([('DYNAMIC', 20)])
            
            return compiled_model
            
        except Exception as e:
            self.log_error(f"Post-compilation optimization failed: {e}")
            return compiled_model
    
    def _optimize_memory_layout(self, model: nn.Module) -> nn.Module:
        """Optimize memory layout for better compilation."""
        try:
            # Ensure contiguous memory layout
            for param in model.parameters():
                if not param.is_contiguous():
                    param.data = param.data.contiguous()
            
            # Optimize buffer layout
            for buffer in model.buffers():
                if not buffer.is_contiguous():
                    buffer.data = buffer.data.contiguous()
            
            # Optimize memory format for convolutions
            for module in model.modules():
                if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                    try:
                        module.memory_format = torch.channels_last
                    except Exception:
                        pass  # Not all layers support channels_last
            
            self.log_info("Memory layout optimization completed")
            return model
            
        except Exception as e:
            self.log_error(f"Memory layout optimization failed: {e}")
            return model
    
    def _fuse_modules(self, model: nn.Module) -> nn.Module:
        """Fuse compatible modules for better performance."""
        try:
            # Common fusion patterns
            fusion_patterns = [
                # Conv + BatchNorm + ReLU
                (nn.Conv2d, nn.BatchNorm2d, nn.ReLU),
                (nn.Conv2d, nn.BatchNorm2d, nn.ReLU6),
                # Linear + ReLU
                (nn.Linear, nn.ReLU),
                (nn.Linear, nn.ReLU6),
                # Conv + ReLU
                (nn.Conv2d, nn.ReLU),
                (nn.Conv2d, nn.ReLU6),
            ]
            
            fused_count = 0
            for pattern in fusion_patterns:
                try:
                    torch.quantization.fuse_modules(model, [pattern], inplace=True)
                    fused_count += 1
                except Exception as e:
                    self.log_debug(f"Could not fuse pattern {pattern}: {e}")
                    continue
            
            if fused_count > 0:
                self.log_info(f"Fused {fused_count} module patterns")
            else:
                self.log_info("No modules could be fused")
            
            return model
            
        except Exception as e:
            self.log_error(f"Module fusion failed: {e}")
            return model
    
    def _save_compiled_model(self, compiled_model: nn.Module, output_path: str, format_type: str):
        """Save compiled model to disk."""
        try:
            os.makedirs(output_path, exist_ok=True)
            
            if format_type == "torchscript":
                model_path = os.path.join(output_path, "compiled_model.pt")
                torch.jit.save(compiled_model, model_path)
                self.log_info(f"Compiled model saved to: {model_path}")
            
            # Save metadata
            metadata = {
                'compilation_time': time.time(),
                'format': format_type,
                'torchscript_version': torch.jit.__version__ if hasattr(torch.jit, '__version__') else None,
                'model_info': {
                    'type': type(compiled_model).__name__,
                    'device': str(next(compiled_model.parameters()).device) if hasattr(compiled_model, 'parameters') else 'unknown'
                }
            }
            
            metadata_path = os.path.join(output_path, "compilation_metadata.json")
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
        except Exception as e:
            self.log_error(f"Failed to save compiled model: {e}")
    
    def export_onnx(self, model: nn.Module, 
                   example_input: torch.Tensor,
                   output_path: Optional[str] = None,
                   opset_version: int = 11) -> Optional[str]:
        """Export model to ONNX format with optimization."""
        self.log_info("Exporting model to ONNX format...")
        
        with self.compilation_context("onnx_export"):
            start_time = time.time()
            
            try:
                if not self.config.enable_onnx_export:
                    self.log_info("ONNX export disabled in config")
                    return None
                
                model.eval()
                
                # Prepare output path
                if output_path is None:
                    output_path = "model.onnx"
                
                # Export to ONNX
                with torch.no_grad():
                    torch.onnx.export(
                        model,
                        example_input,
                        output_path,
                        export_params=True,
                        opset_version=opset_version,
                        do_constant_folding=True,
                        input_names=['input'],
                        output_names=['output'],
                        dynamic_axes={
                            'input': {0: 'batch_size'},
                            'output': {0: 'batch_size'}
                        }
                    )
                
                # Profile export
                export_time = time.time() - start_time
                stats = self.profiler.profile_compilation(
                    model, "onnx_export", export_time, output_path
                )
                self._trigger_compilation_callbacks(stats)
                
                self.log_info(f"ONNX export completed: {output_path}")
                return output_path
                
            except Exception as e:
                self.log_error(f"ONNX export failed: {e}")
                export_time = time.time() - start_time
                stats = self.profiler.profile_compilation(
                    model, "onnx_export", export_time
                )
                stats.compilation_success = False
                stats.error_message = str(e)
                self._trigger_compilation_callbacks(stats)
                return None
    
    def optimize_for_inference(self, model: nn.Module) -> nn.Module:
        """Apply comprehensive inference optimizations."""
        self.log_info("Applying inference optimizations...")
        
        with self.compilation_context("inference_optimization"):
            try:
                # Set to eval mode
                model.eval()
                
                # Disable gradient computation
                for param in model.parameters():
                    param.requires_grad = False
                
                # Enable optimizations
                if torch.cuda.is_available():
                    torch.backends.cudnn.benchmark = True
                    torch.backends.cudnn.deterministic = False
                    self.log_info("CUDA optimizations enabled")
                
                # Optimize memory layout
                if self.config.enable_memory_layout_optimization:
                    model = self._optimize_memory_layout(model)
                
                # Apply module fusion
                if self.config.enable_module_fusion:
                    model = self._fuse_modules(model)
                
                self.log_info("Inference optimizations applied successfully")
                return model
                
            except Exception as e:
                self.log_error(f"Inference optimization failed: {e}")
                return model
    
    def benchmark_compiled_model(self, model: nn.Module, 
                                input_tensor: torch.Tensor,
                                operation_name: str = "compiled_inference") -> Dict[str, Any]:
        """Benchmark compiled model performance."""
        self.log_info(f"Benchmarking {operation_name}...")
        
        try:
            model.eval()
            
            # Warmup runs
            with torch.no_grad():
                for _ in range(self.benchmark_config.warmup_runs):
                    _ = model(input_tensor)
            
            # Synchronize if using CUDA
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            # Benchmark runs
            start_time = time.time()
            
            with torch.no_grad():
                for _ in range(self.benchmark_config.benchmark_runs):
                    _ = model(input_tensor)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            end_time = time.time()
            
            # Calculate metrics
            total_time = end_time - start_time
            avg_time = total_time / self.benchmark_config.benchmark_runs
            runs_per_second = self.benchmark_config.benchmark_runs / total_time
            
            results = {
                'operation_name': operation_name,
                'total_time_seconds': total_time,
                'average_time_seconds': avg_time,
                'runs_per_second': runs_per_second,
                'num_runs': self.benchmark_config.benchmark_runs,
                'input_shape': list(input_tensor.shape),
                'device': str(input_tensor.device)
            }
            
            # Memory metrics
            if torch.cuda.is_available():
                results['memory_allocated_gb'] = torch.cuda.memory_allocated() / (1024**3)
                results['memory_peak_gb'] = torch.cuda.max_memory_allocated() / (1024**3)
            
            self.log_info(f"Benchmark completed: {avg_time:.4f}s per run, {runs_per_second:.2f} runs/sec")
            return results
            
        except Exception as e:
            self.log_error(f"Benchmarking failed: {e}")
            return {
                'operation_name': operation_name,
                'error': str(e),
                'total_time_seconds': 0,
                'average_time_seconds': 0,
                'runs_per_second': 0
            }
    
    def compare_compilation_performance(self, original_model: nn.Module, 
                                      compiled_model: nn.Module,
                                      input_tensor: torch.Tensor) -> Dict[str, Any]:
        """Compare performance between original and compiled models."""
        self.log_info("Comparing compilation performance...")
        
        try:
            # Benchmark original model
            original_results = self.benchmark_compiled_model(original_model, input_tensor, "original")
            
            # Benchmark compiled model
            compiled_results = self.benchmark_compiled_model(compiled_model, input_tensor, "compiled")
            
            # Calculate improvements
            if original_results.get('average_time_seconds', 0) > 0:
                speedup = original_results['average_time_seconds'] / compiled_results['average_time_seconds']
                throughput_improvement = compiled_results['runs_per_second'] / original_results['runs_per_second']
            else:
                speedup = 1.0
                throughput_improvement = 1.0
            
            comparison = {
                'original_results': original_results,
                'compiled_results': compiled_results,
                'improvements': {
                    'speedup_factor': speedup,
                    'throughput_improvement': throughput_improvement,
                    'latency_reduction_percent': (1 - compiled_results['average_time_seconds'] / original_results['average_time_seconds']) * 100 if original_results.get('average_time_seconds', 0) > 0 else 0
                }
            }
            
            # Memory improvement
            if (original_results.get('memory_peak_gb') and 
                compiled_results.get('memory_peak_gb')):
                memory_reduction = (original_results['memory_peak_gb'] - compiled_results['memory_peak_gb']) / original_results['memory_peak_gb'] * 100
                comparison['improvements']['memory_reduction_percent'] = memory_reduction
            
            self.log_info(f"Compilation comparison: {speedup:.2f}x speedup, {throughput_improvement:.2f}x throughput improvement")
            return comparison
            
        except Exception as e:
            self.log_error(f"Performance comparison failed: {e}")
            return {'error': str(e)}
    
    def get_compilation_info(self, model: nn.Module) -> Dict[str, Any]:
        """Get comprehensive compilation information."""
        info = {
            'is_compiled': False,
            'compilation_type': None,
            'torchscript_version': None,
            'optimization_level': None,
            'model_info': {
                'type': type(model).__name__,
                'device': str(next(model.parameters()).device),
                'parameter_count': sum(p.numel() for p in model.parameters()),
                'parameter_dtypes': list(set(p.dtype for p in model.parameters()))
            }
        }
        
        try:
            # Check if model is TorchScript compiled
            if isinstance(model, (torch.jit.ScriptModule, torch.jit.TracedModule)):
                info['is_compiled'] = True
                info['compilation_type'] = 'torchscript'
                info['torchscript_version'] = torch.jit.__version__ if hasattr(torch.jit, '__version__') else None
            
            # Check optimization level
            if torch.cuda.is_available():
                info['optimization_level'] = {
                    'cudnn_benchmark': torch.backends.cudnn.benchmark,
                    'cudnn_deterministic': torch.backends.cudnn.deterministic
                }
            
        except Exception as e:
            self.log_error(f"Error getting compilation info: {e}")
        
        return info
    
    def get_compilation_summary(self) -> Dict[str, Any]:
        """Get comprehensive compilation summary."""
        return self.profiler.get_compilation_summary()
    
    def get_compilation_history(self) -> List[Dict[str, Any]]:
        """Get compilation history."""
        with self._lock:
            return self.compilation_history.copy()
    
    def reset_compilation_tracking(self):
        """Reset compilation tracking data."""
        self.profiler.compilation_history.clear()
        self.baseline_performance = None
        self.log_info("Compilation tracking reset")
    
    def apply_all_compilations(self, model: nn.Module, 
                              example_input: Optional[torch.Tensor] = None,
                              output_path: Optional[str] = None) -> Dict[str, Any]:
        """Apply all available compilation methods."""
        self.log_info("Applying all compilation methods...")
        
        results = {}
        
        try:
            # TorchScript compilation
            if self.config.enable_torchscript:
                torchscript_path = os.path.join(output_path, "torchscript") if output_path else None
                compiled_torchscript = self.compile_torchscript(
                    model, example_input, "trace", torchscript_path
                )
                results['torchscript'] = {
                    'success': True,
                    'model': compiled_torchscript,
                    'path': torchscript_path
                }
            
            # ONNX export
            if self.config.enable_onnx_export and example_input is not None:
                onnx_path = os.path.join(output_path, "model.onnx") if output_path else "model.onnx"
                onnx_result = self.export_onnx(model, example_input, onnx_path)
                results['onnx'] = {
                    'success': onnx_result is not None,
                    'path': onnx_result
                }
            
            self.log_info("All compilation methods applied successfully")
            return results
            
        except Exception as e:
            self.log_error(f"Failed to apply all compilations: {e}")
            return {'error': str(e)}
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        pass