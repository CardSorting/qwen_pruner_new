"""
Production-ready inference optimizer for Qwen-Image models.
Advanced inference optimization with comprehensive monitoring and benchmarking.
"""

import torch
import torch.nn as nn
import time
import threading
import statistics
from typing import Dict, Any, Optional, List, Callable, Union, Tuple
from contextlib import contextmanager
from dataclasses import dataclass, field
from collections import deque
from logger import LoggerMixin


@dataclass
class InferenceStats:
    """Inference statistics container."""
    timestamp: float
    operation_name: str
    batch_size: int
    input_shape: List[int]
    device: str
    total_time_seconds: float
    average_time_seconds: float
    runs_per_second: float
    memory_peak_gb: Optional[float] = None
    memory_allocated_gb: Optional[float] = None
    throughput_samples_per_second: Optional[float] = None
    latency_p50_ms: Optional[float] = None
    latency_p95_ms: Optional[float] = None
    latency_p99_ms: Optional[float] = None


@dataclass
class OptimizationConfig:
    """Inference optimization configuration."""
    enable_fast_math: bool = True
    enable_attention_optimization: bool = True
    enable_convolution_optimization: bool = True
    enable_memory_optimization: bool = True
    enable_jit_optimization: bool = False
    enable_tensor_cores: bool = True
    enable_cudnn_benchmark: bool = True
    enable_deterministic: bool = False
    batch_size_optimization: bool = True
    memory_format_optimization: bool = True
    precision_optimization: bool = True


@dataclass
class BenchmarkConfig:
    """Benchmarking configuration."""
    warmup_runs: int = 10
    benchmark_runs: int = 100
    stability_runs: int = 5
    memory_profiling: bool = True
    latency_profiling: bool = True
    throughput_profiling: bool = True
    statistical_analysis: bool = True


class InferenceProfiler:
    """Advanced inference profiling and monitoring."""
    
    def __init__(self, config: BenchmarkConfig, logger: LoggerMixin):
        self.config = config
        self.logger = logger
        self.profiling_data: List[InferenceStats] = []
        self.latency_history: deque = deque(maxlen=1000)
        self.throughput_history: deque = deque(maxlen=1000)
        self.memory_history: deque = deque(maxlen=1000)
        self._lock = threading.Lock()
    
    def profile_inference(self, model: nn.Module, input_tensor: torch.Tensor, 
                         operation_name: str = "inference") -> InferenceStats:
        """Profile inference performance with comprehensive metrics."""
        self.logger.log_info(f"Profiling {operation_name} inference...")
        
        model.eval()
        device = str(input_tensor.device)
        batch_size = input_tensor.shape[0] if input_tensor.dim() > 0 else 1
        input_shape = list(input_tensor.shape)
        
        # Warmup runs
        self.logger.log_debug(f"Running {self.config.warmup_runs} warmup iterations...")
        with torch.no_grad():
            for _ in range(self.config.warmup_runs):
                _ = model(input_tensor)
        
        # Synchronize if using CUDA
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        # Memory profiling setup
        memory_peak = None
        memory_allocated = None
        
        if self.config.memory_profiling and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.reset_accumulated_memory_stats()
        
        # Benchmark runs
        self.logger.log_debug(f"Running {self.config.benchmark_runs} benchmark iterations...")
        start_time = time.time()
        
        latencies = []
        with torch.no_grad():
            for i in range(self.config.benchmark_runs):
                iter_start = time.time()
                _ = model(input_tensor)
                iter_end = time.time()
                
                if self.config.latency_profiling:
                    latencies.append((iter_end - iter_start) * 1000)  # Convert to ms
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        end_time = time.time()
        
        # Calculate metrics
        total_time = end_time - start_time
        avg_time = total_time / self.config.benchmark_runs
        runs_per_second = self.config.benchmark_runs / total_time
        
        # Memory metrics
        if self.config.memory_profiling and torch.cuda.is_available():
            memory_peak = torch.cuda.max_memory_allocated() / (1024**3)
            memory_allocated = torch.cuda.memory_allocated() / (1024**3)
        
        # Latency statistics
        latency_p50 = latency_p95 = latency_p99 = None
        if latencies and self.config.statistical_analysis:
            latencies.sort()
            n = len(latencies)
            latency_p50 = latencies[int(n * 0.5)]
            latency_p95 = latencies[int(n * 0.95)]
            latency_p99 = latencies[int(n * 0.99)]
        
        # Throughput calculation
        throughput_samples_per_second = None
        if self.config.throughput_profiling:
            total_samples = self.config.benchmark_runs * batch_size
            throughput_samples_per_second = total_samples / total_time
        
        # Create stats object
        stats = InferenceStats(
            timestamp=time.time(),
            operation_name=operation_name,
            batch_size=batch_size,
            input_shape=input_shape,
            device=device,
            total_time_seconds=total_time,
            average_time_seconds=avg_time,
            runs_per_second=runs_per_second,
            memory_peak_gb=memory_peak,
            memory_allocated_gb=memory_allocated,
            throughput_samples_per_second=throughput_samples_per_second,
            latency_p50_ms=latency_p50,
            latency_p95_ms=latency_p95,
            latency_p99_ms=latency_p99
        )
        
        # Store profiling data
        with self._lock:
            self.profiling_data.append(stats)
            if latencies:
                self.latency_history.extend(latencies)
            if throughput_samples_per_second:
                self.throughput_history.append(throughput_samples_per_second)
            if memory_peak:
                self.memory_history.append(memory_peak)
        
        self.logger.log_info(f"Inference profiling completed: {avg_time:.4f}s per run, {runs_per_second:.2f} runs/sec")
        return stats
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get comprehensive performance summary."""
        if not self.profiling_data:
            return {'error': 'No profiling data available'}
        
        # Calculate aggregate statistics
        total_runs = sum(stats.runs_per_second for stats in self.profiling_data)
        avg_latency = statistics.mean([stats.average_time_seconds for stats in self.profiling_data])
        avg_throughput = statistics.mean([stats.runs_per_second for stats in self.profiling_data])
        
        summary = {
            'total_profiling_sessions': len(self.profiling_data),
            'average_latency_seconds': avg_latency,
            'average_throughput_rps': avg_throughput,
            'total_inference_runs': sum(stats.batch_size * self.config.benchmark_runs for stats in self.profiling_data)
        }
        
        # Latency statistics
        if self.latency_history:
            summary['latency_stats'] = {
                'min_ms': min(self.latency_history),
                'max_ms': max(self.latency_history),
                'mean_ms': statistics.mean(self.latency_history),
                'median_ms': statistics.median(self.latency_history),
                'std_ms': statistics.stdev(self.latency_history) if len(self.latency_history) > 1 else 0
            }
        
        # Throughput statistics
        if self.throughput_history:
            summary['throughput_stats'] = {
                'min_rps': min(self.throughput_history),
                'max_rps': max(self.throughput_history),
                'mean_rps': statistics.mean(self.throughput_history),
                'median_rps': statistics.median(self.throughput_history),
                'std_rps': statistics.stdev(self.throughput_history) if len(self.throughput_history) > 1 else 0
            }
        
        # Memory statistics
        if self.memory_history:
            summary['memory_stats'] = {
                'min_gb': min(self.memory_history),
                'max_gb': max(self.memory_history),
                'mean_gb': statistics.mean(self.memory_history),
                'median_gb': statistics.median(self.memory_history),
                'std_gb': statistics.stdev(self.memory_history) if len(self.memory_history) > 1 else 0
            }
        
        return summary


class InferenceOptimizer(LoggerMixin):
    """Production-ready inference optimizer with advanced features."""
    
    def __init__(self, config: Optional[OptimizationConfig] = None, 
                 benchmark_config: Optional[BenchmarkConfig] = None):
        super().__init__()
        self.config = config or OptimizationConfig()
        self.benchmark_config = benchmark_config or BenchmarkConfig()
        self.profiler = InferenceProfiler(self.benchmark_config, self)
        self.optimization_history: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        
        # Performance tracking
        self.baseline_performance: Optional[InferenceStats] = None
        self.optimization_callbacks: List[Callable[[InferenceStats], None]] = []
    
    def add_optimization_callback(self, callback: Callable[[InferenceStats], None]):
        """Add callback for optimization events."""
        self.optimization_callbacks.append(callback)
    
    def _trigger_optimization_callbacks(self, stats: InferenceStats):
        """Trigger optimization callbacks."""
        for callback in self.optimization_callbacks:
            try:
                callback(stats)
            except Exception as e:
                self.log_error(f"Optimization callback error: {e}")
    
    @contextmanager
    def optimization_context(self, operation_name: str = "optimization"):
        """Context manager for optimization operations."""
        start_time = time.time()
        self.log_debug(f"Starting {operation_name}...")
        
        try:
            yield
        finally:
            end_time = time.time()
            duration = end_time - start_time
            self.log_debug(f"Completed {operation_name} in {duration:.3f}s")
            
            # Record optimization
            with self._lock:
                self.optimization_history.append({
                    'operation': operation_name,
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration_seconds': duration
                })
    
    def optimize_batch_processing(self, model: nn.Module, 
                                 optimal_batch_size: Optional[int] = None) -> nn.Module:
        """Optimize model for batch processing with automatic batch size detection."""
        self.log_info("Optimizing batch processing...")
        
        with self.optimization_context("batch_processing_optimization"):
            try:
                # Set to eval mode
                model.eval()
                
                # Disable training-specific features
                for module in model.modules():
                    if isinstance(module, (nn.Dropout, nn.BatchNorm2d, nn.BatchNorm1d)):
                        module.eval()
                
                # Optimize for batch processing
                if self.config.batch_size_optimization:
                    self._optimize_batch_size_handling(model, optimal_batch_size)
                
                # Enable batch-optimized operations
                if torch.cuda.is_available():
                    torch.backends.cudnn.benchmark = self.config.enable_cudnn_benchmark
                    torch.backends.cudnn.deterministic = self.config.enable_deterministic
                
                self.log_info("Batch processing optimization completed")
                return model
                
            except Exception as e:
                self.log_error(f"Batch processing optimization failed: {e}")
                return model
    
    def _optimize_batch_size_handling(self, model: nn.Module, optimal_batch_size: Optional[int]):
        """Optimize batch size handling for the model."""
        try:
            # Set optimal batch size if provided
            if optimal_batch_size and hasattr(model, 'config'):
                if hasattr(model.config, 'batch_size'):
                    model.config.batch_size = optimal_batch_size
                    self.log_info(f"Set optimal batch size to {optimal_batch_size}")
            
            # Optimize batch normalization layers
            for name, module in model.named_modules():
                if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    # Ensure batch norm is in eval mode for inference
                    module.eval()
                    # Disable running stats updates
                    module.track_running_stats = False
                    self.log_debug(f"Optimized batch norm layer: {name}")
            
        except Exception as e:
            self.log_error(f"Batch size optimization failed: {e}")
    
    def enable_fast_math(self, model: nn.Module) -> nn.Module:
        """Enable fast math operations with comprehensive optimization."""
        self.log_info("Enabling fast math operations...")
        
        with self.optimization_context("fast_math_optimization"):
            try:
                if not self.config.enable_fast_math:
                    self.log_info("Fast math optimization disabled in config")
                    return model
                
                # Enable fast math operations
                if torch.cuda.is_available():
                    # Enable TF32 for better performance on Ampere GPUs
                    torch.backends.cudnn.allow_tf32 = True
                    torch.backends.cuda.matmul.allow_tf32 = True
                    
                    # Enable mixed precision optimizations
                    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
                    
                    # Enable tensor core optimizations
                    if self.config.enable_tensor_cores:
                        torch.backends.cudnn.allow_tf32 = True
                        torch.backends.cuda.matmul.allow_tf32 = True
                    
                    self.log_info("CUDA fast math operations enabled")
                
                # Enable CPU optimizations
                torch.backends.mkldnn.enabled = True
                
                self.log_info("Fast math operations enabled successfully")
                return model
                
            except Exception as e:
                self.log_error(f"Fast math optimization failed: {e}")
                return model
    
    def optimize_attention_computation(self, model: nn.Module) -> nn.Module:
        """Optimize attention computation with advanced techniques."""
        self.log_info("Optimizing attention computation...")
        
        with self.optimization_context("attention_optimization"):
            try:
                if not self.config.enable_attention_optimization:
                    self.log_info("Attention optimization disabled in config")
                    return model
                
                # Enable optimized attention backends
                if torch.cuda.is_available():
                    attention_optimizations = []
                    
                    # Try different attention optimizations
                    try:
                        torch.backends.cuda.enable_flash_sdp(True)
                        attention_optimizations.append("flash_attention")
                    except Exception as e:
                        self.log_debug(f"Flash attention not available: {e}")
                    
                    try:
                        torch.backends.cuda.enable_mem_efficient_sdp(True)
                        attention_optimizations.append("memory_efficient_attention")
                    except Exception as e:
                        self.log_debug(f"Memory efficient attention not available: {e}")
                    
                    try:
                        torch.backends.cuda.enable_math_sdp(True)
                        attention_optimizations.append("math_attention")
                    except Exception as e:
                        self.log_debug(f"Math attention not available: {e}")
                    
                    if attention_optimizations:
                        self.log_info(f"Enabled attention optimizations: {', '.join(attention_optimizations)}")
                    else:
                        self.log_warning("No attention optimizations could be enabled")
                
                # Optimize attention modules
                attention_modules = 0
                for name, module in model.named_modules():
                    if 'attention' in name.lower() or 'attn' in name.lower():
                        # Set attention to eval mode
                        module.eval()
                        
                        # Disable dropout in attention
                        for submodule in module.modules():
                            if isinstance(submodule, nn.Dropout):
                                submodule.eval()
                        
                        # Optimize attention weights if possible
                        if hasattr(module, 'in_proj_weight'):
                            # Ensure attention weights are contiguous
                            if not module.in_proj_weight.is_contiguous():
                                module.in_proj_weight.data = module.in_proj_weight.data.contiguous()
                        
                        attention_modules += 1
                
                self.log_info(f"Optimized {attention_modules} attention modules")
                return model
                
            except Exception as e:
                self.log_error(f"Attention computation optimization failed: {e}")
                return model
    
    def disable_training_features(self, model: nn.Module) -> nn.Module:
        """Disable training-specific features for inference optimization."""
        self.log_info("Disabling training features...")
        
        with self.optimization_context("training_features_disable"):
            try:
                # Set to eval mode
                model.eval()
                
                # Disable gradient computation
                for param in model.parameters():
                    param.requires_grad = False
                
                # Disable dropout
                for module in model.modules():
                    if isinstance(module, nn.Dropout):
                        module.eval()
                        # Set dropout rate to 0 for inference
                        module.p = 0.0
                
                # Disable batch norm updates
                for module in model.modules():
                    if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                        module.eval()
                        module.track_running_stats = False
                
                # Disable layer normalization training
                for module in model.modules():
                    if isinstance(module, nn.LayerNorm):
                        module.eval()
                
                self.log_info("Training features disabled successfully")
                return model
                
            except Exception as e:
                self.log_error(f"Failed to disable training features: {e}")
                return model
    
    def optimize_convolution_operations(self, model: nn.Module) -> nn.Module:
        """Optimize convolution operations with advanced techniques."""
        self.log_info("Optimizing convolution operations...")
        
        with self.optimization_context("convolution_optimization"):
            try:
                if not self.config.enable_convolution_optimization:
                    self.log_info("Convolution optimization disabled in config")
                    return model
                
                # Enable optimized convolution algorithms
                if torch.cuda.is_available():
                    torch.backends.cudnn.benchmark = self.config.enable_cudnn_benchmark
                    torch.backends.cudnn.deterministic = self.config.enable_deterministic
                    
                    # Enable tensor core optimizations
                    if self.config.enable_tensor_cores:
                        torch.backends.cudnn.allow_tf32 = True
                    
                    self.log_info("CUDA convolution optimizations enabled")
                
                # Optimize convolution layers
                conv_layers = 0
                for name, module in model.named_modules():
                    if isinstance(module, (nn.Conv2d, nn.Conv1d, nn.Conv3d)):
                        # Set optimal memory format
                        if self.config.memory_format_optimization:
                            try:
                                module.memory_format = torch.channels_last
                            except Exception:
                                pass  # Not all conv layers support channels_last
                        
                        # Ensure weights are contiguous
                        if not module.weight.is_contiguous():
                            module.weight.data = module.weight.data.contiguous()
                        
                        conv_layers += 1
                
                self.log_info(f"Optimized {conv_layers} convolution layers")
                return model
                
            except Exception as e:
                self.log_error(f"Convolution optimization failed: {e}")
                return model
    
    def enable_jit_optimizations(self, model: nn.Module) -> nn.Module:
        """Enable JIT optimizations with comprehensive support."""
        self.log_info("Enabling JIT optimizations...")
        
        with self.optimization_context("jit_optimization"):
            try:
                if not self.config.enable_jit_optimization:
                    self.log_info("JIT optimization disabled in config")
                    return model
                
                # Enable JIT optimizations
                torch.jit.set_fusion_strategy([('DYNAMIC', 20)])
                
                # Enable graph optimization
                torch.jit.set_graph_executor_optimize(True)
                
                self.log_info("JIT optimizations enabled successfully")
                return model
                
            except Exception as e:
                self.log_error(f"JIT optimization failed: {e}")
                return model
    
    def optimize_memory_access(self, model: nn.Module) -> nn.Module:
        """Optimize memory access patterns for better cache performance."""
        self.log_info("Optimizing memory access patterns...")
        
        with self.optimization_context("memory_access_optimization"):
            try:
                if not self.config.enable_memory_optimization:
                    self.log_info("Memory optimization disabled in config")
                    return model
                
                # Ensure contiguous memory layout
                for param in model.parameters():
                    if not param.is_contiguous():
                        param.data = param.data.contiguous()
                
                # Optimize buffer layout
                for buffer in model.buffers():
                    if not buffer.is_contiguous():
                        buffer.data = buffer.data.contiguous()
                
                # Optimize memory format for convolutions
                if self.config.memory_format_optimization:
                    for module in model.modules():
                        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                            try:
                                module.memory_format = torch.channels_last
                            except Exception:
                                pass  # Not all layers support channels_last
                
                self.log_info("Memory access patterns optimized successfully")
                return model
                
            except Exception as e:
                self.log_error(f"Memory access optimization failed: {e}")
                return model
    
    def optimize_precision(self, model: nn.Module, target_dtype: torch.dtype = torch.float16) -> nn.Module:
        """Optimize model precision for inference."""
        self.log_info(f"Optimizing precision to {target_dtype}...")
        
        with self.optimization_context("precision_optimization"):
            try:
                if not self.config.precision_optimization:
                    self.log_info("Precision optimization disabled in config")
                    return model
                
                # Convert model to target precision
                model = model.to(target_dtype)
                
                # Verify conversion
                param_dtypes = set(p.dtype for p in model.parameters())
                if len(param_dtypes) == 1 and target_dtype in param_dtypes:
                    self.log_info(f"Successfully converted to {target_dtype}")
                else:
                    self.log_warning(f"Mixed precision detected: {param_dtypes}")
                
                return model
                
            except Exception as e:
                self.log_error(f"Precision optimization failed: {e}")
                return model
    
    def benchmark_inference_speed(self, model: nn.Module, 
                                 input_tensor: torch.Tensor,
                                 operation_name: str = "inference") -> InferenceStats:
        """Benchmark inference speed with comprehensive metrics."""
        return self.profiler.profile_inference(model, input_tensor, operation_name)
    
    def compare_optimization_performance(self, original_model: nn.Module, 
                                       optimized_model: nn.Module,
                                       input_tensor: torch.Tensor) -> Dict[str, Any]:
        """Compare performance between original and optimized models."""
        self.log_info("Comparing optimization performance...")
        
        try:
            # Benchmark original model
            original_stats = self.benchmark_inference_speed(original_model, input_tensor, "original")
            
            # Benchmark optimized model
            optimized_stats = self.benchmark_inference_speed(optimized_model, input_tensor, "optimized")
            
            # Calculate improvements
            speedup = original_stats.average_time_seconds / optimized_stats.average_time_seconds
            throughput_improvement = optimized_stats.runs_per_second / original_stats.runs_per_second
            
            comparison = {
                'original_stats': {
                    'average_time_seconds': original_stats.average_time_seconds,
                    'runs_per_second': original_stats.runs_per_second,
                    'memory_peak_gb': original_stats.memory_peak_gb
                },
                'optimized_stats': {
                    'average_time_seconds': optimized_stats.average_time_seconds,
                    'runs_per_second': optimized_stats.runs_per_second,
                    'memory_peak_gb': optimized_stats.memory_peak_gb
                },
                'improvements': {
                    'speedup_factor': speedup,
                    'throughput_improvement': throughput_improvement,
                    'latency_reduction_percent': (1 - optimized_stats.average_time_seconds / original_stats.average_time_seconds) * 100
                }
            }
            
            # Memory improvement
            if original_stats.memory_peak_gb and optimized_stats.memory_peak_gb:
                memory_reduction = (original_stats.memory_peak_gb - optimized_stats.memory_peak_gb) / original_stats.memory_peak_gb * 100
                comparison['improvements']['memory_reduction_percent'] = memory_reduction
            
            self.log_info(f"Optimization comparison: {speedup:.2f}x speedup, {throughput_improvement:.2f}x throughput improvement")
            return comparison
            
        except Exception as e:
            self.log_error(f"Performance comparison failed: {e}")
            return {'error': str(e)}
    
    def get_optimization_status(self, model: nn.Module) -> Dict[str, Any]:
        """Get current optimization status of the model."""
        status = {
            'is_eval_mode': not model.training,
            'gradients_enabled': any(p.requires_grad for p in model.parameters()),
            'dropout_enabled': any(isinstance(m, nn.Dropout) and m.training for m in model.modules()),
            'batch_norm_tracking': any(isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)) and m.track_running_stats for m in model.modules()),
            'parameter_dtypes': list(set(p.dtype for p in model.parameters())),
            'cuda_optimizations': {},
            'attention_optimizations': {}
        }
        
        try:
            # CUDA optimizations
            if torch.cuda.is_available():
                status['cuda_optimizations'] = {
                    'cudnn_benchmark': torch.backends.cudnn.benchmark,
                    'cudnn_deterministic': torch.backends.cudnn.deterministic,
                    'allow_tf32': torch.backends.cudnn.allow_tf32,
                    'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32
                }
            
            # Attention optimizations
            try:
                status['attention_optimizations'] = {
                    'flash_attention': torch.backends.cuda.flash_sdp_enabled(),
                    'memory_efficient_attention': torch.backends.cuda.mem_efficient_sdp_enabled(),
                    'math_attention': torch.backends.cuda.math_sdp_enabled()
                }
            except Exception as e:
                self.log_debug(f"Could not get attention optimization status: {e}")
        
        except Exception as e:
            self.log_error(f"Error getting optimization status: {e}")
        
        return status
    
    def apply_all_optimizations(self, model: nn.Module, 
                               optimal_batch_size: Optional[int] = None,
                               target_dtype: Optional[torch.dtype] = None) -> nn.Module:
        """Apply all inference optimizations in optimal order."""
        self.log_info("Applying all inference optimizations...")
        
        try:
            # Apply optimizations in optimal order
            model = self.disable_training_features(model)
            model = self.optimize_batch_processing(model, optimal_batch_size)
            model = self.enable_fast_math(model)
            model = self.optimize_attention_computation(model)
            model = self.optimize_convolution_operations(model)
            model = self.optimize_memory_access(model)
            model = self.enable_jit_optimizations(model)
            
            # Apply precision optimization if specified
            if target_dtype:
                model = self.optimize_precision(model, target_dtype)
            
            self.log_info("All inference optimizations applied successfully")
            return model
            
        except Exception as e:
            self.log_error(f"Failed to apply all optimizations: {e}")
            return model
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get comprehensive performance summary."""
        return self.profiler.get_performance_summary()
    
    def get_optimization_history(self) -> List[Dict[str, Any]]:
        """Get optimization history."""
        with self._lock:
            return self.optimization_history.copy()
    
    def reset_performance_tracking(self):
        """Reset performance tracking data."""
        self.profiler.profiling_data.clear()
        self.profiler.latency_history.clear()
        self.profiler.throughput_history.clear()
        self.profiler.memory_history.clear()
        self.baseline_performance = None
        self.log_info("Performance tracking reset")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        pass