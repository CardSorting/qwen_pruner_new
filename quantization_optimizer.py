"""
Production-ready quantization optimizer for Qwen-Image models.
Advanced quantization with comprehensive monitoring and optimization.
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
from collections import deque, Counter
from logger import LoggerMixin


@dataclass
class QuantizationStats:
    """Quantization statistics container."""
    timestamp: float
    quantization_type: str
    model_name: str
    quantization_time_seconds: float
    original_size_mb: float
    quantized_size_mb: float
    compression_ratio: float
    memory_savings_percent: float
    parameter_count: int
    original_dtype: str
    quantized_dtype: str
    device: str
    quantization_success: bool = True
    error_message: Optional[str] = None
    quality_metrics: Optional[Dict[str, float]] = None


@dataclass
class QuantizationConfig:
    """Quantization configuration."""
    enable_dynamic_quantization: bool = True
    enable_static_quantization: bool = False
    enable_mixed_precision: bool = True
    enable_bfloat16: bool = False
    enable_int8_quantization: bool = True
    enable_int4_quantization: bool = False
    enable_quantization_aware_training: bool = False
    preserve_original_model: bool = True
    save_quantized_model: bool = True
    calibration_samples: int = 100
    calibration_batch_size: int = 1
    quantization_scheme: str = "symmetric"  # symmetric, asymmetric
    observer_type: str = "minmax"  # minmax, histogram, moving_average


@dataclass
class QualityConfig:
    """Quality assessment configuration."""
    enable_quality_assessment: bool = True
    quality_metrics: List[str] = field(default_factory=lambda: ["mse", "cosine_similarity", "kl_divergence"])
    assessment_samples: int = 50
    assessment_batch_size: int = 1
    quality_threshold: float = 0.95
    enable_quality_monitoring: bool = True


class QuantizationProfiler:
    """Advanced quantization profiling and monitoring."""
    
    def __init__(self, config: QualityConfig, logger: LoggerMixin):
        self.config = config
        self.logger = logger
        self.quantization_history: List[QuantizationStats] = []
        self.quality_history: deque = deque(maxlen=1000)
        self.compression_history: deque = deque(maxlen=1000)
        self._lock = threading.Lock()
    
    def profile_quantization(self, model: nn.Module, quantization_type: str, 
                           quantization_time: float, original_model: Optional[nn.Module] = None) -> QuantizationStats:
        """Profile quantization process with comprehensive metrics."""
        try:
            # Calculate model sizes and parameters
            original_size = self._calculate_model_size(model)
            parameter_count = sum(p.numel() for p in model.parameters())
            
            # Get model metadata
            model_name = type(model).__name__
            device = str(next(model.parameters()).device)
            
            # Get parameter dtypes
            param_dtypes = [p.dtype for p in model.parameters()]
            original_dtype = str(param_dtypes[0]) if param_dtypes else "unknown"
            quantized_dtype = str(param_dtypes[0]) if param_dtypes else "unknown"
            
            # Calculate compression ratio
            compression_ratio = 1.0
            memory_savings_percent = 0.0
            
            if original_model is not None:
                original_size = self._calculate_model_size(original_model)
                compression_ratio = original_size / original_size if original_size > 0 else 1.0
                memory_savings_percent = (1 - compression_ratio) * 100
            
            # Quality assessment
            quality_metrics = None
            if self.config.enable_quality_assessment and original_model is not None:
                quality_metrics = self._assess_quantization_quality(original_model, model)
            
            stats = QuantizationStats(
                timestamp=time.time(),
                quantization_type=quantization_type,
                model_name=model_name,
                quantization_time_seconds=quantization_time,
                original_size_mb=original_size,
                quantized_size_mb=original_size,
                compression_ratio=compression_ratio,
                memory_savings_percent=memory_savings_percent,
                parameter_count=parameter_count,
                original_dtype=original_dtype,
                quantized_dtype=quantized_dtype,
                device=device,
                quality_metrics=quality_metrics
            )
            
            # Store quantization data
            with self._lock:
                self.quantization_history.append(stats)
                if quality_metrics:
                    self.quality_history.append(quality_metrics)
                self.compression_history.append(compression_ratio)
            
            self.logger.log_info(f"Quantization profiled: {quantization_time:.3f}s, {compression_ratio:.2f}x compression")
            return stats
            
        except Exception as e:
            self.logger.log_error(f"Quantization profiling failed: {e}")
            return QuantizationStats(
                timestamp=time.time(),
                quantization_type=quantization_type,
                model_name="unknown",
                quantization_time_seconds=quantization_time,
                original_size_mb=0,
                quantized_size_mb=0,
                compression_ratio=1.0,
                memory_savings_percent=0.0,
                parameter_count=0,
                original_dtype="unknown",
                quantized_dtype="unknown",
                device="unknown",
                quantization_success=False,
                error_message=str(e)
            )
    
    def _calculate_model_size(self, model: nn.Module) -> float:
        """Calculate model size in MB."""
        try:
            total_params = sum(p.numel() for p in model.parameters())
            if total_params == 0:
                return 0.0
            
            # Get parameter dtypes
            param_dtypes = [p.dtype for p in model.parameters()]
            dtype_counts = Counter(param_dtypes)
            most_common_dtype = dtype_counts.most_common(1)[0][0]
            
            # Calculate bytes per parameter
            dtype_sizes = {
                torch.float32: 4,
                torch.float16: 2,
                torch.bfloat16: 2,
                torch.int8: 1,
                torch.qint8: 1,
                torch.quint8: 1,
                torch.int4: 0.5
            }
            
            bytes_per_param = dtype_sizes.get(most_common_dtype, 4)
            size_bytes = total_params * bytes_per_param
            return size_bytes / (1024 * 1024)  # Convert to MB
        except Exception:
            return 0.0
    
    def _assess_quantization_quality(self, original_model: nn.Module, quantized_model: nn.Module) -> Dict[str, float]:
        """Assess quantization quality with multiple metrics."""
        try:
            if not self.config.enable_quality_assessment:
                return {}
            
            quality_metrics = {}
            
            # Create dummy input for assessment
            device = next(original_model.parameters()).device
            dummy_input = torch.randn(self.config.assessment_batch_size, 3, 224, 224).to(device)
            
            with torch.no_grad():
                # Get outputs from both models
                original_output = original_model(dummy_input)
                quantized_output = quantized_model(dummy_input)
                
                # Ensure outputs are on the same device and have the same shape
                if original_output.device != quantized_output.device:
                    quantized_output = quantized_output.to(original_output.device)
                
                # Flatten outputs for comparison
                orig_flat = original_output.flatten()
                quant_flat = quantized_output.flatten()
                
                # Calculate quality metrics
                if "mse" in self.config.quality_metrics:
                    mse = torch.mean((orig_flat - quant_flat) ** 2).item()
                    quality_metrics["mse"] = mse
                
                if "cosine_similarity" in self.config.quality_metrics:
                    cosine_sim = torch.nn.functional.cosine_similarity(
                        orig_flat.unsqueeze(0), quant_flat.unsqueeze(0)
                    ).item()
                    quality_metrics["cosine_similarity"] = cosine_sim
                
                if "kl_divergence" in self.config.quality_metrics:
                    # Convert to probabilities for KL divergence
                    orig_probs = torch.softmax(orig_flat, dim=0)
                    quant_probs = torch.softmax(quant_flat, dim=0)
                    kl_div = torch.nn.functional.kl_div(
                        quant_probs.log(), orig_probs, reduction='batchmean'
                    ).item()
                    quality_metrics["kl_divergence"] = kl_div
                
                # Calculate relative error
                relative_error = torch.mean(torch.abs(orig_flat - quant_flat) / (torch.abs(orig_flat) + 1e-8)).item()
                quality_metrics["relative_error"] = relative_error
            
            return quality_metrics
            
        except Exception as e:
            self.logger.log_error(f"Quality assessment failed: {e}")
            return {}
    
    def get_quantization_summary(self) -> Dict[str, Any]:
        """Get comprehensive quantization summary."""
        if not self.quantization_history:
            return {'error': 'No quantization history available'}
        
        successful_quantizations = [stats for stats in self.quantization_history if stats.quantization_success]
        
        if not successful_quantizations:
            return {'error': 'No successful quantizations found'}
        
        summary = {
            'total_quantizations': len(self.quantization_history),
            'successful_quantizations': len(successful_quantizations),
            'success_rate': len(successful_quantizations) / len(self.quantization_history),
            'average_quantization_time': statistics.mean([s.quantization_time_seconds for s in successful_quantizations]),
            'average_compression_ratio': statistics.mean([s.compression_ratio for s in successful_quantizations]),
            'average_memory_savings': statistics.mean([s.memory_savings_percent for s in successful_quantizations]),
            'quantization_types': list(set(s.quantization_type for s in successful_quantizations))
        }
        
        # Performance statistics
        if successful_quantizations:
            quantization_times = [s.quantization_time_seconds for s in successful_quantizations]
            compression_ratios = [s.compression_ratio for s in successful_quantizations]
            memory_savings = [s.memory_savings_percent for s in successful_quantizations]
            
            summary['quantization_time_stats'] = {
                'min_seconds': min(quantization_times),
                'max_seconds': max(quantization_times),
                'mean_seconds': statistics.mean(quantization_times),
                'median_seconds': statistics.median(quantization_times),
                'std_seconds': statistics.stdev(quantization_times) if len(quantization_times) > 1 else 0
            }
            
            summary['compression_stats'] = {
                'min_ratio': min(compression_ratios),
                'max_ratio': max(compression_ratios),
                'mean_ratio': statistics.mean(compression_ratios),
                'median_ratio': statistics.median(compression_ratios),
                'std_ratio': statistics.stdev(compression_ratios) if len(compression_ratios) > 1 else 0
            }
            
            summary['memory_savings_stats'] = {
                'min_percent': min(memory_savings),
                'max_percent': max(memory_savings),
                'mean_percent': statistics.mean(memory_savings),
                'median_percent': statistics.median(memory_savings),
                'std_percent': statistics.stdev(memory_savings) if len(memory_savings) > 1 else 0
            }
        
        # Quality statistics
        if self.quality_history:
            quality_metrics = {}
            for metric_name in self.config.quality_metrics:
                metric_values = [q.get(metric_name, 0) for q in self.quality_history if metric_name in q]
                if metric_values:
                    quality_metrics[metric_name] = {
                        'min': min(metric_values),
                        'max': max(metric_values),
                        'mean': statistics.mean(metric_values),
                        'median': statistics.median(metric_values),
                        'std': statistics.stdev(metric_values) if len(metric_values) > 1 else 0
                    }
            summary['quality_stats'] = quality_metrics
        
        return summary


class QuantizationOptimizer(LoggerMixin):
    """Production-ready quantization optimizer with advanced features."""
    
    def __init__(self, config: Optional[QuantizationConfig] = None, 
                 quality_config: Optional[QualityConfig] = None):
        super().__init__()
        self.config = config or QuantizationConfig()
        self.quality_config = quality_config or QualityConfig()
        self.profiler = QuantizationProfiler(self.quality_config, self)
        self.quantization_history: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        
        # Performance tracking
        self.baseline_performance: Optional[Dict[str, Any]] = None
        self.quantization_callbacks: List[Callable[[QuantizationStats], None]] = []
    
    def add_quantization_callback(self, callback: Callable[[QuantizationStats], None]):
        """Add callback for quantization events."""
        self.quantization_callbacks.append(callback)
    
    def _trigger_quantization_callbacks(self, stats: QuantizationStats):
        """Trigger quantization callbacks."""
        for callback in self.quantization_callbacks:
            try:
                callback(stats)
            except Exception as e:
                self.log_error(f"Quantization callback error: {e}")
    
    @contextmanager
    def quantization_context(self, operation_name: str = "quantization"):
        """Context manager for quantization operations."""
        start_time = time.time()
        self.log_debug(f"Starting {operation_name}...")
        
        try:
            yield
        finally:
            end_time = time.time()
            duration = end_time - start_time
            self.log_debug(f"Completed {operation_name} in {duration:.3f}s")
            
            # Record quantization
            with self._lock:
                self.quantization_history.append({
                    'operation': operation_name,
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration_seconds': duration
                })
    
    def apply_dynamic_quantization(self, model: nn.Module, 
                                 target_modules: Optional[List[type]] = None) -> nn.Module:
        """Apply PyTorch's dynamic quantization with advanced configuration."""
        self.log_info("Applying dynamic quantization...")
        
        with self.quantization_context("dynamic_quantization"):
            start_time = time.time()
            original_model = model
            
            try:
                if not self.config.enable_dynamic_quantization:
                    self.log_info("Dynamic quantization disabled in config")
                    return model
                
                # Default target modules
                if target_modules is None:
                    target_modules = [nn.Linear, nn.Conv2d, nn.Conv1d]
                
                # Apply dynamic quantization
                quantized_model = torch.quantization.quantize_dynamic(
                    model, 
                    target_modules, 
                    dtype=torch.qint8
                )
                
                # Profile quantization
                quantization_time = time.time() - start_time
                stats = self.profiler.profile_quantization(
                    quantized_model, "dynamic", quantization_time, original_model
                )
                self._trigger_quantization_callbacks(stats)
                
                self.log_info("Dynamic quantization applied successfully")
                return quantized_model
                
            except Exception as e:
                self.log_error(f"Dynamic quantization failed: {e}")
                quantization_time = time.time() - start_time
                stats = self.profiler.profile_quantization(
                    model, "dynamic", quantization_time, original_model
                )
                stats.quantization_success = False
                stats.error_message = str(e)
                self._trigger_quantization_callbacks(stats)
                return model
    
    def apply_static_quantization(self, model: nn.Module, 
                                calibration_data: Optional[torch.Tensor] = None,
                                calibration_dataloader: Optional[Any] = None) -> nn.Module:
        """Apply PyTorch's static quantization with comprehensive calibration."""
        self.log_info("Applying static quantization...")
        
        with self.quantization_context("static_quantization"):
            start_time = time.time()
            original_model = model
            
            try:
                if not self.config.enable_static_quantization:
                    self.log_info("Static quantization disabled in config")
                    return model
                
                # Set quantization configuration
                model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
                
                # Prepare model for quantization
                prepared_model = torch.quantization.prepare(model)
                
                # Calibrate model
                if calibration_data is not None:
                    self._calibrate_model(prepared_model, calibration_data)
                elif calibration_dataloader is not None:
                    self._calibrate_model_with_dataloader(prepared_model, calibration_dataloader)
                else:
                    self.log_warning("No calibration data provided, using random calibration")
                    self._calibrate_model_random(prepared_model)
                
                # Convert to quantized model
                quantized_model = torch.quantization.convert(prepared_model)
                
                # Profile quantization
                quantization_time = time.time() - start_time
                stats = self.profiler.profile_quantization(
                    quantized_model, "static", quantization_time, original_model
                )
                self._trigger_quantization_callbacks(stats)
                
                self.log_info("Static quantization applied successfully")
                return quantized_model
                
            except Exception as e:
                self.log_error(f"Static quantization failed: {e}")
                quantization_time = time.time() - start_time
                stats = self.profiler.profile_quantization(
                    model, "static", quantization_time, original_model
                )
                stats.quantization_success = False
                stats.error_message = str(e)
                self._trigger_quantization_callbacks(stats)
                return model
    
    def _calibrate_model(self, model: nn.Module, calibration_data: torch.Tensor):
        """Calibrate model with provided data."""
        try:
            model.eval()
            with torch.no_grad():
                for _ in range(self.config.calibration_samples):
                    # Use calibration data
                    if calibration_data.dim() > 1:
                        # Use random samples from calibration data
                        idx = torch.randint(0, calibration_data.shape[0], (self.config.calibration_batch_size,))
                        sample = calibration_data[idx]
                    else:
                        sample = calibration_data
                    
                    _ = model(sample)
        except Exception as e:
            self.log_error(f"Model calibration failed: {e}")
    
    def _calibrate_model_with_dataloader(self, model: nn.Module, dataloader: Any):
        """Calibrate model with dataloader."""
        try:
            model.eval()
            with torch.no_grad():
                samples_processed = 0
                for batch in dataloader:
                    if samples_processed >= self.config.calibration_samples:
                        break
                    
                    if isinstance(batch, (list, tuple)):
                        input_data = batch[0]
                    else:
                        input_data = batch
                    
                    _ = model(input_data)
                    samples_processed += input_data.shape[0]
        except Exception as e:
            self.log_error(f"Model calibration with dataloader failed: {e}")
    
    def _calibrate_model_random(self, model: nn.Module):
        """Calibrate model with random data."""
        try:
            model.eval()
            device = next(model.parameters()).device
            
            with torch.no_grad():
                for _ in range(self.config.calibration_samples):
                    # Create random input based on model's expected input
                    random_input = torch.randn(self.config.calibration_batch_size, 3, 224, 224).to(device)
                    _ = model(random_input)
        except Exception as e:
            self.log_error(f"Random model calibration failed: {e}")
    
    def apply_mixed_precision(self, model: nn.Module, target_dtype: torch.dtype = torch.float16) -> nn.Module:
        """Convert model to mixed precision with comprehensive optimization."""
        self.log_info(f"Applying mixed precision ({target_dtype})...")
        
        with self.quantization_context("mixed_precision"):
            start_time = time.time()
            original_model = model
            
            try:
                if not self.config.enable_mixed_precision:
                    self.log_info("Mixed precision disabled in config")
                    return model
                
                # Convert model to target precision
                quantized_model = model.to(target_dtype)
                
                # Verify conversion
                param_dtypes = set(p.dtype for p in quantized_model.parameters())
                if len(param_dtypes) == 1 and target_dtype in param_dtypes:
                    self.log_info(f"Successfully converted to {target_dtype}")
                else:
                    self.log_warning(f"Mixed precision detected: {param_dtypes}")
                
                # Profile quantization
                quantization_time = time.time() - start_time
                stats = self.profiler.profile_quantization(
                    quantized_model, f"mixed_precision_{target_dtype}", quantization_time, original_model
                )
                self._trigger_quantization_callbacks(stats)
                
                return quantized_model
                
            except Exception as e:
                self.log_error(f"Mixed precision conversion failed: {e}")
                quantization_time = time.time() - start_time
                stats = self.profiler.profile_quantization(
                    model, f"mixed_precision_{target_dtype}", quantization_time, original_model
                )
                stats.quantization_success = False
                stats.error_message = str(e)
                self._trigger_quantization_callbacks(stats)
                return model
    
    def apply_bfloat16_precision(self, model: nn.Module) -> nn.Module:
        """Convert model to bfloat16 precision with optimization."""
        self.log_info("Applying bfloat16 precision...")
        
        with self.quantization_context("bfloat16_quantization"):
            start_time = time.time()
            original_model = model
            
            try:
                if not self.config.enable_bfloat16:
                    self.log_info("Bfloat16 precision disabled in config")
                    return model
                
                # Convert model to bfloat16
                quantized_model = model.to(torch.bfloat16)
                
                # Verify conversion
                param_dtypes = set(p.dtype for p in quantized_model.parameters())
                if torch.bfloat16 in param_dtypes:
                    self.log_info("Successfully converted to bfloat16")
                else:
                    self.log_warning(f"Bfloat16 conversion incomplete: {param_dtypes}")
                
                # Profile quantization
                quantization_time = time.time() - start_time
                stats = self.profiler.profile_quantization(
                    quantized_model, "bfloat16", quantization_time, original_model
                )
                self._trigger_quantization_callbacks(stats)
                
                return quantized_model
                
            except Exception as e:
                self.log_error(f"Bfloat16 conversion failed: {e}")
                quantization_time = time.time() - start_time
                stats = self.profiler.profile_quantization(
                    model, "bfloat16", quantization_time, original_model
                )
                stats.quantization_success = False
                stats.error_message = str(e)
                self._trigger_quantization_callbacks(stats)
                return model
    
    def apply_int8_quantization(self, model: nn.Module, 
                              calibration_data: Optional[torch.Tensor] = None) -> nn.Module:
        """Apply INT8 quantization with advanced calibration."""
        self.log_info("Applying INT8 quantization...")
        
        with self.quantization_context("int8_quantization"):
            start_time = time.time()
            original_model = model
            
            try:
                if not self.config.enable_int8_quantization:
                    self.log_info("INT8 quantization disabled in config")
                    return model
                
                # Apply INT8 quantization using static quantization
                quantized_model = self.apply_static_quantization(model, calibration_data)
                
                # Profile quantization
                quantization_time = time.time() - start_time
                stats = self.profiler.profile_quantization(
                    quantized_model, "int8", quantization_time, original_model
                )
                self._trigger_quantization_callbacks(stats)
                
                return quantized_model
                
            except Exception as e:
                self.log_error(f"INT8 quantization failed: {e}")
                quantization_time = time.time() - start_time
                stats = self.profiler.profile_quantization(
                    model, "int8", quantization_time, original_model
                )
                stats.quantization_success = False
                stats.error_message = str(e)
                self._trigger_quantization_callbacks(stats)
                return model
    
    def apply_int4_quantization(self, model: nn.Module) -> nn.Module:
        """Apply INT4 quantization (experimental)."""
        self.log_info("Applying INT4 quantization (experimental)...")
        
        with self.quantization_context("int4_quantization"):
            start_time = time.time()
            original_model = model
            
            try:
                if not self.config.enable_int4_quantization:
                    self.log_info("INT4 quantization disabled in config")
                    return model
                
                # Note: INT4 quantization is experimental and may not be fully supported
                # This is a placeholder for future implementation
                self.log_warning("INT4 quantization is experimental and may not work correctly")
                
                # For now, fall back to INT8 quantization
                quantized_model = self.apply_int8_quantization(model)
                
                # Profile quantization
                quantization_time = time.time() - start_time
                stats = self.profiler.profile_quantization(
                    quantized_model, "int4", quantization_time, original_model
                )
                self._trigger_quantization_callbacks(stats)
                
                return quantized_model
                
            except Exception as e:
                self.log_error(f"INT4 quantization failed: {e}")
                quantization_time = time.time() - start_time
                stats = self.profiler.profile_quantization(
                    model, "int4", quantization_time, original_model
                )
                stats.quantization_success = False
                stats.error_message = str(e)
                self._trigger_quantization_callbacks(stats)
                return model
    
    def get_quantization_info(self, model: nn.Module) -> Dict[str, Any]:
        """Get comprehensive quantization information."""
        info = {
            'is_quantized': False,
            'quantization_type': None,
            'parameter_dtypes': set(),
            'quantized_modules': [],
            'model_info': {
                'type': type(model).__name__,
                'device': str(next(model.parameters()).device),
                'parameter_count': sum(p.numel() for p in model.parameters()),
                'total_size_mb': 0.0
            }
        }
        
        try:
            # Check parameter dtypes
            for param in model.parameters():
                info['parameter_dtypes'].add(str(param.dtype))
            
            # Check for quantized modules
            for name, module in model.named_modules():
                if isinstance(module, (torch.quantization.QuantStub, 
                                     torch.quantization.DeQuantStub,
                                     torch.nn.quantized.Linear,
                                     torch.nn.quantized.Conv2d)):
                    info['quantized_modules'].append(name)
                    info['is_quantized'] = True
            
            # Determine quantization type
            if info['is_quantized']:
                if any('qint8' in str(dtype) for dtype in info['parameter_dtypes']):
                    info['quantization_type'] = 'int8'
                elif any('qint4' in str(dtype) for dtype in info['parameter_dtypes']):
                    info['quantization_type'] = 'int4'
                else:
                    info['quantization_type'] = 'unknown'
            
            # Calculate model size
            info['model_info']['total_size_mb'] = self.profiler._calculate_model_size(model)
            
            # Convert set to list for JSON serialization
            info['parameter_dtypes'] = list(info['parameter_dtypes'])
            
        except Exception as e:
            self.log_error(f"Error getting quantization info: {e}")
        
        return info
    
    def estimate_memory_savings(self, model: nn.Module, 
                              target_dtype: torch.dtype = torch.qint8) -> Dict[str, float]:
        """Estimate memory savings from quantization."""
        try:
            total_params = sum(p.numel() for p in model.parameters())
            
            # Get current dtype
            current_dtypes = [p.dtype for p in model.parameters()]
            if current_dtypes:
                from collections import Counter
                current_dtype = Counter(current_dtypes).most_common(1)[0][0]
            else:
                current_dtype = torch.float32
            
            # Calculate bytes per parameter
            dtype_sizes = {
                torch.float32: 4,
                torch.float16: 2,
                torch.bfloat16: 2,
                torch.qint8: 1,
                torch.quint8: 1,
                torch.int8: 1,
                torch.qint4: 0.5,
                torch.int4: 0.5
            }
            
            current_bytes_per_param = dtype_sizes.get(current_dtype, 4)
            target_bytes_per_param = dtype_sizes.get(target_dtype, 1)
            
            # Calculate memory usage
            original_memory = total_params * current_bytes_per_param
            quantized_memory = total_params * target_bytes_per_param
            
            savings = {
                'original_memory_bytes': original_memory,
                'quantized_memory_bytes': quantized_memory,
                'memory_savings_bytes': original_memory - quantized_memory,
                'memory_savings_percent': ((original_memory - quantized_memory) / original_memory) * 100,
                'compression_ratio': original_memory / quantized_memory,
                'current_dtype': str(current_dtype),
                'target_dtype': str(target_dtype)
            }
            
            return savings
            
        except Exception as e:
            self.log_error(f"Error estimating memory savings: {e}")
            return {
                'original_memory_bytes': 0,
                'quantized_memory_bytes': 0,
                'memory_savings_bytes': 0,
                'memory_savings_percent': 0,
                'compression_ratio': 1,
                'current_dtype': 'unknown',
                'target_dtype': str(target_dtype)
            }
    
    def compare_quantization_performance(self, original_model: nn.Module, 
                                       quantized_model: nn.Module,
                                       input_tensor: torch.Tensor) -> Dict[str, Any]:
        """Compare performance between original and quantized models."""
        self.log_info("Comparing quantization performance...")
        
        try:
            # Get model information
            original_info = self.get_quantization_info(original_model)
            quantized_info = self.get_quantization_info(quantized_model)
            
            # Calculate memory savings
            memory_savings = self.estimate_memory_savings(original_model)
            
            # Quality assessment
            quality_metrics = None
            if self.quality_config.enable_quality_assessment:
                quality_metrics = self.profiler._assess_quantization_quality(original_model, quantized_model)
            
            comparison = {
                'original_model': original_info,
                'quantized_model': quantized_info,
                'memory_savings': memory_savings,
                'quality_metrics': quality_metrics,
                'improvements': {
                    'memory_reduction_percent': memory_savings['memory_savings_percent'],
                    'compression_ratio': memory_savings['compression_ratio']
                }
            }
            
            # Quality assessment results
            if quality_metrics:
                if 'cosine_similarity' in quality_metrics:
                    comparison['improvements']['quality_score'] = quality_metrics['cosine_similarity']
                if 'mse' in quality_metrics:
                    comparison['improvements']['mse'] = quality_metrics['mse']
            
            self.log_info(f"Quantization comparison: {memory_savings['memory_savings_percent']:.1f}% memory reduction")
            return comparison
            
        except Exception as e:
            self.log_error(f"Quantization performance comparison failed: {e}")
            return {'error': str(e)}
    
    def get_quantization_summary(self) -> Dict[str, Any]:
        """Get comprehensive quantization summary."""
        return self.profiler.get_quantization_summary()
    
    def get_quantization_history(self) -> List[Dict[str, Any]]:
        """Get quantization history."""
        with self._lock:
            return self.quantization_history.copy()
    
    def reset_quantization_tracking(self):
        """Reset quantization tracking data."""
        self.profiler.quantization_history.clear()
        self.profiler.quality_history.clear()
        self.profiler.compression_history.clear()
        self.baseline_performance = None
        self.log_info("Quantization tracking reset")
    
    def apply_all_quantizations(self, model: nn.Module, 
                               calibration_data: Optional[torch.Tensor] = None,
                               target_precision: str = "int8") -> Dict[str, Any]:
        """Apply all available quantization methods."""
        self.log_info("Applying all quantization methods...")
        
        results = {}
        
        try:
            # Dynamic quantization
            if self.config.enable_dynamic_quantization:
                dynamic_model = self.apply_dynamic_quantization(model)
                results['dynamic'] = {
                    'success': True,
                    'model': dynamic_model
                }
            
            # Static quantization
            if self.config.enable_static_quantization:
                static_model = self.apply_static_quantization(model, calibration_data)
                results['static'] = {
                    'success': True,
                    'model': static_model
                }
            
            # Mixed precision
            if self.config.enable_mixed_precision:
                if target_precision == "float16":
                    mixed_model = self.apply_mixed_precision(model, torch.float16)
                elif target_precision == "bfloat16":
                    mixed_model = self.apply_bfloat16_precision(model)
                else:
                    mixed_model = self.apply_mixed_precision(model, torch.float16)
                
                results['mixed_precision'] = {
                    'success': True,
                    'model': mixed_model
                }
            
            # INT8 quantization
            if self.config.enable_int8_quantization:
                int8_model = self.apply_int8_quantization(model, calibration_data)
                results['int8'] = {
                    'success': True,
                    'model': int8_model
                }
            
            # INT4 quantization
            if self.config.enable_int4_quantization:
                int4_model = self.apply_int4_quantization(model)
                results['int4'] = {
                    'success': True,
                    'model': int4_model
                }
            
            self.log_info("All quantization methods applied successfully")
            return results
            
        except Exception as e:
            self.log_error(f"Failed to apply all quantizations: {e}")
            return {'error': str(e)}
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        pass