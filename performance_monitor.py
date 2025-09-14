#!/usr/bin/env python3
"""
Performance Monitoring Module
============================

Real-time performance monitoring and adaptive optimization.
"""

import time
from typing import Dict, List, Optional
from dataclasses import dataclass
from logger import LoggerMixin


@dataclass
class PerformanceMetrics:
    """Performance metrics data structure."""
    total_processing_time: float = 0.0
    total_tensors_processed: int = 0
    total_parameters_processed: int = 0
    avg_processing_time_per_tensor: float = 0.0
    throughput_tensors_per_sec: float = 0.0
    throughput_params_per_sec: float = 0.0
    memory_efficiency: float = 0.0
    batch_efficiency: float = 0.0


class PerformanceMonitor(LoggerMixin):
    """Real-time performance monitoring and optimization."""
    
    def __init__(self):
        super().__init__()
        self.start_time = time.time()
        self.metrics = PerformanceMetrics()
        self.batch_times = []
        self.memory_usage_history = []
        self.optimization_suggestions = []
        
        # Performance thresholds
        self.thresholds = {
            'min_throughput_tensors_per_sec': 100,
            'min_throughput_params_per_sec': 1000000,
            'max_avg_batch_time': 10.0,
            'min_memory_efficiency': 0.7
        }
    
    def start_monitoring(self):
        """Start performance monitoring."""
        self.start_time = time.time()
        self.log_info("🔍 Performance monitoring started")
    
    def record_batch_processing(self, batch_size: int, processing_time: float, 
                               total_params: int, memory_usage: float):
        """Record batch processing metrics."""
        self.batch_times.append(processing_time)
        self.memory_usage_history.append(memory_usage)
        
        # Update metrics
        self.metrics.total_tensors_processed += batch_size
        self.metrics.total_parameters_processed += total_params
        self.metrics.total_processing_time += processing_time
        
        # Calculate derived metrics
        self._update_derived_metrics()
        
        # Check for optimization opportunities
        self._check_performance_thresholds()
    
    def _update_derived_metrics(self):
        """Update derived performance metrics."""
        if self.metrics.total_tensors_processed > 0:
            self.metrics.avg_processing_time_per_tensor = (
                self.metrics.total_processing_time / self.metrics.total_tensors_processed
            )
        
        if self.metrics.total_processing_time > 0:
            self.metrics.throughput_tensors_per_sec = (
                self.metrics.total_tensors_processed / self.metrics.total_processing_time
            )
            self.metrics.throughput_params_per_sec = (
                self.metrics.total_parameters_processed / self.metrics.total_processing_time
            )
        
        # Calculate memory efficiency
        if len(self.memory_usage_history) > 1:
            avg_memory = sum(self.memory_usage_history) / len(self.memory_usage_history)
            if avg_memory > 0:
                self.metrics.memory_efficiency = (
                    self.metrics.total_parameters_processed / (avg_memory * 1024**3)
                )
        
        # Calculate batch efficiency
        if len(self.batch_times) > 0:
            avg_batch_time = sum(self.batch_times) / len(self.batch_times)
            self.metrics.batch_efficiency = 1.0 / avg_batch_time if avg_batch_time > 0 else 0.0
    
    def _check_performance_thresholds(self):
        """Check performance against thresholds and suggest optimizations."""
        suggestions = []
        
        # Check throughput
        if self.metrics.throughput_tensors_per_sec < self.thresholds['min_throughput_tensors_per_sec']:
            suggestions.append("Consider increasing batch size or enabling parallel processing")
        
        if self.metrics.throughput_params_per_sec < self.thresholds['min_throughput_params_per_sec']:
            suggestions.append("Consider enabling vectorized operations or tensor fusion")
        
        # Check batch efficiency
        if len(self.batch_times) > 0:
            avg_batch_time = sum(self.batch_times) / len(self.batch_times)
            if avg_batch_time > self.thresholds['max_avg_batch_time']:
                suggestions.append("Consider reducing batch size or enabling memory pooling")
        
        # Check memory efficiency
        if self.metrics.memory_efficiency < self.thresholds['min_memory_efficiency']:
            suggestions.append("Consider enabling adaptive chunking or reducing memory budget")
        
        # Update suggestions
        self.optimization_suggestions = suggestions
    
    def get_performance_report(self) -> Dict:
        """Get comprehensive performance report."""
        elapsed_time = time.time() - self.start_time
        
        return {
            'elapsed_time': elapsed_time,
            'metrics': {
                'total_processing_time': self.metrics.total_processing_time,
                'total_tensors_processed': self.metrics.total_tensors_processed,
                'total_parameters_processed': self.metrics.total_parameters_processed,
                'avg_processing_time_per_tensor': self.metrics.avg_processing_time_per_tensor,
                'throughput_tensors_per_sec': self.metrics.throughput_tensors_per_sec,
                'throughput_params_per_sec': self.metrics.throughput_params_per_sec,
                'memory_efficiency': self.metrics.memory_efficiency,
                'batch_efficiency': self.metrics.batch_efficiency
            },
            'batch_statistics': {
                'total_batches': len(self.batch_times),
                'avg_batch_time': sum(self.batch_times) / len(self.batch_times) if self.batch_times else 0.0,
                'min_batch_time': min(self.batch_times) if self.batch_times else 0.0,
                'max_batch_time': max(self.batch_times) if self.batch_times else 0.0
            },
            'memory_statistics': {
                'avg_memory_usage': sum(self.memory_usage_history) / len(self.memory_usage_history) if self.memory_usage_history else 0.0,
                'min_memory_usage': min(self.memory_usage_history) if self.memory_usage_history else 0.0,
                'max_memory_usage': max(self.memory_usage_history) if self.memory_usage_history else 0.0
            },
            'optimization_suggestions': self.optimization_suggestions,
            'performance_score': self._calculate_performance_score()
        }
    
    def _calculate_performance_score(self) -> float:
        """Calculate overall performance score (0-100)."""
        score = 0.0
        
        # Throughput score (40% weight)
        throughput_score = min(100, (self.metrics.throughput_tensors_per_sec / 1000) * 100)
        score += throughput_score * 0.4
        
        # Memory efficiency score (30% weight)
        memory_score = min(100, self.metrics.memory_efficiency * 100)
        score += memory_score * 0.3
        
        # Batch efficiency score (20% weight)
        batch_score = min(100, self.metrics.batch_efficiency * 10)
        score += batch_score * 0.2
        
        # Stability score (10% weight) - based on variance in batch times
        if len(self.batch_times) > 1:
            avg_batch_time = sum(self.batch_times) / len(self.batch_times)
            variance = sum((t - avg_batch_time) ** 2 for t in self.batch_times) / len(self.batch_times)
            stability_score = max(0, 100 - (variance / avg_batch_time) * 100)
        else:
            stability_score = 100
        score += stability_score * 0.1
        
        return min(100, max(0, score))
    
    def log_performance_summary(self):
        """Log performance summary."""
        report = self.get_performance_report()
        
        self.log_info("📊 Performance Summary:")
        self.log_info(f"  Total time: {report['elapsed_time']:.2f}s")
        self.log_info(f"  Tensors processed: {report['metrics']['total_tensors_processed']:,}")
        self.log_info(f"  Parameters processed: {report['metrics']['total_parameters_processed']:,}")
        self.log_info(f"  Throughput: {report['metrics']['throughput_tensors_per_sec']:.1f} tensors/sec")
        self.log_info(f"  Memory efficiency: {report['metrics']['memory_efficiency']:.2f}")
        self.log_info(f"  Performance score: {report['performance_score']:.1f}/100")
        
        if report['optimization_suggestions']:
            self.log_info("💡 Optimization suggestions:")
            for suggestion in report['optimization_suggestions']:
                self.log_info(f"  - {suggestion}")
    
    def reset(self):
        """Reset performance monitoring."""
        self.start_time = time.time()
        self.metrics = PerformanceMetrics()
        self.batch_times = []
        self.memory_usage_history = []
        self.optimization_suggestions = []
